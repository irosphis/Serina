"""Serialized Arc decoder behind the authenticated Serina OpenAI gateway."""

import asyncio
import codecs
import json
import os
from pathlib import Path
import secrets
import time

from aiohttp import web

import gsq_search
from gsq_tools import Tools, ToolOutput, history

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / ".local/native/build/SerinaGsqNative"
FHS = ROOT / ".local/native-env/bin/serina-arc"
TOKENIZER = ROOT / "models/weights/tokenizer-compat"


def check():
    for path in [BINARY, FHS]:
        if not os.access(path, os.X_OK):
            raise RuntimeError("Run bash serina.sh build first")
    if not (TOKENIZER / "tokenizer.json").is_file():
        raise RuntimeError("Qwen4 tokenizer-compat missing")


def prompt(params, tools=None):
    """Text subset of the pinned Qwen4 chat template, including the effort prefix."""
    tools = tools or Tools(params)
    if params.get("response_format") not in (None, {"type": "text"}):
        raise ValueError("Unsupported native option response_format")
    for key in ("stop", "logit_bias",
                "frequency_penalty", "presence_penalty"):
        if params.get(key):
            raise ValueError(f"Unsupported native option {key}")
    if params.get("n", 1) != 1 or type(params.get("stream", False)) is not bool:
        raise ValueError("Expected n=1 and boolean stream")
    if not isinstance(params.get("stream_options", {}), dict):
        raise ValueError("Invalid stream_options")
    effort = params["reasoning_effort"]
    effort = "off" if effort == "none" else effort
    parts = [f"<|im_start|>system\nReasoning effort is set to {effort}.{tools.instructions()}<|im_end|>\n"]
    for role, content in history(params["messages"]):
        if "<|im_start|>" in content or "<|im_end|>" in content:
            raise ValueError("Reserved chat delimiters in message")
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n<think>")
    if effort == "off":
        parts.append("</think>")
    parts.append(tools.prefix)
    encoded = "".join(parts).encode()
    if len(encoded) > 16 * 1024**2:
        raise ValueError("Prompt too large")
    return encoded


def encode(params, context, tools=None):
    text = prompt(params, tools)
    temperature = params.get("temperature", 0)
    top_p = params.get("top_p", 1)
    seed = params.get("seed", secrets.randbits(32))
    if type(temperature) not in (float, int) or not 0 <= temperature <= 2:
        raise ValueError("Invalid temperature")
    if type(top_p) not in (float, int) or not 0 < top_p <= 1:
        raise ValueError("Invalid top_p")
    if type(seed) is not int or not -(2**31) <= seed < 2**32:
        raise ValueError("Expected a 32-bit seed")
    limit = params.get("max_tokens", context)
    budget = params.get("reasoning_budget", 0)
    return f"{len(text)} {limit} {temperature} {top_p} {seed % 2**32} {budget}\n".encode() + text


class Worker:
    def __init__(self, process, context, resident=False, xmx=False):
        self.xmx = xmx
        self.backend = "gsq-fast" if resident else "gsq-arc"
        self.child = process
        self.context = context
        self.busy = False
        self.last_user = None

    @classmethod
    async def start(cls, context, resident=False, xmx=False):
        if xmx and not resident:
            raise ValueError("XMX prefill requires gsq-fast")
        check()
        files = [ROOT / "models/gsq325" / row.split()[2]
                 for row in (ROOT / "tools/gsq.lock").read_text().splitlines()]
        env = {k: os.environ[k] for k in ("PATH", "HOME", "USER", "LANG", "XDG_RUNTIME_DIR", "TMPDIR", "SERINA_TPS")
               if k in os.environ}
        env.update(SERINA_ROOT=str(ROOT), ONEAPI_DEVICE_SELECTOR="level_zero:0")
        child = await asyncio.create_subprocess_exec(
            FHS, "-ec", 'exec /serina/native/build/SerinaGsqNative "$@"', "serina",
            *files, TOKENIZER.parent, "--context", str(context), "--worker",
            *(["--resident"] if resident else []),
            *(["--xmx-prefill"] if xmx else []),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, env=env,
        )
        obj = cls(child, context, resident, xmx)
        try:
            if await obj.read() != f"ready {context}":
                raise RuntimeError("Unexpected native context")
        except BaseException:
            await obj.close()
            raise
        return obj

    async def read(self):
        raw = await asyncio.wait_for(self.child.stdout.readline(), 120)
        if not raw:
            raise ConnectionError("Native decoder stopped")
        return raw.decode("ascii").removesuffix("\n")

    async def close(self):
        self.child.stdin.close()
        try:
            await asyncio.wait_for(self.child.wait(), 5)
        except TimeoutError:
            self.child.kill()
            await self.child.wait()

    async def reset(self, *, disconnected=False):
        # A disconnected client may leave unread token frames in the pipe.
        # Drain through the explicit acknowledgement before admitting another request.
        action = "cancel" if disconnected and self.backend == "gsq-fast" else "reset"
        self.child.stdin.write((action + "\n").encode())
        await self.child.stdin.drain()
        while await self.read() != action:
            pass

    async def synchronize(self, *, disconnected=False):
        try:
            await asyncio.wait_for(self.reset(disconnected=disconnected), 10)
        except BaseException:
            # A lost reset acknowledgement leaves the pipe out of sync.
            self.child.stdin.close()
            raise

    async def chat(self, request, params):
        if self.busy:
            return web.json_response({"error": {"code": "busy", "message": "Decoder busy"}}, status=429)
        user = params.get("user")
        if user is not None and not isinstance(user, str):
            raise ValueError("Expected a string user identifier")
        self.busy = True
        pending = False
        disconnected = False
        try:
            await gsq_search.prepare(params)
            tools = Tools(params)
            payload = encode(params, self.context, tools)
            if self.backend == "gsq-fast" and user != self.last_user:
                # Keep an optional OpenAI user identifier out of the worker
                # protocol. Clear the single prefix before switching users.
                await self.synchronize()
                self.last_user = user
            self.child.stdin.write(payload)
            pending = True
            await self.child.stdin.drain()
            header = await self.read()
            if header == "length":
                pending = False
                raise ValueError("Prompt exceeds native context")
            fields = header.split()
            if len(fields) not in (2, 3) or fields[0] != "prompt":
                raise ConnectionError("Native protocol error")
            n_prompt = int(fields[1])
            cached = int(fields[2]) if len(fields) == 3 else 0
            if not 0 <= cached < n_prompt < self.context:
                raise ConnectionError("Invalid native prefix length")
            result = await self.respond(request, params, n_prompt, cached, tools)
            pending = False
            return result
        except (asyncio.CancelledError, ConnectionResetError):
            disconnected = True
            raise
        finally:
            try:
                if pending:
                    await self.synchronize(disconnected=disconnected)
            finally:
                self.busy = False

    async def respond(self, request, params, n_prompt, cached, tools):
        output = ToolOutput(tools)
        stream = params.get("stream", False)
        base = dict(id="chatcmpl-" + secrets.token_hex(12), created=int(time.time()), model="serina",
                    object="chat.completion.chunk" if stream else "chat.completion")
        msg = {"role": "assistant", "content": ""}
        reasoning = params["reasoning_effort"] != "none"
        codec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        parts = {"content": [], "reasoning_content": []}

        async def chunk(delta, reason=None):
            choice = dict(index=0, delta=delta, finish_reason=reason)
            await write(dict(base, choices=[choice]))

        async def write(data):
            await response.write(b"data: " + json.dumps(data).encode() + b"\n\n")

        async def append(text, final=False):
            if not reasoning and not final:
                text = output.feed(text)
            if text:
                key = "reasoning_content" if reasoning else "content"
                if stream:
                    await chunk({key: text})
                else:
                    parts[key].append(text)

        if stream:
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await chunk({"role": "assistant"})

        count = 0
        while True:
            line = await self.read()
            if line == "prefill":
                # A long prompt can take longer than the per-frame watchdog.
                if stream:
                    await response.write(b": prefill\n\n")
                continue
            if line.startswith("done "):
                _, n, reason = line.split()
                if int(n) != count or reason not in ("stop", "length"):
                    raise ConnectionError("Native completion count mismatch")
                break
            if not line.startswith("token "):
                raise ConnectionError("Native token frame missing")
            count += 1
            piece = bytes.fromhex(line[6:])
            if reasoning and piece == b"</think>":
                await append(codec.decode(b"", final=True))
                codec.reset()
                reasoning = False
            else:
                await append(codec.decode(piece))
        await append(codec.decode(b"", final=True))
        try:
            tail, calls = output.finish(reason)
        except (ValueError, RecursionError):
            error = dict(code="invalid_tool_call", message="Model produced an invalid or missing tool call")
            if not stream:
                return web.json_response({"error": error}, status=502)
            await write({"error": error})
            await response.write(b"data: [DONE]\n\n")
            await response.write_eof()
            return response
        await append(tail, final=True)
        if not reasoning and reason == "stop" and "_sources" in params:
            await append(params["_sources"], final=True)
        if calls:
            reason = "tool_calls"
            if stream:
                for index, call in enumerate(calls):
                    await chunk({"tool_calls": [dict(call, index=index)]})
            else:
                msg["tool_calls"] = calls
        usage = dict(prompt_tokens=n_prompt, completion_tokens=count, total_tokens=n_prompt+count,
                     prompt_tokens_details={"cached_tokens": cached})
        if stream:
            await chunk({}, reason)
            if params.get("stream_options", {}).get("include_usage"):
                await write(dict(base, choices=[], usage=usage))
            await response.write(b"data: [DONE]\n\n")
            await response.write_eof()
            return response
        msg["content"] = "".join(parts["content"]) or (None if calls else "")
        if parts["reasoning_content"]:
            msg["reasoning_content"] = "".join(parts["reasoning_content"])
        choice = dict(index=0, message=msg, finish_reason=reason)
        return web.json_response(dict(base, choices=[choice], usage=usage))
