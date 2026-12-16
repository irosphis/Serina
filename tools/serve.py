"""Shared private listeners and the loopback-only Aila subprocess for Serina."""

import asyncio
from contextlib import asynccontextmanager
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import tempfile

import aiohttp
from aiohttp import web

import gsq_search

notify_socket = os.environ.pop("NOTIFY_SOCKET", "")
loopback = "127.0.0.1"


def private_address():
    # Use the address actually assigned to tailscale0. Never bind a LAN address.
    try:
        result = subprocess.run(["ip", "-j", "-4", "addr", "show", "dev", "tailscale0"],
                                capture_output=True, timeout=3, check=True)
        for device in json.loads(result.stdout):
            for entry in device.get("addr_info", []):
                ip = ipaddress.ip_address(entry["local"])
                if ip in ipaddress.ip_network("100.64.0.0/10"):
                    return str(ip)
    except (OSError, subprocess.SubprocessError, KeyError, ValueError):
        pass
    return None


def report_ready(host):
    status = f"serina  http://{host}:8787/v1"
    print(status, flush=True)
    if notify_socket:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as notifier:
            endpoint = "\0" + notify_socket[1:] if notify_socket.startswith("@") else notify_socket
            notifier.sendto(f"READY=1\nSTATUS={status}".encode(), endpoint)


class NF4:
    """Use Aila's own template, tool codec, session cache and token accounting."""

    backend = "qwen4exp_nf4"

    def __init__(self, client, model):
        self.client = client
        # Expose only capabilities that the text gateway actually forwards.
        self.model = {field: model[field] for field in (
            "id", "object", "created", "owned_by", "backend", "context_length", "max_completion_tokens",
            "reasoning_effort_supported", "reasoning_effort_levels",
        ) if field in model}
        self.model.update(vision=False, default_reasoning_effort="none")
        self.busy = False

    async def chat(self, request, params):
        if self.busy:
            return web.json_response({"error": {"code": "busy", "message": "Decoder busy"}}, status=429)
        user = params.pop("user", None)
        if user is not None:
            if not isinstance(user, str):
                raise ValueError("Expected a string user identifier")
            params["prompt_cache_key"] = hashlib.sha256(user.encode()).hexdigest()
        params.pop("chat_template_kwargs", None)
        if "reasoning_budget" in params:
            params["max_thinking_tokens"] = params.pop("reasoning_budget")
        if params.get("response_format") == {"type": "text"}:
            del params["response_format"]
        if params.get("logit_bias") == {}:
            del params["logit_bias"]
        self.busy = True
        try:
            await gsq_search.prepare(params)
            params.pop("web_search_options", None)
            sources = params.pop("_sources", "")
            if sources:
                # A search turn may consume tool history but cannot run new client tools.
                params.pop("tools", None)
                params.pop("tool_choice", None)
                params.pop("parallel_tool_calls", None)
            async with self.client.post(
                "/v1/chat/completions", json=params, allow_redirects=False
            ) as reply:
                if reply.status != 200 or not params.get("stream"):
                    payload = await reply.read()
                    if sources and reply.status == 200:
                        data = json.loads(payload)
                        for choice in data["choices"]:
                            msg = choice["message"]
                            if choice["finish_reason"] == "stop" and msg.get("content"):
                                msg["content"] += sources
                        return web.json_response(data)
                    return web.Response(status=reply.status, body=payload, content_type="application/json")
                return await relay(request, reply, sources)
        except (aiohttp.ClientError, TimeoutError, ConnectionError):
            raise web.HTTPBadGateway(text="Serina backend unavailable")
        finally:
            self.busy = False


async def relay(request, reply, sources):
    # Preserve native SSE keepalives, usage, tool-call fragments and finish order.
    response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await response.prepare(request)
    try:
        if not sources:
            async for part in reply.content.iter_any():
                await response.write(part)
        else:
            has_answer = False
            async for line in reply.content:
                if line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
                    data = json.loads(line[5:])
                    for choice in data.get("choices", ()):
                        if choice.get("delta", {}).get("content"):
                            has_answer = True
                        if has_answer and choice.get("finish_reason") == "stop":
                            extra = dict(choice, delta={"content": sources}, finish_reason=None)
                            frame = dict(data, choices=[extra])
                            frame.pop("usage", None)
                            await response.write(b"data: " + json.dumps(frame).encode() + b"\n\n")
                            has_answer = False
                await response.write(line)
        await response.write_eof()
    except (ValueError, aiohttp.ClientError, TimeoutError, ConnectionError):
        # Never synthesize a successful [DONE] on broken streams.
        if request.transport:
            request.transport.close()
    return response


@asynccontextmanager
async def nf4_worker(args, stop):
    context = int(args[args.index("--context") + 1])
    with socket.socket() as sock:
        sock.bind((loopback, 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory(dir=".local/api") as tmp:
        cfg = Path("/serina/api") / Path(tmp).name
        secret = secrets.token_hex(32)
        child = await asyncio.create_subprocess_exec(
            *args, "--host", loopback, "--port", str(port),
            "--config", str(cfg / "server.json"), "--shutdown-file", str(cfg / "stop"),
            env=dict(os.environ, AILA_SERVER_API_KEY=secret),
            stdin=subprocess.DEVNULL, start_new_session=True,
        )
        try:
            async with aiohttp.ClientSession(
                base_url=f"http://{loopback}:{port}",
                headers={"Authorization": "Bearer " + secret},
                timeout=aiohttp.ClientTimeout(total=None, sock_connect=5, sock_read=3600),
                json_serialize=lambda data: json.dumps(data, ensure_ascii=False),
            ) as client:
                async with asyncio.timeout(155):
                    while not stop.is_set():
                        if child.returncode is not None:
                            raise RuntimeError("Aila exited during loading")
                        try:
                            async with client.get("/v1/models", timeout=3, allow_redirects=False) as reply:
                                if reply.status == 200:
                                    model, = (await reply.json())["data"]
                                    if (model["id"] != "serina" or model["backend"] != NF4.backend
                                            or model["context_length"] != context
                                            or model["max_completion_tokens"] != context - 1):
                                        raise RuntimeError("Unexpected NF4 model or window")
                                    break
                        except (aiohttp.ClientError, TimeoutError):
                            pass
                        await asyncio.sleep(0.4)
                    else:
                        raise asyncio.CancelledError
                yield NF4(client, model), child
        finally:
            if child.returncode is None:
                (Path(tmp) / "stop").touch()
                try:
                    await asyncio.wait_for(child.wait(), 24)
                except TimeoutError:
                    os.killpg(child.pid, signal.SIGTERM)
                    await asyncio.wait_for(child.wait(), 6)
