"""Authenticated loopback and optional Tailscale API for NF4 and GSQ."""

import asyncio
import hmac
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

import aiohttp
from aiohttp import web

sys.path.insert(0, str(Path(__file__).resolve().parent))
from serve import NF4, loopback, nf4_worker, private_address, report_ready
import gsq_native
import gsq_search

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / ".local/llama-b13304"
MODEL = ROOT / "models/gsq325"
CONTEXT = 262144
ORIGIN = "https://web.chatboxai.app"
CHAT = "/v1/chat/completions"
MODELS = "/v1/models"
PORT = 8787
TAILSCALE = ROOT / ".local/api/gsq-tailscale"
NIX = "/run/current-system/sw/share/nix-ld/lib"
# Keep the model ID stable for local clients. Both loaders are text-only here.
PUBLIC = {
    "object": "list",
    "data": [
        {
            "id": "serina",
            "object": "model",
            "owned_by": "serina",
            "context_length": CONTEXT,
            "max_completion_tokens": CONTEXT - 1,
            "backend": "gsq325",
            "created": 0,
        }
    ],
}


def environment():
    env = {
        k: v
        for k, v in os.environ.items()
        if k in ("PATH", "HOME", "USER", "LANG", "XDG_CACHE_HOME", "XDG_RUNTIME_DIR", "TMPDIR")
    }
    env.update(
        NIX_LD=NIX + "/ld.so",
        NIX_LD_LIBRARY_PATH=NIX,
        LD_LIBRARY_PATH=f"{ENGINE}:{ROOT}/.local/vulkan-loader/lib",
        VK_DRIVER_FILES="/run/opengl-driver/share/vulkan/icd.d/intel_icd.x86_64.json",
    )
    return env


def probe():
    devices = subprocess.check_output(
        [ENGINE / "llama-server", "--list-devices"],
        env=environment(),
        text=True,
        stderr=subprocess.STDOUT,
        timeout=20,
    )
    print(devices.strip(), flush=True)
    if not any("Vulkan0:" in line and "A770" in line for line in devices.splitlines()):
        raise RuntimeError("Intel Arc A770 unavailable to Vulkan")


def weights():
    files = []
    for line in (ROOT / "tools/gsq.lock").read_text().splitlines():
        size, _, rel = line.split()
        path = MODEL / rel
        if not path.is_file() or path.stat().st_size != int(size):
            raise ValueError(f"Incomplete file {path.name}")
        files.append(path)
    second = files[0].with_name(files[0].name.replace("00001-of", "00002-of"))
    if not second.samefile(files[1]):
        raise ValueError("Incorrect PLE link")
    return files[0]


def command(path, sock):
    return [
        ENGINE / "llama-server",
        "--model",
        path,
        "--alias",
        "serina",
        "--host",
        sock,
        "--offline",
        "--no-ui",
        "--no-agent",
        "--no-slots",
        "--no-mmproj",
        "--device",
        "Vulkan0",
        "--fit",
        "on",
        "--fit-target",
        "512",
        "--ctx-size",
        str(CONTEXT),
        "--parallel",
        "1",
        "--no-context-shift",
        "--cache-type-k",
        "q8_0",
        "--cache-type-v",
        "q8_0",
        "--flash-attn",
        "on",
        "--batch-size",
        "512",
        "--ubatch-size",
        "128",
        "--cache-ram",
        "0",
        "--ctx-checkpoints",
        "2",
        "--threads",
        "8",
        "--threads-batch",
        "8",
        "--poll",
        "0",
        "--threads-http",
        "4",
        "--no-warmup",
        "--temp",
        "0",
        "--jinja",
        "--reasoning-format",
        "deepseek",
        "--log-colors",
        "off",
    ]


def normalize(data, context=CONTEXT):
    if not isinstance(data, dict) or data.get("model") != "serina":
        raise ValueError("Expected model serina")
    if not isinstance(data.get("messages"), list) or not data["messages"]:
        raise ValueError("Expected messages")
    if data.get("store"):
        raise ValueError("Server-side storage is disabled")
    # Do not pass backend-specific template overrides, file paths, media or agent controls.
    fields = (
        "model",
        "messages",
        "temperature",
        "top_p",
        "seed",
        "frequency_penalty",
        "presence_penalty",
        "stop",
        "stream",
        "stream_options",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "response_format",
        "logit_bias",
        "n",
        "user",
    )
    body = {k: data[k] for k in fields if data.get(k) is not None}
    for msg in body["messages"]:
        if not isinstance(msg, dict):
            raise ValueError("Invalid message")
        content = msg.get("content")
        if content is not None and not isinstance(content, str):
            if not isinstance(content, list) or any(
                not isinstance(part, dict)
                or part.get("type") != "text"
                or not isinstance(part.get("text"), str)
                for part in content
            ):
                raise ValueError("Text messages only")
    limits = [data[k] for k in ("max_tokens", "max_completion_tokens") if data.get(k) is not None]
    if len(limits) > 1 or any(type(v) is not int or v < 1 or v > context for v in limits):
        raise ValueError(f"Set at most one token limit, from 1 to {context}")
    if limits:
        body["max_tokens"] = limits[0]
    effort = data.get("reasoning_effort") or ""
    enabled = data.get("enable_thinking")
    if effort not in ("", "minimal", "low", "medium", "high", "xhigh", "max", "none", "off"):
        raise ValueError("Unknown reasoning_effort")
    if enabled is not None and type(enabled) is not bool:
        raise ValueError("Invalid enable_thinking")
    budgets = [
        data[k]
        for k in ("max_thinking_tokens", "thinking_budget", "thinking_budget_tokens")
        if data.get(k) is not None and data[k] != -1
    ]
    if len(budgets) > 1 or any(type(v) is not int or v < 0 or v > context for v in budgets):
        raise ValueError("Invalid thinking budget")
    if enabled is None:
        enabled = bool(effort or budgets)
    enabled = enabled and effort not in ("off", "none") and budgets != [0]
    if enabled:
        body["reasoning_effort"] = {"minimal": "low", "medium": "high", "max": "xhigh"}.get(
            effort, effort or "high"
        )
        if budgets:
            body["reasoning_budget"] = budgets[0]
    else:
        body["reasoning_effort"] = "none"
        body["chat_template_kwargs"] = {"enable_thinking": False}
    return body


def gateway(client, key, native=None):
    public = PUBLIC
    if isinstance(native, NF4):
        public = dict(PUBLIC, data=[native.model])
    elif native:
        public = dict(PUBLIC, data=[dict(PUBLIC["data"][0], backend=native.backend, xmx_prefill=native.xmx)])

    async def prepare(request, response):
        response.headers["Cache-Control"] = "no-store"
        if request.headers.get("Origin") == ORIGIN:
            response.headers.update(
                {
                    "Access-Control-Allow-Origin": ORIGIN,
                    "Vary": "Origin",
                    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                    "Access-Control-Allow-Headers": "authorization, content-type, mcp-protocol-version",
                }
            )

    @web.middleware
    async def access(request, handler):
        if request.path == "/mcp" and request.headers.get("Origin", ORIGIN) != ORIGIN:
            raise web.HTTPForbidden()
        if request.method == "OPTIONS" and request.path in (CHAT, MODELS, "/mcp"):
            return web.Response(status=204 if request.headers.get("Origin") == ORIGIN else 403)
        raw = request.headers.get("Authorization", "").encode()
        if not hmac.compare_digest(raw, b"Bearer " + key):
            return web.json_response(
                {
                    "error": {
                        "code": "invalid_api_key",
                        "message": "Invalid or missing API key",
                        "type": "authentication_error",
                        "param": None,
                    }
                },
                status=401,
                headers={"WWW-Authenticate": 'Bearer realm="Serina"'},
            )
        return await handler(request)

    async def models(request):
        return web.json_response(public)

    async def chat(request):
        try:
            data = await request.json()
            params = normalize(data, public["data"][0]["context_length"])
            if isinstance(native, NF4):
                for field in ("top_k", "repetition_penalty"):
                    if data.get(field) is not None:
                        params[field] = data[field]
            if native:
                if data.get("web_search_options") is not None:
                    params["web_search_options"] = data["web_search_options"]
                return await native.chat(request, params)
        except gsq_search.Unavailable as exc:
            return web.json_response({"error": {"code": "search_unavailable", "message": str(exc)}}, status=502)
        except (ValueError, TypeError, UnicodeError, RecursionError) as exc:
            return web.json_response(
                {"error": {"code": "invalid_request", "message": str(exc)[:180]}}, status=400
            )
        sent = False
        try:
            async with client.post(
                "http://localhost" + CHAT, json=params, allow_redirects=False
            ) as reply:
                response = web.StreamResponse(
                    status=reply.status,
                    headers={"Content-Type": reply.headers.get("Content-Type", "application/json")},
                )
                await response.prepare(request)
                sent = True
                async for part in reply.content.iter_any():
                    await response.write(part)
                await response.write_eof()
                return response
        except (aiohttp.ClientError, TimeoutError, ConnectionError):
            if sent:
                if request.transport:
                    request.transport.close()
                return response
            raise web.HTTPBadGateway(text="Serina backend unavailable")

    app = web.Application(middlewares=[access], client_max_size=16 * 1024**2)
    app.on_response_prepare.append(prepare)
    app.router.add_get(MODELS, models)
    app.router.add_post(CHAT, chat)
    app.router.add_post("/mcp", gsq_search.mcp)
    return app


async def context_ready(client):
    try:
        async with client.get("http://localhost/props", timeout=aiohttp.ClientTimeout(total=3)) as r:
            if r.status != 200:
                return False
            props = await r.json()
            settings = props.get("default_generation_settings") or {}
            actual = settings.get("n_ctx") or props.get("n_ctx")
            if actual is None:
                return False
            if actual != CONTEXT or props.get("total_slots") != 1:
                raise RuntimeError(f"Unexpected backend context or slots ({actual})")
            return True
    except (aiohttp.ClientError, TimeoutError):
        return False


async def serve_sites(runner, stop, child):
    """Keep loopback and the loaded model alive across Tailscale reconnects."""
    await web.TCPSite(runner, loopback, PORT).start()
    host = site = None
    loop = asyncio.get_running_loop()
    next_check = 0
    while not stop.is_set():
        if child.returncode is not None or (child.stdin is not None and child.stdin.is_closing()):
            raise RuntimeError("Inference worker stopped")
        if loop.time() >= next_check:
            address = await asyncio.to_thread(private_address) if TAILSCALE.is_file() else None
            previous = host
            if address != host:
                if site is not None:
                    await site.stop()
                    site = host = None
                if address:
                    candidate = web.TCPSite(runner, address, PORT)
                    try:
                        await candidate.start()
                    except OSError as exc:
                        # aiohttp registers a site before binding its socket.
                        await candidate.stop()
                        print(f"Tailscale listener unavailable, retrying in 10 s ({exc})", flush=True)
                    else:
                        site, host = candidate, address
            if not next_check or previous != host:
                report_ready(host or loopback)
            next_check = loop.time() + 10
        await asyncio.sleep(0.5)


async def run_gateway(key, stop, worker, child):
    runner = web.AppRunner(
        gateway(None, key, worker), access_log=None, handler_cancellation=True, shutdown_timeout=3
    )
    await runner.setup()
    try:
        await serve_sites(runner, stop, child)
    finally:
        await runner.cleanup()


async def serve_native(key, stop, resident):
    xmx = resident and (ROOT / ".local/api/gsq-xmx").is_file()
    worker = await gsq_native.Worker.start(CONTEXT, resident, xmx=xmx)
    try:
        print(f"{worker.backend}, {CONTEXT} tokens, INT8 KV", flush=True)
        await run_gateway(key, stop, worker, worker.child)
    finally:
        await worker.close()


async def supervise(native=False, resident=False, nf4=None):
    os.umask(0o077)
    key = os.environ.pop("AILA_SERVER_API_KEY").encode()
    stop = asyncio.Event()
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        asyncio.get_running_loop().add_signal_handler(sig, stop.set)
    if nf4:
        async with nf4_worker(nf4, stop) as (worker, child):
            await run_gateway(key, stop, worker, child)
        return
    path = weights()
    if native:
        await serve_native(key, stop, resident)
        return
    probe()
    with tempfile.TemporaryDirectory(dir=".local/api") as tmp:
        sock = str(Path(tmp).resolve() / "llama.sock")
        if len(os.fsencode(sock)) >= 108:
            raise RuntimeError("Socket path too long")
        child = await asyncio.create_subprocess_exec(
            *command(path, sock), env=environment(), stdin=subprocess.DEVNULL
        )
        try:
            async with aiohttp.ClientSession(
                connector=aiohttp.UnixConnector(path=sock),
                timeout=aiohttp.ClientTimeout(total=None, sock_connect=5, sock_read=3600),
            ) as client:
                while not stop.is_set():
                    if child.returncode is not None:
                        raise RuntimeError("llama-server exited during loading")
                    if await context_ready(client):
                        break
                    await asyncio.sleep(0.5)
                if stop.is_set():
                    return
                runner = web.AppRunner(
                    gateway(client, key), access_log=None, handler_cancellation=True, shutdown_timeout=2
                )
                await runner.setup()
                try:
                    print(f"GSQ 3.25 bpw, {CONTEXT} tokens, Q8_0 KV", flush=True)
                    await serve_sites(runner, stop, child)
                finally:
                    await runner.cleanup()
        finally:
            if child.returncode is None:
                child.terminate()
                try:
                    await asyncio.wait_for(child.wait(), 15)
                except TimeoutError:
                    child.kill()
                    await child.wait()


if __name__ == "__main__":
    if sys.argv[1:] == ["--probe"]:
        probe()
    elif sys.argv[1:] == ["--check"]:
        weights()
        probe()
    elif sys.argv[1:] == ["--check-arc"]:
        weights()
        gsq_native.check()
    elif sys.argv[1:2] == ["--nf4"] and len(sys.argv) > 2:
        asyncio.run(supervise(nf4=sys.argv[2:]))
    elif sys.argv[1:] == ["--arc-fast"]:
        asyncio.run(supervise(native=True, resident=True))
    elif sys.argv[1:] == ["--arc"]:
        asyncio.run(supervise(native=True))
    elif len(sys.argv) == 1:
        asyncio.run(supervise())
    else:
        raise SystemExit("Unknown gateway argument")
