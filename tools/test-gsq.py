"""Local protocol and switch tests with an isolated mock. No real service, weights or keys."""

import asyncio
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer


def module(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


api = module("gsq-api")
deploy = module("gsq-switch")
MESSAGE = {"model": "serina", "messages": [{"role": "user", "content": "test"}]}
AUTH = {"Authorization": "Bearer demo"}


class Tests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        path = str(Path(self.tmp.name) / "mock.sock")
        self.ctx = api.CONTEXT

        async def props(req):
            return web.json_response(
                {"default_generation_settings": {"n_ctx": self.ctx}, "total_slots": 1}
            )

        async def backend(req):
            self.payload = await req.json()
            self.assertNotIn("Authorization", req.headers)
            if not self.payload.get("stream"):
                return web.json_response({"ok": True})
            res = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await res.prepare(req)
            for v in [b"{}", b"[DONE]"]:
                await res.write(b"data: " + v + b"\n\n")
            return res

        mock = web.Application()
        mock.router.add_get("/props", props)
        mock.router.add_post(api.CHAT, backend)
        self.runner = web.AppRunner(mock)
        await self.runner.setup()
        await web.UnixSite(self.runner, path).start()
        self.local = aiohttp.ClientSession(connector=aiohttp.UnixConnector(path=path))
        self.client = TestClient(TestServer(api.gateway(self.local, b"demo")))
        await self.client.start_server()

    async def asyncTearDown(self):
        await self.client.close()
        await self.local.close()
        await self.runner.cleanup()
        self.tmp.cleanup()

    async def test_ready(self):
        self.assertTrue(await api.context_ready(self.local))
        self.ctx = 131072
        with self.assertRaises(RuntimeError):
            await api.context_ready(self.local)

    async def test_private_listener_reconnect(self):
        # Simulate a private interface with a second loopback address. Use
        # ephemeral ports and keep the real host and its network untouched.
        flag = Path(self.tmp.name) / "gsq-tailscale"
        runner = web.AppRunner(api.gateway(self.local, b"demo"))
        await runner.setup()
        self.addAsyncCleanup(runner.cleanup)
        stop = asyncio.Event()
        seen = []

        async def tick(_):
            seen.append({host for host, port in runner.addresses})
            if len(seen) == 1:
                flag.touch()
            if len(seen) == 4:
                flag.unlink()
            if len(seen) == 5:
                stop.set()

        clock = Mock(sleep=AsyncMock(side_effect=tick), to_thread=asyncio.to_thread)
        clock.get_running_loop.return_value.time.side_effect = lambda: 20 * len(seen)
        with (patch.object(api, "asyncio", clock), patch.object(api, "PORT", 0),
              patch.object(api, "TAILSCALE", flag), patch.object(api, "report_ready"),
              patch.object(api, "private_address", side_effect=["127.0.0.2", None, "127.0.0.3"])):
            await api.serve_sites(runner, stop, Mock(returncode=None, stdin=None))
        local = {"127.0.0.1"}
        self.assertEqual(seen, [local, local | {"127.0.0.2"}, local, local | {"127.0.0.3"}, local])

    async def test_access(self):
        for path in ["/health", api.MODELS, api.CHAT]:
            r = await self.client.get(path)
            self.assertEqual(r.status, 401)
        for path in ["/", "/props", "/slots", "/api/restart"]:
            r = await self.client.get(path, headers=AUTH)
            self.assertEqual(r.status, 404)
        r = await self.client.get(api.MODELS, headers=AUTH)
        self.assertEqual((await r.json())["data"][0]["context_length"], 262144)
        r = await self.client.options(api.CHAT, headers={"Origin": api.ORIGIN})
        self.assertEqual(r.status, 204)
        self.assertEqual(r.headers["Access-Control-Allow-Origin"], api.ORIGIN)
        r = await self.client.options(api.CHAT, headers={"Origin": "https://invalid.test"})
        self.assertEqual(r.status, 403)
        self.assertNotIn("Access-Control-Allow-Origin", r.headers)

    async def test_chat(self):
        r = await self.client.post(api.CHAT, json=MESSAGE, headers=AUTH)
        self.assertEqual(await r.json(), {"ok": True})
        self.assertEqual(self.payload["reasoning_effort"], "none")
        self.assertNotIn("max_tokens", self.payload)
        r = await self.client.post(
            api.CHAT,
            json=dict(
                MESSAGE,
                stream=True,
                max_completion_tokens=262144,
                reasoning_effort="low",
                chat_template="ignored",
            ),
            headers=AUTH,
        )
        self.assertEqual(r.content_type, "text/event-stream")
        self.assertEqual(await r.read(), b"data: {}\n\ndata: [DONE]\n\n")
        self.assertEqual(self.payload["max_tokens"], 262144)
        self.assertEqual(self.payload["reasoning_effort"], "low")
        self.assertNotIn("chat_template", self.payload)
        for opts in [
            dict(max_tokens=0),
            dict(max_tokens=1, max_completion_tokens=2),
            dict(model="bad"),
            dict(messages=[{"content": [{"type": "image_url"}]}]),
        ]:
            r = await self.client.post(api.CHAT, json=dict(MESSAGE, **opts), headers=AUTH)
            self.assertEqual(r.status, 400)

    async def test_resident(self):
        child = Mock()
        child.stdout = asyncio.StreamReader()
        child.stdout.feed_data(f"ready {api.CONTEXT}\n".encode())
        with (patch.dict(api.os.environ, {"SERINA_TPS": "60", "AILA_SERVER_API_KEY": "demo"}),
              patch.object(api.gsq_native, "check"),
              patch.object(asyncio, "create_subprocess_exec", return_value=child) as start):
            worker = await api.gsq_native.Worker.start(api.CONTEXT, resident=True)
        self.assertIn("--resident", start.call_args.args)
        self.assertNotIn("--xmx-prefill", start.call_args.args)
        env = start.call_args.kwargs["env"]
        self.assertEqual(env["SERINA_TPS"], "60")
        self.assertNotIn("AILA_SERVER_API_KEY", env)
        async with TestClient(TestServer(api.gateway(None, b"demo", worker))) as client:
            self.assertEqual((await client.get(api.MODELS)).status, 401)
            r = await client.get(api.MODELS, headers=AUTH)
            model = (await r.json())["data"][0]
            self.assertEqual((model["backend"], model["context_length"]), ("gsq-fast", 262144))

    async def test_xmx_prefill(self):
        child = Mock()
        child.stdout = asyncio.StreamReader()
        child.stdout.feed_data(f"ready {api.CONTEXT}\n".encode())
        with (patch.object(api.gsq_native, "check"),
              patch.object(asyncio, "create_subprocess_exec", return_value=child) as start):
            with self.assertRaises(ValueError):
                await api.gsq_native.Worker.start(api.CONTEXT, xmx=True)
            worker = await api.gsq_native.Worker.start(api.CONTEXT, resident=True, xmx=True)
        self.assertIn("--xmx-prefill", start.call_args.args)
        self.assertIn("--resident", start.call_args.args)
        async with TestClient(TestServer(api.gateway(None, b"demo", worker))) as client:
            r = await client.get(api.MODELS, headers=AUTH)
            model = (await r.json())["data"][0]
            self.assertTrue(model["xmx_prefill"])
            self.assertEqual(model["backend"], "gsq-fast")

    async def test_native(self):
        child = Mock()
        child.stdin.drain = AsyncMock()
        child.stdout = asyncio.StreamReader()
        worker = api.gsq_native.Worker(child, api.CONTEXT)
        server = TestServer(api.gateway(None, b"demo", worker))
        async with TestClient(server) as client:
            r = await client.get(api.MODELS, headers=AUTH)
            self.assertEqual((await r.json())["data"][0]["backend"], "gsq-arc")
            r = await client.post(api.CHAT, json=MESSAGE)
            self.assertEqual(r.status, 401)
            for options in (dict(temperature=-1), dict(top_p=0), dict(tools=[{}]), dict(stream=1),
                            dict(messages=[dict(role="tool", content="hi")])):
                r = await client.post(api.CHAT, json=dict(MESSAGE, **options), headers=AUTH)
                self.assertEqual(r.status, 400)
            child.stdin.write.assert_not_called()
            worker.busy = True
            r = await client.post(api.CHAT, json=MESSAGE, headers=AUTH)
            self.assertEqual(r.status, 429)
            worker.busy = False
            child.stdout.feed_data(b"length\n")
            r = await client.post(api.CHAT, json=MESSAGE, headers=AUTH)
            self.assertEqual(r.status, 400)
            child.stdout.feed_data(b"prompt 10\ntoken 61\ntoken 3c2f7468696e6b3e\n"
                                   b"token e5\ntoken a5bd\ndone 4 stop\n")
            r = await client.post(api.CHAT, json=dict(MESSAGE, enable_thinking=True), headers=AUTH)
            data = await r.json()
            msg = data["choices"][0]["message"]
            self.assertEqual((msg["reasoning_content"], msg["content"]), ("a", "\u597d"))
            self.assertEqual(data["usage"]["total_tokens"], 14)
            self.assertEqual(data["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
            child.stdout.feed_data(b"prompt 12 8\nprefill\ntoken 3432\ndone 1 length\n")
            r = await client.post(api.CHAT, json=dict(MESSAGE, stream=True,
                                  stream_options={"include_usage": True}), headers=AUTH)
            events = [line[6:] for line in (await r.read()).splitlines() if line.startswith(b"data: ")]
            self.assertEqual(events[-1], b"[DONE]")
            self.assertEqual(json.loads(events[-2])["usage"]["completion_tokens"], 1)
            self.assertEqual(json.loads(events[-2])["usage"]["prompt_tokens_details"], {"cached_tokens": 8})
            self.assertEqual(json.loads(events[-2])["usage"]["total_tokens"], 13)
            self.assertEqual(json.loads(events[-3])["choices"][0]["finish_reason"], "length")
            self.assertEqual(json.loads(events[1])["choices"][0]["delta"]["content"], "42")
            child.stdout.feed_data(b"token 61\ndone 1 stop\nreset\n")
            await worker.reset()
            child.stdin.write.assert_called_with(b"reset\n")

    async def test_native_prefix_scope(self):
        child = Mock()
        child.stdin.drain = AsyncMock()
        child.stdout = asyncio.StreamReader()
        worker = api.gsq_native.Worker(child, api.CONTEXT, resident=True)
        async with TestClient(TestServer(api.gateway(None, b"demo", worker))) as client:
            result = await client.post(api.CHAT, json=dict(MESSAGE, user=17), headers=AUTH)
            self.assertEqual(result.status, 400)
            child.stdin.write.assert_not_called()
            cases = [(None, 0, False), ("alice", 0, True), ("alice", 8, False),
                     ("bob", 0, True), (None, 0, True)]
            for user, hit, reset in cases:
                child.stdin.write.reset_mock()
                if reset:
                    child.stdout.feed_data(b"reset\n")
                child.stdout.feed_data(f"prompt 12 {hit}\ntoken 3432\ndone 1 stop\n".encode())
                result = await client.post(api.CHAT, json=dict(MESSAGE, user=user), headers=AUTH)
                self.assertEqual((await result.json())["usage"]["prompt_tokens_details"]["cached_tokens"], hit)
                frames = [c.args[0] for c in child.stdin.write.call_args_list]
                self.assertEqual(frames[:-1], [b"reset\n"] if reset else [])
                self.assertNotIn(b"alice", frames[-1])
                self.assertNotIn(b"bob", frames[-1])

    async def test_disconnected_prefill(self):
        for resident in (True, False):
            child = Mock()
            child.stdin.drain = AsyncMock()
            child.stdout = asyncio.StreamReader()
            worker = api.gsq_native.Worker(child, api.CONTEXT, resident)
            action = b"cancel\n" if resident else b"reset\n"
            child.stdout.feed_data(b"prompt 8192 0\nprefill\n" + action)
            child.stdout.feed_eof()
            with patch.object(worker, "respond", side_effect=asyncio.CancelledError):
                with self.assertRaises(asyncio.CancelledError):
                    await worker.chat(None, api.normalize(MESSAGE))
            child.stdin.write.assert_called_with(action)
            self.assertFalse(worker.busy)
            self.assertTrue(child.stdout.at_eof())

    async def test_native_invalid_prefix(self):
        child = Mock()
        child.stdin.drain = AsyncMock()
        child.stdout = asyncio.StreamReader()
        worker = api.gsq_native.Worker(child, api.CONTEXT, resident=True)
        for count in (-1, 12, 13):
            child.stdout.feed_data(f"prompt 12 {count}\nreset\n".encode())
            with self.assertRaisesRegex(ConnectionError, "prefix length"):
                await worker.chat(None, api.normalize(MESSAGE))
            child.stdin.write.assert_called_with(b"reset\n")
            self.assertFalse(worker.busy)

    def test_native_template(self):
        params = api.normalize(dict(MESSAGE, messages=[
            {"role": "developer", "content": "system text"},
            {"role": "assistant", "content": "old reply"},
            {"role": "user", "content": [{"type": "text", "text": "New question"}]}]))
        data = api.gsq_native.encode(params, api.CONTEXT)
        header, text = data.split(b"\n", 1)
        self.assertEqual(int(header.split()[0]), len(text))
        self.assertIn(b"Reasoning effort is set to off.", text)
        self.assertTrue(text.endswith(b"<|im_start|>assistant\n<think></think>"))
        self.assertIn(b"<think></think>old reply", text)
        self.assertIn("New question".encode(), text)

    def test_xmx_rollback(self):
        testdir = Path(self.tmp.name)
        flag = testdir / "gsq-xmx"
        with (
            patch.multiple(deploy, CONFIG=testdir, SELECTOR=testdir / "backend"),
            patch.object(deploy, "systemctl"),
            patch.object(deploy, "wait_idle"),
            patch.object(deploy, "active", return_value=True),
            patch.object(deploy, "idle", return_value=True),
            patch.object(deploy, "status"),
            patch.object(deploy, "health", side_effect=[RuntimeError("simulated failure"), None, None, None]),
        ):
            with self.assertRaisesRegex(RuntimeError, "gsq-fast"):
                deploy.switch("xmx-on")
            deploy.write_selector("gsq-fast")
            with self.assertRaisesRegex(RuntimeError, "simulated failure"):
                deploy.switch("xmx-on")
            self.assertFalse(flag.exists())
            deploy.switch("xmx-on")
            self.assertTrue(flag.exists())
            deploy.switch("xmx-off")
            self.assertFalse(flag.exists())
            self.assertEqual(deploy.selected(), "gsq-fast")

    def test_rollback(self):
        testdir = Path(self.tmp.name)
        with (
            patch.multiple(deploy, CONFIG=testdir, SELECTOR=testdir / "backend"),
            patch.object(deploy, "systemctl") as ctl,
            patch.object(deploy, "progress", return_value=(1, 1, 2)),
            patch.object(deploy, "wait_idle"),
            patch.object(deploy, "active", return_value=True),
            patch.object(deploy, "idle", return_value=True),
            patch.object(deploy.subprocess, "run"),
            patch.object(deploy, "health", side_effect=[RuntimeError("simulated failure"), None]),
        ):
            with self.assertRaisesRegex(RuntimeError, "simulated failure"):
                deploy.switch("gsq325")
            self.assertEqual(deploy.selected(), "nf4")
            self.assertEqual(sum(c.args == ("restart",) for c in ctl.call_args_list), 2)


SCHEMA = {"type": "object", "properties": {"id": {"type": "string"}, "amount": {"type": "integer"}},
          "required": ["id"], "additionalProperties": False}
FUNCTION = dict(type="function", function=dict(name="inventory", parameters=SCHEMA))
CHOICE = dict(type="function", function=dict(name="inventory"))
BLOCK = ("<tool_call>\n<function=inventory>\n<parameter=id>\n007\n</parameter>\n"
         "<parameter=amount>\n2\n</parameter>\n</function>\n</tool_call>")



class NF4Tests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        async def backend(req):
            self.payload = await req.json()
            self.assertEqual(req.headers.get("Authorization"), "Bearer internal")
            if self.payload.get("max_tokens") == 2:
                return web.json_response({"error": {"code": "bad_request"}}, status=400)
            if not self.payload.get("stream"):
                return web.json_response({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})
            return web.Response(content_type="text/event-stream", body=(
                b': keepalive\n\ndata: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
                b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                b'data: {"choices":[],"usage":{"completion_tokens":1}}\n\ndata: [DONE]\n\n'
            ))

        mock = web.Application()
        mock.router.add_post(api.CHAT, backend)
        server = TestServer(mock)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        local = aiohttp.ClientSession(base_url=server.make_url("/"), headers={"Authorization": "Bearer internal"})
        self.addAsyncCleanup(local.close)
        model = dict(api.PUBLIC["data"][0], backend="qwen4exp_nf4")
        self.worker = api.NF4(local, model)
        self.client = TestClient(TestServer(api.gateway(None, b"demo", self.worker)))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def post(self, **opts):
        return await self.client.post(api.CHAT, json=dict(MESSAGE, **opts), headers=AUTH)

    async def test_nf4_scope_and_limits(self):
        models = await self.client.get(api.MODELS, headers=AUTH)
        self.assertEqual((await models.json())["data"], [self.worker.model])
        self.assertEqual((await self.client.get(api.MODELS)).status, 401)
        r = await self.post(user="alice", max_completion_tokens=262144, thinking_budget=33, top_k=5)
        self.assertEqual(r.status, 200)
        self.assertEqual(self.payload["max_tokens"], 262144)
        self.assertEqual(self.payload["max_thinking_tokens"], 33)
        self.assertEqual(self.payload["top_k"], 5)
        self.assertNotIn("user", self.payload)
        scope = self.payload["prompt_cache_key"]
        await self.post(user="bob", prompt_cache_key=scope)
        self.assertNotEqual(self.payload["prompt_cache_key"], scope)
        self.assertEqual(self.payload["reasoning_effort"], "none")
        self.assertNotIn("chat_template_kwargs", self.payload)
        self.assertEqual((await self.post(user=[])).status, 400)
        self.assertEqual((await self.post(max_tokens=2, stream=True)).status, 400)
        self.worker.busy = True
        self.assertEqual((await self.post()).status, 429)

    async def test_nf4_window_follows_loaded_model(self):
        for size in (32768, 262144, 524288):
            self.worker.model["context_length"] = size
            self.assertEqual((await self.post(max_tokens=size)).status, 200)
            self.assertEqual((await self.post(max_tokens=size + 1)).status, 400)
            self.assertEqual((await self.post(thinking_budget=size + 1)).status, 400)

    async def test_nf4_search(self):
        pages = [("Title", "text", "https://example.org/")]
        with patch.object(api.gsq_search, "search", AsyncMock(return_value=pages)) as search:
            r = await self.post(stream=True, tools=[FUNCTION])
            self.assertIn(b": keepalive", await r.read())
            self.assertEqual(self.payload["tools"], [FUNCTION])
            search.assert_not_awaited()
            r = await self.post(web_search_options={"query": "public"}, tools=[FUNCTION])
            self.assertIn("https://example.org/", (await r.json())["choices"][0]["message"]["content"])
            search.assert_awaited_once_with("public", 3)
            for key in ("tools", "_sources", "web_search_options"):
                self.assertNotIn(key, self.payload)
            r = await self.post(messages=[dict(role="user", content="/search public")], stream=True)
            lines = [line[5:].strip() for line in (await r.read()).splitlines() if line.startswith(b"data:")]
            self.assertEqual(lines.pop(), b"[DONE]")
            frames = [json.loads(line) for line in lines]
            self.assertEqual(frames[-1]["usage"]["completion_tokens"], 1)
            self.assertEqual(frames[-2]["choices"][0]["finish_reason"], "stop")
            self.assertIn("https://example.org/", frames[-3]["choices"][0]["delta"]["content"])


class ToolTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.child = Mock()
        self.child.stdin.drain = AsyncMock()
        self.child.stdout = asyncio.StreamReader()
        self.worker = api.gsq_native.Worker(self.child, api.CONTEXT, resident=True)
        self.client = TestClient(TestServer(api.gateway(None, b"demo", self.worker)))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    def emit(self, *tokens, reason="stop"):
        stream = self.child.stdout
        stream.feed_data(b"prompt 56 0\n")
        for piece in tokens:
            if isinstance(piece, str):
                piece = piece.encode()
            stream.feed_data(b"token " + piece.hex().encode() + b"\n")
        stream.feed_data(f"done {len(tokens)} {reason}\n".encode())

    async def post(self, **opts):
        return await self.client.post(api.CHAT, json=dict(MESSAGE, **opts), headers=AUTH)

    async def test_tool_roundtrip(self):
        self.emit(BLOCK, '\n<tool_call>{"name":"inventory","arguments":{"id":"b"}}</tool_call>')
        r = await self.post(tools=[FUNCTION], tool_choice="auto")
        choice = (await r.json())["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        msg = choice["message"]
        self.assertIsNone(msg["content"])
        first, second = msg["tool_calls"]
        self.assertNotEqual(first["id"], second["id"])
        self.assertEqual(json.loads(first["function"]["arguments"]), {"id": "007", "amount": 2})
        turn = MESSAGE["messages"] + [msg, dict(role="tool", tool_call_id=second["id"], content="second"),
                                      dict(role="tool", tool_call_id=first["id"], content="first")]
        for invalid in (turn[:-1], turn[:-1] + [turn[-2]], turn[:-1] + [dict(turn[-1], tool_call_id="bad")]):
            self.assertEqual((await self.post(messages=invalid)).status, 400)
        self.emit("in stock")
        r = await self.post(messages=turn, tools=[FUNCTION])
        self.assertEqual((await r.json())["choices"][0]["message"]["content"], "in stock")
        payload = self.child.stdin.write.call_args.args[0].decode()
        self.assertIn(BLOCK, payload)
        self.assertLess(payload.index("tool\nfirst"), payload.index("tool\nsecond"))

    async def test_tool_stream_and_thinking(self):
        self.emit("<tool_call>ignore", "</think>", b"\xe5", b"\xa5\xbd<to", BLOCK[3:8], BLOCK[8:])
        r = await self.post(stream=True, tools=[FUNCTION], parallel_tool_calls=False, reasoning_effort="low")
        lines = [line[6:] for line in (await r.read()).splitlines() if line.startswith(b"data: ")]
        self.assertEqual(lines.pop(), b"[DONE]")
        events = [json.loads(line)["choices"][0] for line in lines]
        self.assertEqual(events[-1]["finish_reason"], "tool_calls")
        self.assertEqual(events[1]["delta"]["reasoning_content"], "<tool_call>ignore")
        self.assertEqual(events[2]["delta"]["content"], "\u597d")
        call = events[3]["delta"]["tool_calls"][0]
        self.assertEqual((call["index"], call["function"]["name"]), (0, "inventory"))

    async def test_selection(self):
        self.emit(BLOCK.split("<function=inventory>\n")[1])
        r = await self.post(tools=[FUNCTION], tool_choice=CHOICE)
        self.assertEqual((await r.json())["choices"][0]["finish_reason"], "tool_calls")
        self.assertTrue(self.child.stdin.write.call_args.args[0].endswith(b"<tool_call>\n<function=inventory>\n"))
        self.emit("fine")
        r = await self.post(tools=[FUNCTION], tool_choice="none")
        self.assertNotIn(b"<tools>", self.child.stdin.write.call_args.args[0])
        self.assertEqual((await r.json())["choices"][0]["finish_reason"], "stop")
        for opts in (dict(tool_choice=CHOICE), dict(tool_choice="required"),
                     dict(tools=[FUNCTION] * 2), dict(parallel_tool_calls=1)):
            self.assertEqual((await self.post(**opts)).status, 400)

    async def test_never_dispatch_malformed_calls(self):
        for text in (BLOCK.replace("inventory", "other"), BLOCK.replace("\n2\n", "\nbad\n"),
                     BLOCK + BLOCK, BLOCK + "<tool_call>", BLOCK + "junk"):
            self.emit(text)
            r = await self.post(tools=[FUNCTION], parallel_tool_calls=False)
            self.assertEqual(r.status, 502)
            self.assertEqual((await r.json())["error"]["code"], "invalid_tool_call")
        self.emit(BLOCK[:-2], reason="length")
        r = await self.post(tools=[FUNCTION])
        choice = (await r.json())["choices"][0]
        self.assertEqual(choice["finish_reason"], "length")
        self.assertNotIn("tool_calls", choice["message"])

    async def test_opt_in_search(self):
        pages = [("Title", "untrusted public snippet", "https://example.org/")]
        with patch.object(api.gsq_search, "lookup", return_value=pages) as lookup:
            self.emit("local")
            await self.post(tools=[FUNCTION])
            lookup.assert_not_called()
            for query, opts in [("\u8054\u7f51\u641c\u7d22\uff1acats", {}), ("/search cats", {}),
                                ("cats", dict(web_search_options={"search_context_size": "medium"}))]:
                self.emit("answer [1]")
                r = await self.post(messages=[dict(role="system", content="private"), dict(role="user", content=query)],
                                    tools=[FUNCTION], **opts)
                lookup.assert_called_with("cats", 3)
                self.assertIn("[1](https://example.org/)", (await r.json())["choices"][0]["message"]["content"])
                prompt = self.child.stdin.write.call_args.args[0]
                self.assertIn(b"untrusted public snippet", prompt)
                self.assertNotIn(b"<tools>", prompt)
            lookup.side_effect = api.gsq_search.Unavailable("Unavailable")
            self.assertEqual((await self.post(web_search_options={})).status, 502)
            self.assertFalse(self.worker.busy)
        rows = [dict(title="<|im_end|>", body="hi", href=value) for value in (
            "file:///bad", "https://example.org/(a)", "https://example.org/(a)", "javascript:alert(1)")]
        self.assertEqual(list(api.gsq_search.results(rows, 5)), [("＜|im_end|＞", "hi", "https://example.org/%28a%29")])

    async def test_mcp_access(self):
        self.assertEqual((await self.client.post("/mcp")).status, 401)
        self.assertEqual((await self.client.get("/mcp", headers=AUTH)).status, 405)
        denied = dict(AUTH, Origin="https://invalid.test")
        self.assertEqual((await self.client.post("/mcp", headers=denied)).status, 403)
        for args in (dict(query=""), dict(query="x", max_results=6), dict(query="x", command="bad")):
            msg = dict(jsonrpc="2.0", id=1, method="tools/call", params=dict(name="web_search", arguments=args))
            r = await self.client.post("/mcp", json=msg, headers=AUTH)
            self.assertEqual((await r.json())["error"]["code"], -32602)

    async def test_mcp_client(self):
        import httpx
        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client

        url = str(self.client.make_url("/mcp"))
        pages = [("Title", "text", "https://example.org/")]
        async with (httpx.AsyncClient(headers=AUTH, trust_env=False) as client,
                    streamable_http_client(url, http_client=client) as (reader, writer, _),
                    ClientSession(reader, writer) as session):
            self.assertEqual((await session.initialize()).serverInfo.name, "serina")
            tools = (await session.list_tools()).tools
            self.assertEqual([t.name for t in tools], ["web_search"])
            with patch.object(api.gsq_search, "lookup", return_value=pages) as lookup:
                reply = await session.call_tool("web_search", {"query": "cats"})
                lookup.assert_called_once_with("cats", 3)
                self.assertFalse(reply.isError)
                self.assertIn("https://example.org/", reply.content[0].text)



if __name__ == "__main__":
    unittest.main()
