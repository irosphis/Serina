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
        env = start.call_args.kwargs["env"]
        self.assertEqual(env["SERINA_TPS"], "60")
        self.assertNotIn("AILA_SERVER_API_KEY", env)
        async with TestClient(TestServer(api.gateway(None, b"demo", worker))) as client:
            self.assertEqual((await client.get(api.MODELS)).status, 401)
            r = await client.get(api.MODELS, headers=AUTH)
            model = (await r.json())["data"][0]
            self.assertEqual((model["backend"], model["context_length"]), ("gsq-fast", 262144))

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
            self.assertEqual((msg["reasoning_content"], msg["content"]), ("a", "好"))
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
            {"role": "user", "content": [{"type": "text", "text": "新问题"}]}]))
        data = api.gsq_native.encode(params, api.CONTEXT)
        header, text = data.split(b"\n", 1)
        self.assertEqual(int(header.split()[0]), len(text))
        self.assertIn(b"Reasoning effort is set to off.", text)
        self.assertTrue(text.endswith(b"<|im_start|>assistant\n<think></think>"))
        self.assertIn(b"<think></think>old reply", text)
        self.assertIn("新问题".encode(), text)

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


if __name__ == "__main__":
    unittest.main()
