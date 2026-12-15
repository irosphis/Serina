"""Local protocol and switch tests with an isolated mock. No real service, weights or keys."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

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
