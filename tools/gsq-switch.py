"""Change Serina's backend only when idle. Roll back if a new backend fails."""

import fcntl
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / ".local/api"
SELECTOR = CONFIG / "backend"
DEST = ROOT / "models/gsq325"
UNIT = "serina-api.service"
ARC = ("gsq-arc", "gsq-fast")
GSQ = ("gsq325", *ARC)
BACKENDS = ("nf4", *GSQ)
SIZES = [
    (int(size), name)
    for size, _, name in (row.split() for row in (ROOT / "tools/gsq.lock").read_text().splitlines())
]


def selected():
    return SELECTOR.read_text().strip() if SELECTOR.exists() else "nf4"


def write_selector(value):
    with tempfile.NamedTemporaryFile("w", dir=CONFIG, delete=False) as file:
        file.write(value + "\n")
    os.replace(file.name, SELECTOR)


def systemctl(*args, check=True):
    return subprocess.run(
        ["systemctl", "--user", *args, UNIT], check=check, timeout=260, stdout=subprocess.PIPE, text=True
    )


def active():
    return systemctl("is-active", check=False).stdout.strip() == "active"


def progress():
    written = total = 0
    completed = 0
    for size, rel in SIZES:
        total += size
        path = DEST / rel
        if path.exists() and path.stat().st_size == size:
            written += size
            completed += 1
            continue
        folder = DEST / ("." + path.name + ".chunks")
        for file in folder.glob("*"):
            try:
                if file.suffix in (".data", ".part"):
                    written += file.stat().st_size
            except FileNotFoundError:
                pass
    return written, total, completed


def status():
    done, total, count = progress()
    print(f"GSQ 文件 {done / 1e9:.2f}/{total / 1e9:.2f} GB ({done / total:.1%})，已就位 {count}/2")
    print("已选择", selected(), "| 服务", systemctl("is-active", check=False).stdout.strip())
    if active():
        details = request("/v1/models")
        model = next(m for m in details["data"] if m["id"] == "serina")
        print("在线模型", model.get("backend", "nf4"), "| 上下文", model.get("context_length"))
        if model.get("backend") == "gsq-fast":
            print("长提示 XMX 混合精度", "已启用" if model.get("xmx_prefill") else "已关闭")


def request(path, body=None, auth=True):
    conn = http.client.HTTPConnection("127.0.0.1", 8787, timeout=120)
    headers = {"Content-Type": "application/json"}
    if auth:
        headers["Authorization"] = "Bearer " + (CONFIG / "key").read_text().strip()
    try:
        conn.request(
            "GET" if body is None else "POST",
            path,
            body=json.dumps(body) if body is not None else None,
            headers=headers,
        )
        response = conn.getresponse()
        if not auth and response.status == 401:
            return None
        if not auth or response.status != 200:
            raise RuntimeError(f"Unexpected HTTP {response.status} on {path}")
        return json.load(response)
    finally:
        conn.close()


def idle():
    connections = subprocess.check_output(
        ["ss", "-Hnt", "state", "established", "( sport = :8787 )"], timeout=5
    )
    return not connections.strip()


def wait_idle():
    print("等待 API 连续空闲 15 秒", flush=True)
    n = 0
    while n < 15:
        if not active():
            raise RuntimeError("Serina 服务未处于运行状态，保持原设置")
        time.sleep(1)
        n = n + 1 if idle() else 0


def health(target, smoke=False):
    request("/v1/models", auth=False)
    data = request("/v1/models")["data"]
    model = next(m for m in data if m["id"] == "serina")
    expected = "qwen4exp_nf4" if target == "nf4" else target
    if model.get("backend") != expected or (
        target in GSQ and model.get("context_length") != 262144
    ):
        raise RuntimeError("Backend or context mismatch")
    if target == "nf4":
        context = model.get("context_length")
        if context not in (32768, 65536, 131072, 262144, 524288) or model.get("max_completion_tokens") != context - 1:
            raise RuntimeError("Unexpected NF4 window or completion limit")
    if target == "gsq-fast" and model.get("xmx_prefill", False) != (CONFIG / "gsq-xmx").is_file():
        raise RuntimeError("Unexpected XMX prefill mode")
    if smoke:
        response = request(
            "/v1/chat/completions",
            {
                "model": "serina",
                "temperature": 0,
                "max_tokens": 32,
                "reasoning_effort": "off",
                "messages": [{"role": "user", "content": "17 加 25 等于多少？只输出阿拉伯数字。"}],
            },
        )
        text = response["choices"][0]["message"]["content"]
        if not isinstance(text, str) or "42" not in text:
            raise RuntimeError("Short answer check failed")
        print("短回答通过", flush=True)


def switch(target):
    with (CONFIG / "backend.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return locked_switch(target)


def locked_switch(target):
    original = selected()
    if original not in BACKENDS:
        raise RuntimeError("Unknown original backend")
    if target in ("xmx-on", "xmx-off"):
        if original != "gsq-fast":
            raise RuntimeError("XMX 仅用于 gsq-fast，请先运行 bash serina.sh fast-enable")
        flag = CONFIG / "gsq-xmx"
        if flag.is_file() == (target == "xmx-on"):
            status()
            return

        def update(enabled):
            if enabled:
                flag.touch(exist_ok=False)
            else:
                flag.unlink()

        restart_checked(original, original, lambda: update(target == "xmx-on"), lambda: update(target == "xmx-off"))
        return
    if target == original:
        status()
        return
    if target in GSQ:
        if progress()[2] != 2:
            raise RuntimeError("GSQ 下载和校验尚未完成，保留原服务")
        subprocess.run(
            [ROOT / ".local/gsq-python/bin/python3", "-I", "tools/gsq-api.py",
             "--check-arc" if target in ARC else "--check"],
            check=True,
            timeout=30,
        )
        subprocess.run([sys.executable, "-I", "tools/gsq-fetch.py", "--verify"], check=True)
    else:
        for line in (ROOT / "models/qwen4-nf4.sizes").read_text().splitlines():
            size, rel = line.split()
            if (ROOT / "models/weights" / rel).stat().st_size != int(size):
                raise RuntimeError("Incomplete NF4 files")
    restart_checked(original, target, lambda: write_selector(target), lambda: write_selector(original))


def restart_checked(original, target, apply, restore):
    wait_idle()
    if not active() or not idle():
        raise RuntimeError("API busy or stopped")
    apply()
    try:
        systemctl("restart")
        health(target, smoke=True)
    except BaseException:
        print(f"切换未通过，恢复 {original}", flush=True)
        restore()
        systemctl("restart")
        health(original)
        raise
    status()


if __name__ == "__main__":
    os.chdir(ROOT)
    os.umask(0o077)
    arg = sys.argv[1]
    if arg == "status":
        status()
    elif arg in (*BACKENDS, "xmx-on", "xmx-off"):
        switch(arg)
    else:
        raise SystemExit("Use status, nf4, gsq325, gsq-arc, gsq-fast, xmx-on or xmx-off")
