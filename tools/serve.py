"""Supervise one Aila worker for both loopback and the private Tailscale address."""
import http.client
import ipaddress
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time

stopping = False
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


def ready(host):
    conn = http.client.HTTPConnection(host, 8787, timeout=2)
    try:
        conn.request("GET", "/v1/models",
                     headers={"Authorization": "Bearer " + os.environ["AILA_SERVER_API_KEY"]})
        response = conn.getresponse()
        return response.status == 200 and any(
            item.get("id") == "serina" for item in json.load(response).get("data", []))
    except (OSError, http.client.HTTPException, ValueError):
        return False
    finally:
        conn.close()


def report_ready(host):
    status = f"serina  http://{host}:8787/v1"
    print(status, flush=True)
    if notify_socket:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as notifier:
            endpoint = "\0" + notify_socket[1:] if notify_socket.startswith("@") else notify_socket
            notifier.sendto(f"READY=1\nSTATUS={status}".encode(), endpoint)


def stop(signum, frame):
    global stopping
    stopping = True


if __name__ == "__main__":
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)

    host = private_address() or loopback
    with tempfile.TemporaryDirectory(dir=".local/api") as run:
        target = Path("/serina/api") / Path(run).name
        server = subprocess.Popen([*sys.argv[1:], "--host", host, "--config", str(target / "server.json"),
                                   "--shutdown-file", str(target / "stop")],
                                  start_new_session=True, stdin=subprocess.DEVNULL)
        announced = False
        next_address_check = time.monotonic() + 10
        try:
            while server.poll() is None and not stopping:
                if not announced and ready(loopback) and (host == loopback or ready(host)):
                    report_ready(host)
                    announced = True
                if time.monotonic() >= next_address_check:
                    current = private_address()
                    # A newly assigned address requires fresh listeners. systemd
                    # relaunches us after a clean stop, even when booting offline.
                    if current and current != host:
                        print("Tailscale 地址已变化，重新加载监听地址", flush=True)
                        break
                    next_address_check = time.monotonic() + (10 if host == loopback else 60)
                time.sleep(0.5)
        finally:
            if server.poll() is None:
                (Path(run) / "stop").touch()
                try:
                    server.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGTERM)
                    server.wait(timeout=5)
        sys.exit(server.returncode)
