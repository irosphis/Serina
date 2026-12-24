"""Check both API listeners and an optional peer without reading the API key."""
import argparse
import http.client
import ipaddress
import json
from pathlib import Path
import subprocess
import sys


def tailscale(*args):
    try:
        return subprocess.run(["tailscale", *args], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as exc:
        sys.exit(f"Could not run tailscale ({exc}).")


def ipv4(node):
    return next((ip for ip in node.get("TailscaleIPs", [])
                 if ipaddress.ip_address(ip) in ipaddress.ip_network("100.64.0.0/10")), None)


def check_api(host):
    print(f"Open this URL in your browser http://{host}:8787/v1/models")
    conn = http.client.HTTPConnection(host, 8787, timeout=4)
    try:
        conn.request("GET", "/v1/models")
        reply = conn.getresponse()
        if reply.status == 401 and b"invalid_api_key" in reply.read(4096):
            print("The API is reachable. A browser request without a key should return 401 or invalid_api_key.")
            return True
        print(f"Expected HTTP 401 without a key, received {reply.status}. Check the listener and authentication.")
    except (OSError, http.client.HTTPException) as exc:
        print(f"Cannot reach the API ({exc}). Run systemctl --user status serina-api.")
    finally:
        conn.close()
    return False


def check_chatbox(host):
    origin = "https://web.chatboxai.app"
    conn = http.client.HTTPConnection(host, 8787, timeout=4)
    try:
        conn.request("OPTIONS", "/v1/chat/completions", headers={
            "Origin": origin, "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type",
        })
        reply = conn.getresponse()
        allowed = {s.strip().lower() for s in reply.getheader("Access-Control-Allow-Headers", "").split(",")}
        if (reply.status == 204 and reply.getheader("Access-Control-Allow-Origin") == origin
                and "POST" in reply.getheader("Access-Control-Allow-Methods", "")
                and {"authorization", "content-type"} <= allowed):
            print(f"Chatbox CORS preflight passed for {origin}")
        else:
            print("CORS preflight failed. Check the serina-api configuration.")
    except (OSError, http.client.HTTPException) as exc:
        print(f"Chatbox CORS preflight failed ({exc}).")
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description="Check the Serina API and Tailscale connectivity.")
    parser.add_argument("peer", nargs="?", type=ipaddress.IPv4Address, help="Tailscale IPv4 address of the peer")
    args = parser.parse_args()
    loopback_ok = check_api("127.0.0.1")
    if not (Path(__file__).resolve().parents[1] / ".local/api/gsq-tailscale").is_file():
        print("Tailscale access is disabled. The API is available locally only.")
        if loopback_ok:
            check_chatbox("127.0.0.1")
        return loopback_ok
    status = tailscale("status", "--json")
    if status.returncode:
        sys.exit("Cannot read Tailscale status. Run tailscale status.")
    state = json.loads(status.stdout)
    local = state.get("Self") or {}
    host = ipv4(local)
    if state.get("BackendState") != "Running" or not local.get("Online") or not host:
        sys.exit("This host is disconnected from Tailscale or has no Tailscale IPv4 address.")
    ok = check_api(host) and loopback_ok
    if ok:
        check_chatbox(host)
    peers = {ipv4(p): p for p in (state.get("Peer") or {}).values() if ipv4(p)}
    if not args.peer:
        for ip, node in peers.items():
            print(ip, node.get("OS", ""), "online" if node.get("Online") else "offline")
        print("To check the tunnel, run bash serina.sh api-doctor PEER_IP.")
        return ok
    ip = str(args.peer)
    if ip not in peers:
        sys.exit("This IP is absent from the peer list. Check the device address and tailnet.")
    if not peers[ip].get("Online"):
        sys.exit(f"Peer {ip} is offline. Connect it to Tailscale.")
    print(ip, "online", flush=True)
    for name, flags in (("Basic probe", []), ("WireGuard tunnel probe", ["--tsmp"])):
        result = tailscale("ping", "--c=2", "--timeout=3s", "--until-direct=false", *flags, ip)
        if "pong from " not in result.stdout:
            sys.exit(f"{name} timed out. Check the Tailscale connection and control server compatibility.")
        print(name, "received a reply", flush=True)
    if ok:
        print(f"Tunnel check passed. On the peer, open http://{host}:8787/v1/models to test HTTP connectivity.")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
