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
        sys.exit(f"无法运行 tailscale 命令，{exc}")


def ipv4(node):
    return next((ip for ip in node.get("TailscaleIPs", [])
                 if ipaddress.ip_address(ip) in ipaddress.ip_network("100.64.0.0/10")), None)


def check_api(host):
    print(f"浏览器测试地址 http://{host}:8787/v1/models")
    conn = http.client.HTTPConnection(host, 8787, timeout=4)
    try:
        conn.request("GET", "/v1/models")
        reply = conn.getresponse()
        if reply.status == 401 and b"invalid_api_key" in reply.read(4096):
            print("电脑端接口正常，浏览器直接访问也应显示 401 或 invalid_api_key。")
            return True
        print(f"电脑端未带密钥时返回 HTTP {reply.status}，预期为 401。请检查监听服务与鉴权。")
    except (OSError, http.client.HTTPException) as exc:
        print(f"电脑端接口无法访问，{exc}。请检查 systemctl --user status serina-api。")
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
            print(f"Chatbox 网页版跨域预检通过，允许来源 {origin}")
        else:
            print("网页版跨域预检未通过，请检查 serina-api 服务配置。")
    except (OSError, http.client.HTTPException) as exc:
        print(f"Chatbox 网页版跨域预检失败，{exc}")
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description="检查 Serina API 与 Tailscale 连接。")
    parser.add_argument("peer", nargs="?", type=ipaddress.IPv4Address, help="设备的 Tailscale IPv4")
    args = parser.parse_args()
    loopback_ok = check_api("127.0.0.1")
    selector = Path(__file__).resolve().parents[1] / ".local/api/backend"
    if (selector.exists() and selector.read_text().strip() in ("gsq325", "gsq-arc", "gsq-fast")
            and not selector.with_name("gsq-tailscale").is_file()):
        print("GSQ 的 Tailscale 入口未启用，当前只在本机提供 API。")
        if loopback_ok:
            check_chatbox("127.0.0.1")
        return loopback_ok
    status = tailscale("status", "--json")
    if status.returncode:
        sys.exit("无法读取 Tailscale 状态，请检查 tailscale status。")
    state = json.loads(status.stdout)
    local = state.get("Self") or {}
    host = ipv4(local)
    if state.get("BackendState") != "Running" or not local.get("Online") or not host:
        sys.exit("电脑未连接 Tailscale 或没有 Tailscale IPv4。")
    ok = check_api(host) and loopback_ok
    if ok:
        check_chatbox(host)
    peers = {ipv4(p): p for p in (state.get("Peer") or {}).values() if ipv4(p)}
    if not args.peer:
        for ip, node in peers.items():
            print(ip, node.get("OS", ""), "在线" if node.get("Online") else "离线")
        print("指定一台设备检查隧道，运行 bash serina.sh api-doctor 设备IP")
        return ok
    ip = str(args.peer)
    if ip not in peers:
        sys.exit("电脑的 Tailscale 设备列表里没有这个 IP，请核对设备地址和所属网络。")
    if not peers[ip].get("Online"):
        sys.exit(f"{ip} 显示离线，请在该设备上打开 Tailscale 并连接。")
    print(ip, "在线", flush=True)
    for name, flags in (("基础探测", []), ("WireGuard 隧道探测", ["--tsmp"])):
        result = tailscale("ping", "--c=2", "--timeout=3s", "--until-direct=false", *flags, ip)
        if "pong from " not in result.stdout:
            sys.exit(f"{name}未收到回应，请检查 Tailscale 连接和控制服务器的版本兼容性。")
        print(name, "收到回应", flush=True)
    if ok:
        print(f"隧道测试通过。可在该设备上直接打开 http://{host}:8787/v1/models 检查 HTTP 连接。")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
