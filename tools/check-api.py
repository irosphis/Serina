"""Exercise Serina's local Chat Completions interface without logging the key."""
import http.client
import json
from pathlib import Path
import time

root = Path(__file__).resolve().parents[1]
key = (root / ".local/api/key").read_text().strip()
host = "127.0.0.1"


def request(path, data=None, token=key):
    conn = http.client.HTTPConnection(host, 8787, timeout=90)
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    conn.request("GET" if data is None else "POST", path, body=json.dumps(data) if data is not None else None,
                 headers=headers)
    return conn.getresponse()


def expect(response, status):
    if response.status != status:
        raise SystemExit(f"Expected HTTP {status}, got {response.status}: {response.read(200)!r}")
    return response


for path in ("/v1/models", "/v1/chat/completions"):
    body = None if path.endswith("models") else {}
    for bad_key in ("", "invalid-key"):
        expect(request(path, body, token=bad_key), 401).close()
expect(request("/health", token=""), 401).close()
for path in ("/", "/api/config", "/api/logs", "/api/restart"):
    expect(request(path), 404).close()
print("密钥检查与管理界面检查通过", flush=True)

for _ in range(90):
    response = request("/v1/models")
    if response.status != 503:
        break
    response.close()
    time.sleep(1)
models = json.load(expect(response, 200))["data"]
model = next(item for item in models if item["id"] == "serina")
context = model["context_length"]
assert context in (32768, 65536, 131072, 262144) and model["max_completion_tokens"] == context - 1, model
print(f"模型 serina，{context//1024}K 上下文，输出按剩余上下文分配", flush=True)

def chat(messages, **options):
    return expect(request("/v1/chat/completions", dict(model="serina", messages=messages, temperature=0, **options)), 200)

turns = [{"role": "user", "content": "展会原在南厅，改到了北厅。只回复新地点，不加标点。"}]
reply = json.load(chat(turns, stream=False))["choices"][0]["message"]
assert reply["content"].strip(" 。\n") == "北厅", reply
turns.extend([{"role": "assistant", "content": reply["content"]}, {"role": "user", "content": "原定在哪？只回复地点。"}])
reply = json.load(chat(turns, max_completion_tokens=context))["choices"][0]["message"]
assert reply["content"].strip(" 。\n") == "南厅", reply
print("未指定输出上限与按整窗请求的多轮追问通过", flush=True)

t0 = time.monotonic()
response = chat([{"role": "user", "content": "写一篇八百字以上的中文科普文章，解释潮汐与月球的关系。直接写正文。"}],
                stream=True, stream_options={"include_usage": True}, max_tokens=192)
assert response.getheader("Content-Type", "").startswith("text/event-stream")
first, last, count, done = None, None, 0, False
pieces = []
for line in response:
    if not line.startswith(b"data:"):
        continue
    payload = line[5:].strip()
    if payload == b"[DONE]":
        done = True
        break
    event = json.loads(payload)
    if event.get("usage"):
        count = event["usage"]["completion_tokens"]
    for choice in event.get("choices", []):
        part = choice["delta"].get("content")
        if part:
            pieces.append(part)
            last = time.monotonic()
            first = first or last
response.close()
assert done and len(pieces) > 1 and "潮汐" in "".join(pieces) and count == 192, (done, len(pieces), count)
print(f"流式响应通过。首字 {first - t0:.2f} 秒，{count} 词元，约 {(count - 1)/(last - first):.1f} 词元/秒。")
