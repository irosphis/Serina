"""Exercise Serina's local Chat Completions interface without logging the key."""
import argparse
import http.client
import json
from pathlib import Path
import runpy
import statistics
import time

parser = argparse.ArgumentParser(description=__doc__)
suite = parser.add_mutually_exclusive_group()
suite.add_argument("--speed", action="store_true", help="Run the three 384-token Chinese streaming prompts")
suite.add_argument("--soak", action="store_true", help="Repeat the same three prompts six times")
args = parser.parse_args()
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
assert context in (32768, 65536, 131072, 262144, 524288) and model["max_completion_tokens"] == context - 1, model
print(f"模型 serina，{context//1024}K 上下文，输出按剩余上下文分配", flush=True)

def chat(messages, **options):
    return expect(request("/v1/chat/completions", dict(model="serina", messages=messages, temperature=0, **options)), 200)

turns = [{"role": "user", "content": "展会原在南厅，改到了北厅。只回复新地点，不加标点。"}]
first_turn = json.load(chat(turns, stream=False))
reply = first_turn["choices"][0]["message"]
assert reply["content"].strip(" 。\n") == "北厅", reply
turns.extend([{"role": "assistant", "content": reply["content"]}, {"role": "user", "content": "原定在哪？只回复地点。"}])
follow_up = json.load(chat(turns, max_completion_tokens=context))
reply = follow_up["choices"][0]["message"]
assert reply["content"].strip(" 。\n") == "南厅", reply
if model.get("backend") in ("gsq-fast", "qwen4exp_nf4"):
    usage = follow_up["usage"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    assert first_turn["usage"]["prompt_tokens"] - 4 <= cached < usage["prompt_tokens"], usage
    print(f"追问复用 {cached}/{usage['prompt_tokens']} 个输入词元", flush=True)
    isolated = json.load(chat(turns, max_tokens=12, user="api-test-independent"))
    assert not isolated["usage"].get("prompt_tokens_details", {}).get("cached_tokens"), isolated["usage"]
print("未指定输出上限与按整窗请求的多轮追问通过", flush=True)


def check_tools():
    # Exercise the real tokenizer and worker pipe without contacting an outside service.
    fn = dict(name="lookup_code", description="查询指定商品编号对应的库存代码。",
              parameters=dict(type="object", properties={"id": dict(type="string", description="商品编号")},
                              required=["id"], additionalProperties=False))
    tools = [dict(type="function", function=fn)]
    messages = [dict(role="user", content="请调用 lookup_code 函数查询商品 KJ-7826 的库存代码，"
                                         "禁止猜测。得到查询结果后，仅回答库存代码。")]
    first = json.load(chat(messages, tools=tools, tool_choice="auto", parallel_tool_calls=False,
                           max_tokens=128))["choices"][0]
    assert first["finish_reason"] == "tool_calls", first
    call, = first["message"]["tool_calls"]
    assert call["function"]["name"] == fn["name"] and call["id"], call
    assert json.loads(call["function"]["arguments"]) == {"id": "KJ-7826"}, call
    if model["backend"] == "qwen4exp_nf4":
        # Exercise a client that consumes deltas. No external function is executed.
        args, names, ids, reasons = [], [], [], []
        done = False
        with chat(messages, tools=tools, tool_choice="auto", parallel_tool_calls=False,
                  stream=True, max_tokens=128, user="api-test-tool-stream") as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                for choice in json.loads(data)["choices"]:
                    if choice.get("finish_reason"):
                        reasons.append(choice["finish_reason"])
                    for delta in choice["delta"].get("tool_calls", []):
                        assert delta["index"] == 0, delta
                        if delta.get("id"):
                            ids.append(delta["id"])
                        function = delta.get("function", {})
                        if function.get("name"):
                            names.append(function["name"])
                        args.append(function.get("arguments", ""))
        assert done and reasons == ["tool_calls"] and len(ids) == 1 and names == [fn["name"]]
        assert json.loads("".join(args)) == {"id": "KJ-7826"}
        print("流式工具调用的名称、参数和结束信号通过", flush=True)
    messages.extend([first["message"], dict(role="tool", tool_call_id=call["id"], content='{"stock_code":"T-1378"}')])
    last = json.load(chat(messages, tools=tools, max_tokens=64))["choices"][0]
    assert last["finish_reason"] == "stop" and "T-1378" in last["message"]["content"], last
    print("函数选择、参数和工具结果回传通过", flush=True)


if model.get("backend") in ("gsq-fast", "gsq-arc", "qwen4exp_nf4"):
    check_tools()


def stream(prompt, limit):
    t0 = time.monotonic()
    response = chat([{"role": "user", "content": prompt}], stream=True,
                    stream_options={"include_usage": True}, max_tokens=limit)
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
    if not (done and len(pieces) > 1 and count == limit and last > first):
        raise RuntimeError(f"Stream interrupted or short: done={done}, pieces={len(pieces)}, usage={count}")
    latency, rate = first - t0, (count - 1)/(last - first)
    print(f"首字 {latency:.3f} 秒，{count} 词元，约 {rate:.2f} 词元/秒", flush=True)
    return "".join(pieces), latency, rate


text, _, _ = stream("写一篇八百字以上的中文科普文章，解释潮汐与月球的关系。直接写正文。", 192)
assert "潮汐" in text
if args.speed or args.soak:
    # Same prompts as the local NF4 test. Each request starts a fresh chat.
    prompts = list(runpy.run_path(str(root / "tools/workload.py"))["speed"]())
    prompts = [prompt for prompt in prompts[1:] if prompt != "/clear"]
    print("开始连续生成", flush=True)
    results = [stream(prompt, 384) for prompt in prompts * (6 if args.soak else 1)]
    if args.soak:
        same = sum(result[0] == results[i % len(prompts)][0] for i, result in enumerate(results))
        print(f"与首轮相同的回答共 {same}/{len(results)} 段")
    print(f"{len(results)} 轮，首字中位数 {statistics.median(r[1] for r in results):.3f} 秒，"
          f"生成中位数 {statistics.median(r[2] for r in results):.2f} 词元/秒")
