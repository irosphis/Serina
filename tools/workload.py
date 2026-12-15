"""Feed repeatable Chinese prompts to a single Aila process via stdin."""
import argparse


def recall_prompt():
    records = [f"第{i}号记录的颜色是{c}色，数量是{(7 * i) % 31}。" for i, c in
               enumerate("红蓝紫绿黄" * 31, 1)]
    return ("资料开头写着：档案校验码为 KJ-7826。以下是库存明细。" + "".join(records)
            + "问题：开头的档案校验码是什么？只输出完整校验码。")


def check():
    yield "只回答数字，37 加 26 等于几？"
    yield "/clear"
    yield "请记住，栀子花展从周三改到周六，在北厅举行。只回答新的星期和地点，用逗号分隔。"
    yield "按照我刚才提供的信息，花展原定星期几？只回答星期。"
    yield "/clear"
    yield recall_prompt()


def speed():
    yield "请只回复数字 42。"
    for topic in ("城市夜空中的星光", "潮汐与月球", "植物如何度过冬季"):
        yield "/clear"
        yield f"请给初中生写一篇关于{topic}的中文科普文章，至少八百字，直接从正文开始。"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["check", "speed", "soak"])
    suite = parser.parse_args().suite
    if suite == "check":
        print("\n".join(check()))
    else:
        prompts = list(speed())
        print(prompts[0])
        print("\n".join(prompts[1:] * (6 if suite == "soak" else 1)))
    print("/quit")
