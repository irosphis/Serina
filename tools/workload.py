"""Feed repeatable English prompts to a single Aila process via stdin."""
import argparse


def recall_prompt():
    colors = ["red", "blue", "purple", "green", "yellow"]
    records = [f"Record {i} has {(7 * i) % 31} {color} items. "
               for i, color in enumerate(colors * 31, 1)]
    return ("The file verification code is KJ-7826. Inventory follows. " + "".join(records)
            + "What is the file verification code from the beginning? Return only the full code.")


def check():
    yield "What is 37 plus 26? Reply with the number only."
    yield "/clear"
    yield "The flower show moved from Wednesday to Saturday. It takes place in North Hall. Reply with the new day and venue, separated by a comma."
    yield "What day was the flower show originally scheduled for? Give only the weekday."
    yield "/clear"
    yield recall_prompt()


def speed():
    yield "Reply with just the number 42."
    for topic in ("why stars are harder to see in cities", "how the Moon affects ocean tides", "how plants survive winter"):
        yield "/clear"
        yield f"Write at least 800 words for middle school students about {topic}. Start with the explanation."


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
