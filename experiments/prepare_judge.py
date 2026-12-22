"""Build one independent judge request per trunk. No inference or evaluation."""

import argparse
import re
from pathlib import Path

from .dataset import load_dataset

TEMPLATE = Path(__file__).with_name("judge_rare.txt").read_text(encoding="utf-8")
MATH_OUTCOME = (
    r"Конечный ответ определяется по последней полной записи \boxed{…}. "
    "Отсутствие такого ответа тоже учитывается."
)
CODE_OUTCOME = (
    "Для каждого продолжения исход определяется тем, какие именно тесты проходит программа. "
    "Два разных набора пройденных тестов считаются разными исходами, "
    "даже если число пройденных тестов совпадает."
)


def condition(prompt, image_count):
    messages = re.findall(r"<\|im_start\|>(user|system)\n(.*?)<\|im_end\|>", prompt, re.DOTALL)
    if [role for role, _ in messages] not in (["user"], ["system", "user"]):
        raise ValueError("Unexpected Qwen chat structure")
    blocks = []
    for role, text in messages:
        if role == "system":
            blocks.append("Системное сообщение, которое получила Qwen\n\n" + text)
        else:
            text, n = re.subn(
                r"<\|vision_start\|>(?:<\|image_pad\|>)+<\|vision_end\|>",
                "[Рисунок к условию приложен отдельно.]",
                text,
            )
            if n != image_count:
                raise ValueError("Image count differs from Qwen prompt")
            blocks.append("Условие, которое получила Qwen\n\n" + text)
    return "\n\n".join(blocks)


def solution(response, windows):
    # A token boundary may bisect a UTF-8 character (√ at AIME-2024-I-08,
    # offset 2910). Display that character once in the right-hand window.
    parts = [w["text"] for w in windows]
    cursor = 0
    for i, part in enumerate(parts):
        if part.endswith("\ufffd") and i + 1 < len(parts) and parts[i + 1].startswith("\ufffd"):
            part = parts[i] = part.rstrip("\ufffd")
            char = response[cursor + len(part)]
            parts[i + 1] = char + parts[i + 1].lstrip("\ufffd")
        if not part or "\ufffd" in part or not response.startswith(part, cursor):
            raise ValueError(f"Window text disagrees with response at {windows[i]['start']}")
        cursor += len(part)

    blocks = [f"[{w['start']}, {w['end']})\n{text}" for w, text in zip(windows, parts)]
    # Even a 30-token tail can lack a measured right endpoint.
    if tail := response[cursor:]:
        blocks.append("Конец решения (только для контекста, выбирать нельзя)\n" + tail)
    return "\n\n".join(blocks)


def make_prompt(data, trunk_id):
    r = data.trunks[trunk_id]
    code = r["dataset"] == "livecodebench"
    images = data.images.get(trunk_id, [])
    return TEMPLATE.format(
        task="задачи по программированию" if code else "математической задачи",
        model=r["model"],
        samples=data.sampling[r["sampling_id"]]["n_rollouts"],
        outcome=CODE_OUTCOME if code else MATH_OUTCOME,
        sources="Используй только текст и приложенный к задаче рисунок."
        if images
        else "Используй только приложенный текст.",
        condition=condition(r["prompt"], len(images)),
        solution=solution(r["response"], data.windows[trunk_id]),
    )


def prepare(data, dest):
    dest.mkdir(parents=True, exist_ok=False)
    for t in data.trunks:
        (dest / f"{t}.txt").write_text(make_prompt(data, t), encoding="utf-8")
        for i, image in enumerate(data.images.get(t, []), start=1):
            (dest / f"{t}-fig{i}.png").write_bytes(image)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    prepare(load_dataset(args.archive, args.labels), args.output)
