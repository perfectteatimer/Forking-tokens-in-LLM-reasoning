"""Sample a math solution, then continue it 100 times at each measured prefix."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from . import QWEN, SAMPLING, STEP

N = 100
BOX = re.compile(r"\\boxed\s*\{")
TEXT = re.compile(r"\\text\{([^{}]*)\}")
INTEGER = re.compile(r"[+-]?[0-9]+")
DIGIT_COMMA = re.compile(r"(?<=[0-9]),(?=[0-9])")


def last_box(text):
    """Find the last complete box, including an earlier one if the final box is open."""
    for match in reversed(list(BOX.finditer(text))):
        depth, escaped = 1, False
        for i in range(match.end(), len(text)):
            ch = text[i]
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[match.end() : i], match.start(), i + 1
    return None, -1, -1


def normalize(raw):
    value = "".join(str(raw).split()).replace("$", "").replace(r"\!", "")
    while TEXT.search(value):
        value = TEXT.sub(r"\1", value)
    value = DIGIT_COMMA.sub("", value)
    return str(int(value)) if INTEGER.fullmatch(value) else value


def messages(row):
    prompt = (
        "Please reason step by step, and put your final answer within \\boxed{}.\n\n"
        + row["problem"]
    )
    return [{"role": "user", "content": prompt}]


def branch_seed(base, task_id, position, resampling_id):
    value = json.dumps([base, task_id, position, resampling_id], separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:4], "big")


def outcome(text, finish_reason):
    raw, _, _ = last_box(text)
    if raw is not None:
        return normalize(raw)
    return "TRUNCATED" if finish_reason == "length" else "NO_BOXED"


def sample_task(row, llm, tokenizer, params, budget):
    task, seed = row["task_id"], row["seed"]
    prompt = list(
        tokenizer.apply_chat_template(
            messages(row),
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )
    results = llm.generate(
        [{"prompt_token_ids": prompt}],
        params(**SAMPLING, max_tokens=budget, seed=seed, detokenize=False),
        use_tqdm=False,
    )
    solution = results[0].outputs[0]
    trunk = list(solution.token_ids)
    points = []
    for pos in range(0, len(trunk), STEP):
        prefix = trunk[:pos]
        draws = llm.generate(
            [{"prompt_token_ids": prompt + prefix} for _ in range(N)],
            [
                params(
                    **SAMPLING,
                    max_tokens=budget - pos,
                    detokenize=False,
                    seed=branch_seed(seed, task, pos, i),
                )
                for i in range(N)
            ],
            use_tqdm=False,
        )
        if len(draws) != N:
            raise ValueError("Incomplete batch of continuations")
        counts, pieces = Counter(), []
        for draw in draws:
            suffix = draw.outputs[0]
            ids = list(suffix.token_ids)
            text = tokenizer.decode(prefix + ids, skip_special_tokens=True)
            counts[outcome(text, suffix.finish_reason)] += 1
            pieces.append(ids[:STEP])
        points.append({"position": pos, "counts": counts, "pieces": pieces})
    return {
        "task_id": task,
        "trunk_seed": seed,
        "model": QWEN,
        "sampling": SAMPLING,
        "max_tokens": budget,
        "correct": normalize(row["answer"]) if row.get("answer") is not None else None,
        "trunk_answer": outcome(
            tokenizer.decode(trunk, skip_special_tokens=True), solution.finish_reason
        ),
        "prompt_token_ids": prompt,
        "response_token_ids": trunk,
        "points": points,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", type=Path, help="Local JSONL with task_id, seed and problem")
    parser.add_argument("--output", type=Path, required=True, help="New local JSONL file")
    parser.add_argument("--max-tokens", type=int, default=10_000)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in args.tasks.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    seen = set()
    for row in rows:
        key = row["task_id"], row["seed"]
        if (
            any(type(x) is not int or x < 0 for x in key)
            or key in seen
            or not row["problem"].strip()
        ):
            parser.error("Expected unique nonnegative integer (task_id, seed) and a problem")
        seen.add(key)
    if not rows or args.max_tokens <= STEP or args.output.exists():
        parser.error("Provide tasks, a budget above 30 tokens and a new output file")

    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    # Resolve an existing cache entry. Never write the machine-specific path to the run.
    source = snapshot_download(QWEN, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    llm = LLM(
        model=source,
        enable_prefix_caching=True,
        language_model_only=True,
        max_model_len=args.max_tokens + 1024,
        generation_config="vllm",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        for row in rows:
            result = sample_task(row, llm, tokenizer, SamplingParams, args.max_tokens)
            print(json.dumps(result, ensure_ascii=False), file=stream, flush=True)


if __name__ == "__main__":
    main()
