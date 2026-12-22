"""Teacher-force stored Qwen trunks once and export per-token scores in bits."""

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import sys
import tempfile
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import torch

# If a trunk lacks an HF revision, reuse the pinned snapshot for its size.
REVISIONS = {
    "Qwen/Qwen3.5-9B": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    "Qwen/Qwen3.5-4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
}

FIELDS = (
    "trunk_id",
    "position",
    "surprise_bits",
    "sampler_entropy_bits",
    "model_entropy_bits",
    "zero_pi",
    "model_surprise_bits",
)


def distribution_bits(logits, targets):
    logp = logits.log_softmax(dim=1)
    chosen = logp.gather(1, targets[:, None]).squeeze(1)
    entropy = torch.special.entr(logp.exp()).sum(1)
    return -chosen / math.log(2), entropy / math.log(2)


def sampler_logits(logits, cfg, first_seen, start):
    """Apply the sampling controls in the archive, in vLLM order."""
    temperature, k, p = cfg["temperature"], cfg["top_k"], cfg["top_p"]
    if not (temperature > 0 and k >= -1 and 0 < p <= 1):
        raise ValueError("Invalid temperature, top_k or top_p")
    if (
        cfg.get("repetition_penalty", 1) != 1
        or cfg.get("min_p", 0) != 0
        or cfg.get("frequency_penalty", 0) != 0
    ):
        raise ValueError("Unsupported repetition_penalty, min_p or frequency_penalty")

    # Presence is binary and only concerns earlier *response* tokens. AIME-90
    # uses a penalty of 2.0, unlike the other sampling configurations.
    if penalty := cfg.get("presence_penalty", 0):
        positions = torch.arange(start, start + len(logits), device=logits.device)
        logits = logits - penalty * (first_seen[None, :] < positions[:, None])
    logits = logits / temperature
    if p == 1:
        if 0 < k < logits.shape[1]:
            cutoff = logits.topk(k).values[:, -1:]
            logits.masked_fill_(logits < cutoff, -torch.inf)
        return logits

    # Keep ties at the kth score. Compute nucleus mass after top-k, discarding
    # the ascending lower tail up to 1-p as in the original A1 implementation.
    ordered, indices = logits.sort(dim=1)
    if 0 < k < logits.shape[1]:
        ordered.masked_fill_(ordered < ordered[:, -k, None], -torch.inf)
    reject = ordered.softmax(1).cumsum(1) <= 1 - p
    reject[:, -1] = False
    ordered.masked_fill_(reject, -torch.inf)
    return logits.scatter_(1, indices, ordered)


def score_tokens(hidden, response, head, cfg, chunk):
    # The last prompt state predicts response[0]. The input sequence omits
    # the final response token so the last state predicts that token (often EOS).
    predictors = hidden[-len(response) :]
    if len(predictors) != len(response) or chunk < 1:
        raise ValueError("Invalid predictor count or chunk size")
    first_seen = None
    for start in range(0, len(response), chunk):
        logits = head(predictors[start : start + chunk]).float()
        if first_seen is None and cfg.get("presence_penalty", 0):
            first_seen = response.new_full((logits.shape[1],), len(response))
            first_seen.scatter_reduce_(
                0, response, torch.arange(len(response), device=response.device), "amin"
            )
        targets = response[start : start + chunk]
        raw, raw_entropy = distribution_bits(logits, targets)
        sampled = sampler_logits(logits, cfg, first_seen, start)
        surprise, entropy = distribution_bits(sampled, targets)
        rows = torch.stack([surprise, entropy, raw_entropy, raw], dim=1)
        for i, (s, h, h_raw, s_raw) in enumerate(rows.tolist(), start):
            if not all(map(math.isfinite, (h, h_raw, s_raw))) or math.isnan(s) or s < 0:
                raise ValueError(f"Invalid probabilities at response token {i}")
            # Replaying archived IDs can move a token outside top-k/p. Preserve
            # +inf and flag it rather than silently flooring or mixing scores.
            yield i, s, h, h_raw, int(math.isinf(s)), s_raw


def vision_inputs(input_ids, images, processor, config):
    mask = input_ids == config.image_token_id
    if not images:
        if mask.any():
            raise ValueError("Missing image for archived prompt")
        return {}
    from PIL import Image

    pixels = processor(
        images=[Image.open(BytesIO(b)).convert("RGB") for b in images],
        return_tensors="pt",
    )
    grid = pixels["image_grid_thw"]
    expected = grid.prod(-1) // config.vision_config.spatial_merge_size**2
    if mask.sum().item() != expected.sum().item():
        raise ValueError("Image processor grid disagrees with archived image token count")
    return {
        "pixel_values": pixels["pixel_values"].to(input_ids.device),
        "image_grid_thw": grid.to(input_ids.device),
        "mm_token_type_ids": mask.long(),
    }


def checkpoint(row, cfg):
    model = cfg["model"]
    if model not in {"Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-4B"}:
        raise ValueError(f"Unexpected checkpoint: {model}")
    if model.rsplit("/", 1)[-1] != row["model"]:
        raise ValueError(f"Model mismatch between trunk and sampling config: {model}")
    # One 4B trunk has a server metadata fingerprint instead of an HF SHA.
    for revision in (row.get("model_revision"), cfg.get("revision")):
        if revision and re.fullmatch(r"[a-fA-F0-9]{40}", revision):
            return model, revision
    return model, None


def load_qwen(model, device, revision=None):
    from transformers import Qwen3_5ForConditionalGeneration

    return (
        Qwen3_5ForConditionalGeneration.from_pretrained(
            model,
            revision=revision,
            local_files_only=True,
            attn_implementation="sdpa",
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        )
        .eval()
        .to(device)
    )


def write_tokens(data, parts, args):
    from transformers import AutoImageProcessor

    groups = defaultdict(list)
    for tid, row in data.trunks.items():
        if (parts / f"{tid}.csv").exists():
            print(f"Resume: {tid}", file=sys.stderr)
            continue
        model, revision = checkpoint(row, data.sampling[row["sampling_id"]])
        groups[model, revision or REVISIONS[model]].append(tid)
    device = torch.device(args.device)
    for (model, revision), ids in groups.items():
        net = load_qwen(model, device, revision)
        print(f"{model} {revision} on {device}", file=sys.stderr)
        processor = None
        for tid in sorted(ids):
            row = data.trunks[tid]
            cfg = data.sampling[row["sampling_id"]]
            prompt, response = row["prompt_token_ids"], row["response_token_ids"]
            if not prompt or not response or len(response) != row["seq_len"]:
                raise ValueError(f"Missing or incomplete token IDs for {tid}")
            tokens = torch.tensor(prompt + response, device=device, dtype=torch.long)
            inputs = tokens[None, :-1]
            images = data.images.get(tid, [])
            if images and processor is None:
                processor = AutoImageProcessor.from_pretrained(
                    model, revision=revision, local_files_only=True
                )
            visual = vision_inputs(inputs, images, processor, net.config)
            # A single causal pass avoids chunked recurrent-cache resets. Chunk
            # only the vocabulary projection so no [trunk, vocab] is allocated.
            hidden = net.model(
                input_ids=inputs, **visual, use_cache=False, return_dict=True
            ).last_hidden_state[0]
            zeros = 0
            path = parts / f"{tid}.part"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                for record in score_tokens(
                    hidden, tokens[len(prompt) :], net.lm_head, cfg, args.head_chunk
                ):
                    writer.writerow((tid, *record))
                    zeros += record[4]
            path.replace(parts / f"{tid}.csv")
            print(f"{tid}: tokens={len(response)} zero_pi={zeros}", file=sys.stderr)
            del hidden
        del net


def prepare_parts(args):
    parts = args.output.with_name(args.output.name + ".parts")
    parts.mkdir(parents=True, exist_ok=True)
    spec = {
        "device": args.device,
        "head_chunk": args.head_chunk,
        "torch": torch.__version__,
        "revisions": REVISIONS,
    }
    for key, path in {
        "archive": args.archive,
        "labels": args.labels,
        "scorer": Path(__file__),
        "loader": Path(__file__).with_name("dataset.py"),
        "constants": Path(__file__).with_name("__init__.py"),
    }.items():
        with path.open("rb") as f:
            spec[key] = hashlib.file_digest(f, "sha256").hexdigest()
    manifest = parts / "_run.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != spec:
            raise ValueError("Incompatible checkpoint files. Use a new --output.")
    else:
        manifest.write_text(json.dumps(spec, indent=2) + "\n")
    return parts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--head-chunk", type=int, default=64)
    args = parser.parse_args()
    if args.head_chunk < 1 or args.output.exists():
        parser.error("Use a positive head chunk and a new output file")

    from .dataset import load_dataset

    data = load_dataset(args.archive, args.labels)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    parts = prepare_parts(args)
    with torch.no_grad():
        write_tokens(data, parts, args)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        path = Path(tmp) / "tokens.csv"
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(FIELDS)
            for tid, row in data.trunks.items():
                with (parts / f"{tid}.csv").open(encoding="utf-8") as part:
                    check = [(t, int(p)) for t, p, *_ in csv.reader(part)]
                    if check != [(tid, p) for p in range(row["seq_len"])]:
                        raise ValueError(f"Invalid checkpoint for {tid}")
                    part.seek(0)
                    shutil.copyfileobj(part, file)
        path.rename(args.output)


if __name__ == "__main__":
    main()
