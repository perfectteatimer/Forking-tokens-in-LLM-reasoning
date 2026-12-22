"""Rank 30-token windows using trunk logits and clusters of short continuations."""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import QWEN, SAMPLING, STEP, window_starts
from .metrics import token_surprisals
from .resample import N

KEY = ["task_id", "trunk_seed", "position"]
LOGIT_FEATURES = [
    "entropy_max",
    "entropy_sum",
    "varentropy_max",
    "varentropy_sum",
    "rank_max",
    "rank_sum",
    "rose_max",
    "rose_sum",
    "gap_max",
    "gap_sum",
    "surprise_max",
    "surprise_sum",
    "entropy_jump_max",
    "entropy_jump_sum",
    "position",
    "remaining",
    "open_tokens",
    "zero_pi",
]
CLUSTER_FEATURES = ["surprise", "entropy", "dispersion"]


def cluster_features(pieces, qwen_tokenizer, minilm_tokenizer, minilm_model):
    """Compute the three B1 features from the Qwen token IDs at one prefix.

    Pass the next trunk tokens first, then the tokens of its 100 continuations.
    Use the Qwen3.5-9B tokenizer and the all-MiniLM-L6-v2 tokenizer and model.
    """
    import torch

    if len(pieces) != N + 1:
        raise ValueError("Expected one trunk piece followed by its 100 continuations")
    texts = qwen_tokenizer.batch_decode(
        [piece[:STEP] for piece in pieces], skip_special_tokens=True
    )
    inputs = minilm_tokenizer(
        texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
    ).to(minilm_model.device)
    minilm_model.eval()
    with torch.inference_mode():
        hidden = minilm_model(**inputs).last_hidden_state
        mask = inputs.attention_mask.unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
    vectors = pooled.float().cpu().numpy()
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    # The experiment stored normalized vectors in float16 before computing distances.
    vectors = vectors.astype(np.float16).astype(np.float32)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    distances = np.clip(1 - vectors @ vectors.T, 0, 2)
    tree = linkage(distances[np.triu_indices(N + 1, 1)], method="average")
    clusters = fcluster(tree, t=0.33, criterion="distance")
    counts = np.unique(clusters[1:], return_counts=True)[1]
    shares = counts / N
    trunk_matches = np.count_nonzero(clusters[1:] == clusters[0])
    return {
        "surprise": -np.log((trunk_matches + 1) / (N + 1)),
        "entropy": -np.dot(shares, np.log(shares)),
        "dispersion": distances[1:, 1:][np.triu_indices(N, 1)].mean(),
    }


def held_trunk_scores(windows, columns):
    """Fit on the other trunks and predict every window of the held trunk."""
    features = windows[columns].copy()
    features[LOGIT_FEATURES] = features[LOGIT_FEATURES].replace(np.inf, 1000.0)
    features = features.replace([np.inf, -np.inf], np.nan)
    scores = pd.Series(index=windows.index, dtype=float, name="score")
    for _, held in windows.groupby(KEY[:2]):
        train = windows.drop(held.index)
        labels = train["strong"]
        if labels.nunique() == 1:
            scores.loc[held.index] = labels.mean()
            continue
        train_x = features.loc[train.index]
        medians = train_x.median().fillna(0)
        weights = 1 / train.groupby(KEY[:2])["position"].transform("size")
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.2,
                max_iter=1000,
                class_weight="balanced",
                random_state=17011,
            ),
        )
        model.fit(
            train_x.fillna(medians),
            labels,
            logisticregression__sample_weight=weights / weights.mean(),
        )
        scores.loc[held.index] = model.predict_proba(features.loc[held.index].fillna(medians))[:, 1]
    return scores


def logit_features(logits, targets, embedding):
    """A1 and A2 share the same sampling controls as the top-three experiment."""
    import torch

    from .surprisal import sampler_logits

    sampled = sampler_logits(logits, SAMPLING, None, 0)
    width = max(2, int(torch.isfinite(sampled).sum(1).max()))
    top, ids = sampled.topk(width)
    prob = top.softmax(1)
    logp = prob.clamp_min(1e-30).log()
    entropy = -(prob * logp).sum(1)
    # ROSE is entropy times the expected cosine distance of two token embeddings.
    direction = torch.zeros((len(logits), embedding.weight.shape[1]), device=logits.device)
    for start in range(0, width, 32):
        block = slice(start, start + 32)
        vectors = torch.nn.functional.normalize(embedding(ids[:, block]).float(), dim=-1)
        direction += (prob[:, block, None] * vectors).sum(1)
    return {
        "pi": (prob * (ids == targets[:, None])).sum(1),
        "entropy": entropy,
        "varentropy": (prob * (logp + entropy[:, None]).square()).sum(1),
        "rank": 1 + (logits > logits.gather(1, targets[:, None])).sum(1),
        "gap": prob[:, 0] - prob[:, 1],
        "rose": entropy * (1 - direction.square().sum(1)).clamp_min(0),
    }


def trunk_features(net, trunk, device):
    import torch

    prompt, response = trunk["prompt_token_ids"], trunk["response_token_ids"]
    tokens = torch.tensor(prompt + response, device=device)
    hidden = net.model(
        input_ids=tokens[None, :-1], use_cache=False, return_dict=True
    ).last_hidden_state[0, -len(response) :]
    blocks = []
    for pos in range(0, len(response), 24):
        logits = net.lm_head(hidden[pos : pos + 24]).float()
        targets = tokens[len(prompt) + pos : len(prompt) + pos + 24]
        stats = logit_features(logits, targets, net.get_input_embeddings())
        blocks.append({k: v.cpu().numpy() for k, v in stats.items()})
    return {k: np.concatenate([block[k] for block in blocks]) for k in blocks[0]}


def aggregate(signals):
    pi = signals["pi"].astype(float)
    entropy = signals["entropy"]
    features = {k: v for k, v in signals.items() if k != "pi"}
    features["entropy_jump"] = np.abs(np.diff(entropy, prepend=entropy[0]))
    features["surprise"] = token_surprisals(pi)
    for start in window_starts(len(pi)):
        sl = slice(start, start + STEP)
        row = {
            "position": start,
            "remaining": len(pi) - start,
            "open_tokens": int((pi[sl] < 1).sum()),
            "zero_pi": int((pi[sl] == 0).sum()),
        }
        for name, series in features.items():
            row[name + "_sum"] = float(series[sl].sum())
            row[name + "_max"] = float(series[sl].max())
        yield row


def extract(trunks, device):
    import torch
    from transformers import AutoModel, AutoTokenizer

    from .surprisal import load_qwen

    model = "sentence-transformers/all-MiniLM-L6-v2"
    tokenizer = AutoTokenizer.from_pretrained(QWEN, local_files_only=True)
    embed_tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    encoder = AutoModel.from_pretrained(model, local_files_only=True).eval().to(device)
    net = load_qwen(QWEN, torch.device(device))
    rows = []
    with torch.inference_mode():
        for trunk in trunks:
            stats = trunk_features(net, trunk, device)
            for row, point in zip(aggregate(stats), trunk["points"][:-1], strict=True):
                pos = row["position"]
                piece = trunk["response_token_ids"][pos : pos + STEP]
                b1 = cluster_features(
                    [piece, *point["pieces"]], tokenizer, embed_tokenizer, encoder
                )
                rows.append(
                    dict(task_id=str(trunk["task_id"]), trunk_seed=trunk["trunk_seed"], **row, **b1)
                )
    return pd.DataFrame(rows)


def scores(windows):
    # The pilot assigned 1000 to a zero-probability token, above all finite scores.
    result = pd.DataFrame(
        {
            "A1": windows.surprise_sum.mask(windows.zero_pi > 0, 1000.0),
            "entropy_mean": windows.entropy_sum / STEP,
        }
    )
    if windows.groupby(KEY[:2]).ngroups > 1:
        result["A2"] = held_trunk_scores(windows, LOGIT_FEATURES)
        result["A2+B1"] = held_trunk_scores(windows, LOGIT_FEATURES + CLUSTER_FEATURES)
    return result
