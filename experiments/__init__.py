"""Experiments on 30-token windows in language model responses."""

STEP = 30
TOP_K = 3
QWEN = "Qwen/Qwen3.5-9B"
SAMPLING = {"temperature": 0.6, "top_k": 20, "top_p": 0.95}


def window_starts(length):
    """Both the left and right prefix must have continuations."""
    return range(0, length - STEP, STEP)
