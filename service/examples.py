"""Published aggregate results from checkpoints 2 and 3."""

from .schemas import Benchmarks, ExperimentIn

DEMO = ExperimentIn(
    name="AIME 2026 · Task 7 · Seed 2",
    model="Qwen3.5-9B",
    window_start=480,
    window_end=510,
    correct_answer="396",
    distribution_before={"396": 65, "356": 31, "other": 4},
    distribution_after={"396": 14, "356": 84, "other": 2},
)

RESULTS = Benchmarks(
    pilot_windows=571,
    pilot_forks=6,
    pilot=[
        {"method": "A2 + B1", "fraction_for_full_recall": 0.159},
        {"method": "A1", "fraction_for_full_recall": 0.166},
        {"method": "A2", "fraction_for_full_recall": 0.175},
        {"method": "Mean entropy", "fraction_for_full_recall": 0.183},
        {"method": "Random", "fraction_for_full_recall": 0.647},
    ],
    trunks=30,
    picks=90,
    top_three=[
        {"method": "GPT-6.3 Astra (high)", "hits": 21, "trunks_hit": 18},
        {"method": "Mean entropy · sampler", "hits": 11, "trunks_hit": 10},
        {"method": "Mean entropy · raw", "hits": 11, "trunks_hit": 11},
        {"method": "Surprisal · raw", "hits": 6, "trunks_hit": 6},
        {"method": "Surprisal · sampler", "hits": 5, "trunks_hit": 5},
    ],
)
