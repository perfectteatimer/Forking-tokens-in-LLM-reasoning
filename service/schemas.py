"""JSON accepted and returned by the API."""

from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    StringConstraints,
    model_validator,
)

from experiments import STEP, TOP_K

Text = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=100, pattern=r"^[^\x00]+$"),
]
Count = Annotated[int, Field(strict=True, ge=0, le=1000)]
Counts = Annotated[dict[Text, Count], Field(min_length=1, max_length=32)]
Position = Annotated[int, Field(strict=True, ge=0, le=10_000_000, multiple_of=STEP)]
Probability = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]


class Info(BaseModel):
    name: str
    description: str
    window_size: int
    top_k: int


class Login(BaseModel):
    username: str
    password: SecretStr


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


class ExperimentIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Text
    model: Text
    window_start: Position
    window_end: Position
    correct_answer: Text
    distribution_before: Counts
    distribution_after: Counts

    @model_validator(mode="after")
    def check_window(self):
        if self.window_end != self.window_start + STEP:
            raise ValueError(f"A window spans {STEP} response tokens")
        n = sum(self.distribution_before.values())
        if not 1 <= n <= 1000 or n != sum(self.distribution_after.values()):
            raise ValueError("Both distributions must contain the same 1 to 1000 draws")
        return self


class Metrics(BaseModel):
    total_variation: float
    accuracy_before: float
    accuracy_after: float
    accuracy_delta: float
    dominant_answer_changed: bool
    entropy_before: float
    entropy_after: float
    kl_nats: float
    p_value: float = Field(
        description="One-window permutation test, without multiple-test correction"
    )


class ExperimentOut(ExperimentIn):
    model_config = ConfigDict(from_attributes=True)
    id: int
    is_demo: bool
    metrics: Metrics


class Window(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={"examples": [{"start": 0, "probabilities": [0.8] * STEP}]}
    )
    start: Position
    probabilities: list[Probability] = Field(min_length=STEP, max_length=STEP)


class RankingIn(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "windows": [
                        {"start": i * STEP, "probabilities": [p] * STEP}
                        for i, p in enumerate([0.95, 0.6, 0.9, 0.7])
                    ]
                }
            ]
        }
    )
    windows: list[Window] = Field(min_length=TOP_K, max_length=128)

    @model_validator(mode="after")
    def unique_starts(self):
        if len({w.start for w in self.windows}) != len(self.windows):
            raise ValueError("Window starts must be unique")
        return self


class Score(BaseModel):
    start: int
    end: int
    surprisal: float
    zero_probability: bool


class PilotResult(BaseModel):
    method: str
    fraction_for_full_recall: float


class TopThreeResult(BaseModel):
    method: str
    hits: int
    trunks_hit: int


class Benchmarks(BaseModel):
    pilot_windows: int
    pilot_forks: int
    pilot: list[PilotResult]
    trunks: int
    picks: int
    top_three: list[TopThreeResult]
