"""HTTP routes for the research demo."""

from typing import Annotated

from fastapi import APIRouter, Body, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from experiments import STEP, TOP_K

from . import analysis, auth, db, schemas
from .examples import DEMO, RESULTS

router = APIRouter()
Sample = Annotated[
    schemas.ExperimentIn,
    Body(openapi_examples={"task7": {"summary": "AIME 2026, task 7", "value": DEMO.model_dump()}}),
]
Database = Annotated[Session, Depends(db.get_session)]
User = Annotated[str, Depends(auth.current_user)]


@router.get("/info")
def info() -> schemas.Info:
    return schemas.Info(
        name="Forking Tokens",
        description="Compare answer distributions and rank reasoning windows by surprisal.",
        window_size=STEP,
        top_k=TOP_K,
    )


@router.post("/auth/login")
def login(data: schemas.Login) -> schemas.Token:
    return auth.login(data)


@router.get("/benchmarks")
def benchmarks() -> schemas.Benchmarks:
    """Published pilot and top-three results. Each has a different evaluation protocol."""
    return RESULTS


@router.get("/analysis/example", tags=["analysis"])
def example() -> schemas.ExperimentIn:
    return DEMO


@router.post("/analysis/compare", tags=["analysis"])
def compare(data: Sample) -> schemas.Metrics:
    """Calculate metrics for one window without saving it."""
    return analysis.compare(data)


@router.post("/analysis/surprisal", tags=["analysis"])
def surprisal(window: schemas.Window) -> schemas.Score:
    """Sum the surprisal of 30 chosen tokens in nats. A zero probability gives score 1000."""
    return analysis.score(window)


@router.post("/analysis/ranking", tags=["analysis"])
def ranking(data: schemas.RankingIn) -> list[schemas.Score]:
    """Select three windows from one trunk. Earlier starts break ties."""
    return analysis.top_three(data.windows)


@router.get("/experiments", tags=["experiments"])
def experiments(
    session: Database,
    model: str | None = Query(None, min_length=1, max_length=100),
    limit: int = Query(10, ge=1, le=100),
    offset: int = Query(0, ge=0, le=2_147_483_647),
) -> list[schemas.ExperimentOut]:
    """Filter by exact model name, then return a page in descending ID order."""
    return db.list_experiments(session, model, limit, offset)


@router.post("/experiments", status_code=201, tags=["experiments"])
def create(data: Sample, session: Database, user: User) -> schemas.ExperimentOut:
    """Compute and save an experiment. Requires a Bearer token."""
    return db.save(session, data, analysis.compare(data))


def find(session: Session, experiment_id: int) -> db.Experiment:
    row = session.get(db.Experiment, experiment_id)
    if row is None:
        raise HTTPException(404, "Experiment not found")
    return row


@router.get("/experiments/{experiment_id}", tags=["experiments"])
def detail(experiment_id: int, session: Database) -> schemas.ExperimentOut:
    return find(session, experiment_id)


@router.delete("/experiments/{experiment_id}", status_code=204, tags=["experiments"])
def delete(experiment_id: int, session: Database, user: User) -> None:
    row = find(session, experiment_id)
    if row.is_demo:
        raise HTTPException(403, "The published example is read-only")
    db.delete(session, row)
