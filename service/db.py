"""One row holds the input and calculated metrics for one 30-token window."""

import os

from sqlalchemy import JSON, URL, Boolean, Integer, String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from .schemas import ExperimentIn, Metrics


class Base(DeclarativeBase):
    pass


class Experiment(Base):
    __tablename__ = "experiments"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    model: Mapped[str] = mapped_column(String(100), index=True)
    window_start: Mapped[int] = mapped_column(Integer)
    window_end: Mapped[int] = mapped_column(Integer)
    correct_answer: Mapped[str] = mapped_column(String(100))
    distribution_before: Mapped[dict] = mapped_column(JSON)
    distribution_after: Mapped[dict] = mapped_column(JSON)
    metrics: Mapped[dict] = mapped_column(JSON)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False)


database_url = os.getenv("DATABASE_URL") or URL.create(
    "postgresql+psycopg",
    username="student",
    password=os.environ["POSTGRES_PASSWORD"],
    host="db",
    database="reasoning",
)
engine = create_engine(database_url)


def get_session():
    with Session(engine) as session:
        yield session


def list_experiments(session: Session, model: str | None, limit: int, offset: int):
    query = select(Experiment)
    if model is not None:
        query = query.where(Experiment.model == model)
    query = query.order_by(Experiment.id.desc()).offset(offset).limit(limit)
    return session.scalars(query).all()


def save(session: Session, data: ExperimentIn, metrics: Metrics, *, is_demo=False):
    row = Experiment(**data.model_dump(), metrics=metrics.model_dump(), is_demo=is_demo)
    session.add(row)
    session.commit()
    session.refresh(row)
    return row


def delete(session: Session, row: Experiment):
    session.delete(row)
    session.commit()
