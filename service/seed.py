"""Insert the read-only example once, including after a container restart."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from .analysis import compare
from .db import Experiment, engine, save
from .examples import DEMO


def seed(session: Session):
    if session.scalar(select(Experiment.id).where(Experiment.is_demo)) is None:
        save(session, DEMO, compare(DEMO), is_demo=True)


if __name__ == "__main__":
    with Session(engine) as session:
        seed(session)
