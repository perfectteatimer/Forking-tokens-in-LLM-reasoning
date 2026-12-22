"""Create the experiments table."""

import sqlalchemy as sa
from alembic import op

revision = "001"
down_revision = None


def upgrade():
    op.create_table(
        "experiments",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("name", sa.String(100), nullable=False),
        sa.Column("model", sa.String(100), nullable=False),
        sa.Column("window_start", sa.Integer, nullable=False),
        sa.Column("window_end", sa.Integer, nullable=False),
        sa.Column("correct_answer", sa.String(100), nullable=False),
        sa.Column("distribution_before", sa.JSON, nullable=False),
        sa.Column("distribution_after", sa.JSON, nullable=False),
        sa.Column("metrics", sa.JSON, nullable=False),
        sa.Column("is_demo", sa.Boolean, nullable=False),
    )
    op.create_index("ix_experiments_model", "experiments", ["model"])


def downgrade():
    op.drop_table("experiments")
