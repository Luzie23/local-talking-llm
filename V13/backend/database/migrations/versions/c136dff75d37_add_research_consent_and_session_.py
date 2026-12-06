"""add research consent and session metadata

Revision ID: c136dff75d37
Revises: afc6088b0e12
Create Date: 2026-12-02 15:41:02.040649

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'c136dff75d37'
down_revision: Union[str, Sequence[str], None] = 'afc6088b0e12'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None



def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "interview_sessions",
        sa.Column(
            "research_consent",
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
        ),
    )
    op.add_column(
        "interview_sessions",
        sa.Column(
            "research_consent_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
    )
    op.add_column(
        "interview_sessions",
        sa.Column("consent_version", sa.String(length=50), nullable=True),
    )
    op.add_column(
        "interview_sessions",
        sa.Column(
            "audio_consent",
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
        ),
    )
    op.add_column(
        "interview_sessions",
        sa.Column("experimental_condition", sa.String(length=100), nullable=True),
    )
    op.add_column(
        "interview_sessions",
        sa.Column("study_mode", sa.String(length=20), nullable=True),
    )
    op.add_column(
        "interview_sessions",
        sa.Column("model_name", sa.String(length=100), nullable=True),
    )
    op.add_column(
        "interview_sessions",
        sa.Column("model_provider", sa.String(length=50), nullable=True),
    )
    op.add_column(
        "interview_sessions",
        sa.Column("model_temperature", sa.Float(), nullable=True),
    )
    op.add_column(
        "interview_sessions",
        sa.Column("prompt_version", sa.String(length=100), nullable=True),
    )
    op.add_column(
        "interview_sessions",
        sa.Column("application_version", sa.String(length=100), nullable=True),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("interview_sessions", "application_version")
    op.drop_column("interview_sessions", "prompt_version")
    op.drop_column("interview_sessions", "model_temperature")
    op.drop_column("interview_sessions", "model_provider")
    op.drop_column("interview_sessions", "model_name")
    op.drop_column("interview_sessions", "study_mode")
    op.drop_column("interview_sessions", "experimental_condition")
    op.drop_column("interview_sessions", "audio_consent")
    op.drop_column("interview_sessions", "consent_version")
    op.drop_column("interview_sessions", "research_consent_at")
    op.drop_column("interview_sessions", "research_consent")
