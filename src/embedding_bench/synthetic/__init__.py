"""Fully artificial fixtures used to verify the statistical core."""

from .generators import generate_embedding_fixture, generate_score_fixture
from .worlds import WORLD_SPECS, world_spec

__all__ = ["WORLD_SPECS", "generate_embedding_fixture", "generate_score_fixture", "world_spec"]
