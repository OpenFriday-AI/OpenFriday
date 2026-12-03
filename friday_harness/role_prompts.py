"""Trusted, packaged instructions for Friday's built-in role profiles."""
from functools import lru_cache
from importlib.resources import files


@lru_cache(maxsize=None)
def load_role_prompt(profile: str) -> str:
    """Load a built-in profile. Callers supply a code constant, never a planner hint."""
    resource = files("friday_harness").joinpath("roles").joinpath(profile + ".md")
    return resource.read_text(encoding="utf-8").strip()
