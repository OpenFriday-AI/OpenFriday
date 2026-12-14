"""Trusted, packaged instructions for Friday's built-in role profiles."""
import re
from functools import lru_cache
from importlib.resources import files


@lru_cache(maxsize=None)
def load_role_prompt(profile: str) -> str:
    """Load a built-in profile. Callers supply a code constant, never a planner hint."""
    resource = files("friday_harness").joinpath("roles").joinpath(profile + ".md")
    return resource.read_text(encoding="utf-8").strip()


def assistant_prefix(thinking: bool) -> str:
    """Use the native LFM3 open or pre-closed reasoning prefix."""
    return "<|im_start|>assistant\n" + ("<think>\n" if thinking else "<think></think>")


def assistant_history(content: str) -> str:
    """Normalize leading legacy markup without rewriting quoted tags in answers."""
    text = content.lstrip()
    match = re.match(r"^(?:<think></think>\s*)?<(?:thought|think)>", text, re.IGNORECASE)
    if match:
        text = text[match.end():]
    close = re.search(r"</(?:think|thought)>", text, re.IGNORECASE)
    if close:
        prefix = text[:close.start()]
        if match or not re.search(r"<(?:think|thought|tool_call|function=)", prefix, re.IGNORECASE):
            body = prefix if match else "\n" + prefix
            return "<think>" + body + "</think>" + text[close.end():]
    if match:
        return "<think>" + text + "\n</think>"
    return "<think></think>" + content
