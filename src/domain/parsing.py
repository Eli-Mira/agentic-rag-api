"""Extract and validate structured JSON from raw model text."""

from __future__ import annotations


def extract_json_object(text: str) -> str:
    """Return the outermost JSON object embedded in ``text``.

    Tolerates markdown code fences and chatty preambles; raises ValueError when
    no object is present. The result is still unvalidated - callers must run it
    through a Pydantic model.
    """
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in model output")
    return stripped[start : end + 1]
