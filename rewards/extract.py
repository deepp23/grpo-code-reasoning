"""Pull the Python code out of a model's free-form response.

Models are told to put their final solution in a ```python fenced block. We
take the LAST fenced block (the model often shows scratch work first, then the
final answer). Falls back progressively so a slightly-misformatted-but-correct
answer still gets a chance to score.
"""

from __future__ import annotations

import re

_PYTHON_FENCE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_FENCE = re.compile(r"```\s*\n?(.*?)```", re.DOTALL)


def extract_code(text: str) -> str | None:
    """Return the extracted code, or None if nothing plausible was found."""
    if not text:
        return None

    matches = _PYTHON_FENCE.findall(text)
    if matches:
        return matches[-1].strip()

    matches = _ANY_FENCE.findall(text)
    if matches:
        return matches[-1].strip()

    # Last resort: if the whole response looks like code (has a def), use it.
    if "def " in text:
        return text.strip()

    return None
