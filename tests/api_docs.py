"""Extract runnable examples from a named section of the public API guide."""

from pathlib import Path
import re


GUIDE = Path(__file__).resolve().parents[1] / "docs/api.md"


def section(heading: str) -> str:
    """Read one Markdown heading up to the next section or subsection."""
    parts = GUIDE.read_text(encoding="utf-8").split(f"\n{heading}\n")
    assert len(parts) == 2, f"Expected exactly one {heading!r} in {GUIDE}"
    return re.split(r"^#{2,6} ", parts[1], maxsplit=1, flags=re.MULTILINE)[0]


def python_blocks(heading: str) -> list[str]:
    blocks = re.findall(r"^```python\n(.*?)^```$", section(heading), re.MULTILINE | re.DOTALL)
    assert blocks, f"No Python examples under {heading!r} in {GUIDE}"
    return blocks
