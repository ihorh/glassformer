import re
from pathlib import Path
from typing import Final, Literal

DESIGN_DIR: Final[Path] = Path(__file__).parents[2] / "docs" / "design"

MARK_PATH: Final[Path] = DESIGN_DIR / "glassformer-mark.svg"
LOCKUP_PATH: Final[Path] = DESIGN_DIR / "glassformer-lockup.svg"
FAVICON_PATH: Final[Path] = DESIGN_DIR / "glassformer-favicon.png"

# The SVGs switch colors with the browser's color scheme, which can differ from
# the app's theme, and Safari ignores the switch. themed_svg fixes the colors
# for one theme instead.
_LIGHT_STYLE: Final[str] = "<style>.pane{fill:#30363d}.name{fill:#1f2328}</style>"
_DARK_STYLE: Final[str] = "<style>.pane{fill:#0d1117}.name{fill:#e6edf3}</style>"


def themed_svg(path: Path, theme: Literal["light", "dark"]) -> str:
    """Return the SVG at `path` with its colors fixed for the app's theme."""
    style = _LIGHT_STYLE if theme == "light" else _DARK_STYLE
    svg = path.read_text(encoding="utf-8")
    return re.sub(r"<style>.*?</style>", style, svg, count=1, flags=re.DOTALL)


# Styles for boxes on any page, picked by the container's key: a key that
# starts with "lines-" gets a gray tint, for notes that walk through code line
# by line, and one that starts with "note-" gets a bar in the app's accent. A
# plain bordered container, such as a code output box, keeps Streamlit's style.
BOX_STYLES: Final[str] = """
<style>
[class*="st-key-lines-"] {
    background: rgba(128, 128, 128, 0.07);
    border-radius: 0.5rem;
    padding: 1rem;
}
[class*="st-key-note-"] {
    background: rgba(122, 144, 238, 0.08);
    border-left: 4px solid #7a90ee;
    border-radius: 0.25rem;
    padding: 1rem;
}
</style>
"""
