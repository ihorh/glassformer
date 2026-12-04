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
