import re
from functools import partial
from pathlib import Path
from typing import Final

import streamlit as st

import design
from config import GITHUB_README_URL, GITHUB_REPO_URL

APP_TITLE: Final[str] = "glassformer"
PAGES_DIR: Final[Path] = Path(__file__).parent / "pages"

# A Markdown link to one of the app's pages, such as
# [Appendix 1: How LLMs Differ](/how-llms-differ). Links to other sites never
# match.
APP_LINK: Final = re.compile(r"\[([^\]]+)\]\((/[a-z0-9-]+)\)")

theme = st.context.theme.type or "dark"
st.set_page_config(page_icon=design.FAVICON_PATH)
st.logo(
    design.themed_svg(design.LOCKUP_PATH, theme),
    size="large",
    icon_image=design.themed_svg(design.MARK_PATH, theme),
)
st.html(design.BOX_STYLES)


def show_markdown(name: str) -> None:
    """Show a Markdown file from `PAGES_DIR`, with app links in the same tab.

    `st.markdown` opens every link in a new tab, so links to the app's own
    pages become HTML links with `target="_self"`.
    """
    text = (PAGES_DIR / name).read_text(encoding="utf-8")
    text = APP_LINK.sub(r'<a href="\2" target="_self">\1</a>', text)
    st.markdown(text, unsafe_allow_html=True)


PAGES: Final = {
    # * 0x
    "Introduction": [
        st.Page(partial(show_markdown, "page_00_intro.md"), title=f"Overview · {APP_TITLE}", default=True),
    ],
    # * 1x
    "The Reversal Model": [
        st.Page(
            partial(show_markdown, "page_10_how_small.md"),
            title="How Small Can a Transformer Be?",
            url_path="how-small",
        ),
        st.Page(partial(show_markdown, "page_11_one_pass.md"), title="One Pass through the Model", url_path="one-pass"),
        st.Page("pages/page_12_run.py", title="Running the Model", url_path="running-the-model"),
        st.Page("pages/page_13_where_it_looks.py", title="Where the Model Looks", url_path="where-the-model-looks"),
        st.Page("pages/page_14_embeddings.py", title="Embeddings", url_path="embeddings"),
    ],
    # * 8xx
    "Appendices": [
        st.Page(partial(show_markdown, "page_801_llms.md"), title="How LLMs Differ", url_path="how-llms-differ"),
        st.Page(partial(show_markdown, "page_802_batches.md"), title="Batches", url_path="batches"),
        st.Page(
            partial(show_markdown, "page_803_reading_a_model.md"), title="Reading a Model", url_path="reading-a-model"
        ),
    ],
    # * 9x
    "Other": [
        st.Page("pages/page_90_placeholder.py", title="About", url_path="about"),
    ],
}

pg = st.navigation(PAGES)
pg.run()

# * ========================================
# * Previous and next links
# * ========================================

st.divider()

page_order = [page for section in PAGES.values() for page in section]
page_index = next(i for i, page in enumerate(page_order) if page.url_path == pg.url_path)

col_prev, col_next = st.columns(2)
if page_index > 0:
    prev_page = page_order[page_index - 1]
    col_prev.page_link(prev_page, label=prev_page.title, icon=":material/arrow_back:")
if page_index + 1 < len(page_order):
    next_page = page_order[page_index + 1]
    with col_next.container(horizontal_alignment="right"):
        st.page_link(next_page, label=next_page.title, icon=":material/arrow_forward:", icon_position="right")

# * ========================================
# * Footers
# * ========================================

LICENSE_NOTE_SHORT: Final[str] = f"&copy; 2026 Ihor H. · [See README.md]({GITHUB_README_URL})"
LICENSE_NOTE_LONG: Final[str] = (
    "&copy; 2026 Ihor H. · Code licensed under MIT · Article text licensed under CC BY 4.0"
    " · The glassformer logo: all rights reserved"
)

with st.sidebar.container(key="sidebar_bottom"):
    st.divider()
    st.caption(f"[View the source on GitHub]({GITHUB_REPO_URL})")
    st.caption(LICENSE_NOTE_SHORT)

st.html("""
<style>
    .st-key-sidebar_bottom {
        position: absolute;
        bottom: 10px;
    }
</style>
""")

st.divider()

st.caption(f"""
{LICENSE_NOTE_LONG}

This is a learning project, and the explanations may contain mistakes.
Corrections are welcome on [GitHub]({GITHUB_REPO_URL}).
""")
