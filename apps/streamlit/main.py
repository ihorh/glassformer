from typing import Final

import streamlit as st

import design
from config import GITHUB_README_URL, GITHUB_REPO_URL

APP_TITLE: Final[str] = "glassformer"

theme = st.context.theme.type or "dark"
st.set_page_config(page_icon=design.FAVICON_PATH)
st.logo(
    design.themed_svg(design.LOCKUP_PATH, theme),
    size="large",
    icon_image=design.themed_svg(design.MARK_PATH, theme),
)


pg = st.navigation(
    {
        # * 0x
        "Introduction": [
            st.Page(
                "pages/page_00_intro.py",
                title=f"Overview · {APP_TITLE}",
                default=True,
                url_path="/main",
            ),
        ],
        # * 1x
        "The Model": [
            st.Page(
                "pages/page_10_vocabulary.py",
                title="Tokens and Vocabulary",
            )
        ],
        # * 9x
        "Other": [
            st.Page(
                "pages/page_90_placeholder.py",
                title="About",
            )
        ],
    }
)

pg.run()

# * ========================================
# * Footers
# * ========================================

LICENSE_NOTE_SHORT: Final[str] = f"&copy; 2026 Ihor H. · [See README.md]({GITHUB_README_URL})"
LICENSE_NOTE_LONG: Final[str] = "&copy; 2026 Ihor H. · Code licensed under MIT · Article text licensed under CC BY 4.0"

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
