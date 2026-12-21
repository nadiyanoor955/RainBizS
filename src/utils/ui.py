"""Streamlit UI helpers shared by all pages (theme CSS, cached context, KPI cards, empty states)."""
from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import streamlit as st

from src.utils.config import APP_NAME, APP_VERSION, load_settings

CSS = """
<style>
:root { --navy:#0b1f3a; --blue:#1f6feb; --sky:#6cb4ee; --bg:#f5f8fc; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1400px; }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#0b1f3a 0%,#12325c 100%); }
[data-testid="stSidebar"] * { color: #e8f0fb !important; }
[data-testid="stSidebar"] a[aria-current="page"] { background: rgba(108,180,238,.22) !important; border-radius: 8px; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.15); }
h1, h2, h3 { color: var(--navy); letter-spacing: -0.01em; }
.rb-header { background: linear-gradient(120deg,#0b1f3a 0%,#1f4f9a 100%); color: #fff; padding: 20px 26px; border-radius: 14px; margin-bottom: 18px; }
.rb-header h1 { color:#fff; margin:0; font-size: 1.7rem; }
.rb-header p { color:#cfe0f7; margin:4px 0 0 0; font-size: .95rem; }
.rb-kpi { background:#fff; border:1px solid #dbe5f2; border-left:5px solid var(--blue); border-radius:12px; padding:12px 16px; box-shadow:0 1px 3px rgba(11,31,58,.06); height:100%; }
.rb-kpi .l { font-size:.74rem; text-transform:uppercase; letter-spacing:.06em; color:#5b6f8a; }
.rb-kpi .v { font-size:1.55rem; font-weight:700; color:var(--navy); line-height:1.25; }
.rb-kpi .s { font-size:.78rem; color:#5b6f8a; }
.rb-kpi.good { border-left-color:#2e9e5b; } .rb-kpi.warn { border-left-color:#e0a100; } .rb-kpi.bad { border-left-color:#d64545; }
.rb-badge { display:inline-block; padding:2px 10px; border-radius:999px; font-size:.75rem; font-weight:600; margin-right:6px; }
.rb-badge.syn { background:#fff3cd; color:#7a5b00; } .rb-badge.obs { background:#d3efdd; color:#17613a; }
.rb-badge.usr { background:#e0e8ff; color:#233a8c; } .rb-badge.mdl { background:#ede3ff; color:#4b2c95; }
.rb-outcome { border-radius:14px; padding:18px 22px; color:#fff; font-size:1.35rem; font-weight:700; margin: 6px 0 12px 0; }
.rb-outcome small { display:block; font-weight:400; font-size:.9rem; opacity:.92; margin-top:4px; }
.rb-outcome.good { background:#2e9e5b; } .rb-outcome.warn { background:#c98f00; } .rb-outcome.bad { background:#c23b3b; } .rb-outcome.na { background:#6b7a90; }
.rb-note { background:#eef4fc; border-left:4px solid var(--sky); padding:10px 14px; border-radius:8px; font-size:.88rem; color:#26415f; margin:8px 0; }
</style>
"""


def ensure_app(page_file: str) -> None:
    """Pages are normally run through ``app.py`` (navigation, theme). If Streamlit starts one directly (a deep link opened on a fresh server),
    remember it and hand control to ``app.py``, which then returns to the requested page."""
    if not st.session_state.get("_rb_app_started"):
        st.session_state["_rb_target"] = Path(page_file).name
        st.switch_page("app.py")


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def header(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="rb-header"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>', unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "", tone: str = "") -> str:
    return f'<div class="rb-kpi {tone}"><div class="l">{html.escape(label)}</div><div class="v">{html.escape(str(value))}</div><div class="s">{html.escape(sub)}</div></div>'


def kpi_row(items: list[tuple], per_row: int | None = None) -> None:
    """items: (label, value[, sub[, tone]])"""
    n = per_row or len(items)
    for start in range(0, len(items), n):
        chunk = items[start:start + n]
        cols = st.columns(len(chunk))
        for col, it in zip(cols, chunk):
            col.markdown(kpi(*it), unsafe_allow_html=True)
        st.write("")


def note(text: str) -> None:
    st.markdown(f'<div class="rb-note">{html.escape(text)}</div>', unsafe_allow_html=True)


def badge(kind: str, text: str) -> str:
    cls = {"synthetic": "syn", "observed": "obs", "user": "usr", "model": "mdl"}.get(kind, "usr")
    return f'<span class="rb-badge {cls}">{html.escape(text)}</span>'


def outcome_banner(recommendation: str, score: float | None, sub: str = "") -> None:
    tone = {"Launch Recommended": "good", "Launch with Caution": "warn", "Not Recommended Under Current Assumptions": "bad"}.get(recommendation, "na")
    sc = f" &nbsp;·&nbsp; score {score:.0f}/100" if score is not None else ""
    st.markdown(f'<div class="rb-outcome {tone}">{html.escape(recommendation)}{sc}<small>{html.escape(sub)}</small></div>', unsafe_allow_html=True)


def synthetic_notice(ctx: Any) -> None:
    if ctx is not None and ctx.synthetic:
        st.markdown(badge("synthetic", "Synthetic demonstration data") + '<span style="font-size:.85rem;color:#5b6f8a">All sales, weather, supplier, competitor and customer data in this dataset were '
                    'generated artificially. Results demonstrate the method; they are not real-world findings.</span>', unsafe_allow_html=True)


# ------------------------------------------------------------------ context
@st.cache_resource(show_spinner="Loading RainBiz data and models...")
def _load_ctx(token: tuple):  # noqa: ARG001 - token only keys the cache
    from src.services import AppContext
    return AppContext.load(load_settings())


def get_ctx():
    """Cached :class:`AppContext`, or ``None`` when no dataset exists yet. Reloads automatically when data/models/settings change."""
    from src.pipeline import dataset_ready
    from src.services import data_token
    if not dataset_ready():
        return None
    return _load_ctx(data_token())


def reset_ctx() -> None:
    st.cache_resource.clear()


def require_ctx(need_models: bool = False):
    """Return the context or render a friendly empty state and stop the page."""
    ctx = get_ctx()
    if ctx is None:
        st.warning("No dataset found yet. Open **Dataset Studio** and press **Generate dataset** (about 1 minute), "
                   "or run `python scripts/build_all.py` in a terminal.")
        st.page_link("pages/dataset_studio.py", label="Go to Dataset Studio", icon=":material/database:")
        st.stop()
    if need_models and not ctx.engine.ready:
        st.warning("Forecasting models have not been trained yet. Open **Research & Model Evaluation** and press **Run experiments** "
                   "(about 1-2 minutes), or run `python scripts/run_experiments.py`.")
        st.page_link("pages/research_evaluation.py", label="Go to Research & Model Evaluation", icon=":material/science:")
        st.stop()
    return ctx


def sidebar_footer(ctx: Any) -> None:
    with st.sidebar:
        st.divider()
        if ctx is None:
            st.caption("No dataset loaded")
        else:
            st.caption(f"Dataset {ctx.repo.dataset_version()[:8]} · {'synthetic' if ctx.synthetic else 'user data'}\n\nData through {ctx.last_date.date()}")
        st.caption(f"{APP_NAME} v{APP_VERSION}")


def progress_runner(label: str, func: Callable[..., Any], **kwargs: Any) -> Any:
    """Run ``func(progress=cb, **kwargs)`` showing a Streamlit progress bar."""
    bar = st.progress(0.0, text=label)

    def cb(p: float, m: str = "") -> None:
        bar.progress(min(max(float(p), 0.0), 1.0), text=f"{label}: {m}" if m else label)

    try:
        return func(progress=cb, **kwargs)
    finally:
        bar.empty()


def show_df(df: pd.DataFrame, height: int | None = None, **kw: Any) -> None:
    st.dataframe(df, width="stretch", hide_index=True, height=height or "auto", **kw)


def download_df(df: pd.DataFrame, filename: str, label: str = "Download CSV", key: str | None = None) -> None:
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), file_name=filename, mime="text/csv", key=key or f"dl_{filename}")
