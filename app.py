"""RainBiz - weather-aware umbrella business intelligence. Run with:  streamlit run app.py"""
from __future__ import annotations

from pathlib import Path

import streamlit as st

st.set_page_config(page_title="RainBiz", page_icon=":material/umbrella:", layout="wide", initial_sidebar_state="expanded")

from src.utils import ui  # noqa: E402  (after set_page_config)

st.session_state["_rb_app_started"] = True
ui.inject_css()

PAGES = {
    "Overview": [
        st.Page("pages/dashboard.py", title="Home Dashboard", icon=":material/dashboard:", default=True),
        st.Page("pages/dataset_studio.py", title="Dataset Studio", icon=":material/database:"),
    ],
    "Operation 1 - Existing shop": [
        st.Page("pages/existing_business.py", title="Existing Business", icon=":material/storefront:"),
        st.Page("pages/demand_forecasting.py", title="Demand Forecasting", icon=":material/query_stats:"),
        st.Page("pages/inventory.py", title="Inventory & Purchasing", icon=":material/inventory_2:"),
        st.Page("pages/supplier_analysis.py", title="Supplier Price Analysis", icon=":material/local_shipping:"),
    ],
    "Operation 2 - New brand": [
        st.Page("pages/competitor_analysis.py", title="Competitor & Market Analysis", icon=":material/groups:"),
        st.Page("pages/brand_launch.py", title="New Brand Launch", icon=":material/rocket_launch:"),
        st.Page("pages/multimodal_lab.py", title="Multimodal Analysis Lab", icon=":material/image_search:"),
    ],
    "Intelligence & research": [
        st.Page("pages/ai_assistant.py", title="AI Business Assistant", icon=":material/smart_toy:"),
        st.Page("pages/research_evaluation.py", title="Research & Model Evaluation", icon=":material/science:"),
        st.Page("pages/settings.py", title="Settings & Data Management", icon=":material/settings:"),
    ],
}

with st.sidebar:
    st.markdown("## ☂ RainBiz")
    st.caption("Weather-aware umbrella business intelligence")

_by_file = {Path(pg._page).name: pg for group in PAGES.values() for pg in group}  # noqa: SLF001 - map page file -> Page
nav = st.navigation(PAGES)
_target = st.session_state.pop("_rb_target", None)
if _target in _by_file and _by_file[_target] is not nav:
    st.switch_page(_by_file[_target])
ui.sidebar_footer(ui.get_ctx())
nav.run()
