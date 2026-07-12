"""PRISM Phase P8 UI entry point.

Streamlit auto-discovers `pages/` next to this file for navigation (native
multipage support -- no custom router). This script only exists so
`streamlit run app.py` has an entry that lands the user on Home.
"""
from __future__ import annotations

import streamlit as st

from components.theme import configure_page

configure_page("Home")
st.switch_page("pages/01_Home.py")
