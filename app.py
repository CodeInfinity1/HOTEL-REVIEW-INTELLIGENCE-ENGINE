"""PRISM UI entry point. Redirects to the Home page."""
from __future__ import annotations

import streamlit as st

from components.theme import configure_page

configure_page("Home")
st.switch_page("pages/01_Home.py")
