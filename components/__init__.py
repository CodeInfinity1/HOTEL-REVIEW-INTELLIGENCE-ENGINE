"""Streamlit presentation-layer helpers for PRISM's Phase P8 UI.

Every module here is render/formatting code only. `components.data` is the
sole module permitted to read files (parquet/json/backend `load_*`); every
other module is a pure function of already-loaded data.
"""
