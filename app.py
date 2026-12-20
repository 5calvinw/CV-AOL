"""Streamlit entry point for Fabrica."""

from base64 import b64encode
from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).parent / "fabrica" / "assets"


def render_intro(page: str):
    photo = b64encode((ASSETS / "weave.jpg").read_bytes()).decode("ascii")

    st.html(ASSETS / "home.css")
    if page == "inspection.html":
        st.html(ASSETS / "inspection.css")
    markup = (ASSETS / page).read_text(encoding="utf-8")
    st.html(markup.replace("{{photo}}", photo))


def home():
    render_intro("home.html")


st.set_page_config(page_title="Fabrica", page_icon="🧵", layout="wide")
landing = st.Page(home, title="Fabrica", default=True)
inspect = st.Page("inspection.py", title="Inspect fabric", url_path="inspect")
page = st.navigation([landing, inspect], position="hidden")
if page.url_path == "inspect":
    render_intro("inspection.html")
page.run()
