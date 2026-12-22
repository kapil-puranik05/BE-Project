"""The Streamlit prototype loads, and describes the data rather than fixed values."""

import pathlib
import shutil

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = pathlib.Path(__file__).resolve().parent.parent


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A copy of the demo data, so tests can change it."""
    shutil.copytree(ROOT / "data", tmp_path / "data", ignore=shutil.ignore_patterns("straggler_*"))
    monkeypatch.chdir(tmp_path)
    st.cache_data.clear()
    yield tmp_path
    st.cache_data.clear()


def open_app():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    return app


def text(app):
    return " ".join(m.value for m in app.markdown)


def set_straggler(project, client_id, round_num):
    path = project / "data" / "clients.csv"
    clients = pd.read_csv(path)
    clients["status"] = "healthy"
    if client_id:
        match = (clients["client_id"] == client_id) & (clients["round"] == round_num)
        clients.loc[match, "status"] = "straggler"
    clients.to_csv(path, index=False)


def test_every_page_and_round_loads(project):
    app = open_app()
    for page in app.radio[0].options:
        app.radio[0].set_value(page).run()
        assert not app.exception, page
        if app.select_slider:
            for round_num in range(1, 11):
                app.select_slider[0].set_value(round_num).run()
                assert not app.exception, (page, round_num)


def test_overview_follows_the_data(project):
    set_straggler(project, "C5", 3)
    overview = text(open_app())
    assert "<strong>C5</strong>" in overview and "<strong>Round 3</strong>" in overview
    assert "<strong>C3</strong>" not in overview


def test_pages_load_without_a_straggler(project):
    set_straggler(project, None, None)
    app = open_app()
    assert "No client is marked as a straggler" in text(app)
    for page in app.radio[0].options:
        app.radio[0].set_value(page).run()
        assert not app.exception, page
