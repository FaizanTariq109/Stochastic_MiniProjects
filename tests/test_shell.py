"""Real page execution, navigation and offline startup."""

import json
import socket

import pytest
from streamlit.testing.v1 import AppTest

from src.config import PROJECT_TITLE, MODULES, ROOT


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("Pages must run without outbound network access")
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)


def test_home_and_all_navigation_targets():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
    assert not app.exception
    assert app.title[0].value == PROJECT_TITLE
    assert not app.text
    assert len(app.get("page_link")) == 5
    for page in [item.page for item in MODULES] + ["pages/05_Data_and_Methodology.py"]:
        app.switch_page(page).run()
        assert not app.exception, page
        assert app.info, page
        app.switch_page("app.py").run()
        assert not app.exception


@pytest.mark.parametrize("page", [item.page for item in MODULES] + ["pages/05_Data_and_Methodology.py"])
def test_page_routes_run_with_no_data(page):
    # Multipage links are resolved relative to app.py, the supported entrypoint.
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
    app.switch_page(page).run()
    assert not app.exception
    assert app.title
    assert app.info


def test_readme_matches_public_brand():
    assert PROJECT_TITLE in (ROOT / "README.md").read_text(encoding="utf-8")


def test_registry_tracks_genuine_sources():
    registry = json.loads((ROOT / "configs/datasets.json").read_text(encoding="utf-8"))
    assert {e["module"] for e in registry["datasets"]} == {"f1", "airport", "smog", "kepler"}
    assert all(e["url"].startswith("https://") and e["sha256"] for e in registry["datasets"])


def test_paths_are_independent_of_working_directory(tmp_path, monkeypatch):
    # tmp_path is configured inside .local by the recorded test command.
    monkeypatch.chdir(tmp_path)
    assert ROOT.is_absolute()
    assert (ROOT / "app.py").is_file()
    assert (ROOT / "configs/datasets.json").is_file()


pytestmark = pytest.mark.data
