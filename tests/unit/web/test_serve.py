"""`ttr serve`: the API always, the built client when there is one, a placeholder before."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner
from web_rig import make_app

from ticket_to_ride.cli.app import app as cli
from ticket_to_ride.cli.cmd_serve import build_client


def test_without_a_build_every_page_is_the_placeholder(client: TestClient) -> None:
    for path in ("/", "/lobby", "/games/abc"):
        response = client.get(path)
        assert response.status_code == 200
        assert "has not been built yet" in response.text
    assert client.get("/api/meta").json()["client_build"] is None


def test_a_build_is_served_with_the_app_taking_its_own_routes(tmp_path: Path) -> None:
    static = tmp_path / "static"
    (static / "assets").mkdir(parents=True)
    (static / "index.html").write_text("<!doctype html><div id=app></div>", encoding="utf-8")
    (static / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("not for the web", encoding="utf-8")
    with TestClient(make_app(tmp_path, static=static)) as client:
        assert client.get("/").text.startswith("<!doctype html>")
        assert client.get("/assets/app.js").text == "console.log(1)"
        # A client-side route falls through to the app.
        assert client.get("/review/abc").text.startswith("<!doctype html>")
        # A browser must not go on showing a page it kept from an older build.
        for path in ("/", "/review/abc"):
            assert client.get(path).headers["cache-control"] == "no-cache"
        # Nothing outside the build directory.
        assert "not for the web" not in client.get("/../secret.txt").text
        assert "not for the web" not in client.get("/%2e%2e/secret.txt").text
        # An unknown API path is a JSON 404, not the app.
        missing = client.get("/api/nope")
        assert missing.status_code == 404 and missing.json()["detail"]["code"] == "not_found"
        build = client.get("/api/meta").json()["client_build"]
        assert build is not None and len(build) == 12


def test_the_board_is_the_engines_and_carries_the_layout_when_built(client: TestClient) -> None:
    board = client.get("/api/boards/mini").json()
    assert len(board["segments"]) == 30 and board["locomotive"] == len(board["colors"])
    assert client.get("/api/boards/europe").status_code == 422
    glossary = client.get("/api/glossary").json()
    assert "route_points" in glossary["terms"]


def test_serve_is_a_command_and_the_cli_does_not_load_the_web_stack() -> None:
    result = CliRunner().invoke(cli, ["serve", "--help"])
    assert result.exit_code == 0 and "--results-db" in result.output
    code = "import sys, ticket_to_ride.cli.app; sys.exit('fastapi' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


class Checkout:
    """A checkout with a page to build, and a stand-in for `make web` that counts its builds."""

    def __init__(self, root: Path) -> None:
        self.web, self.static = root / "web", root / "ticket_to_ride/ui/web/static"
        self.steps: list[str] = []
        self.returncode = 0
        for name in ("package.json", "src/App.svelte", "src/old.ts", "node_modules/a.js"):
            (self.web / name).parent.mkdir(parents=True, exist_ok=True)
            (self.web / name).write_text(name, encoding="utf-8")

    def run(self, command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        self.steps.append(" ".join(command))
        if not self.returncode:
            shutil.rmtree(self.static, ignore_errors=True)
            self.static.mkdir(parents=True)
        return subprocess.CompletedProcess(command, self.returncode)


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Checkout:
    made = Checkout(tmp_path)
    monkeypatch.setattr("ticket_to_ride.cli.cmd_serve.subprocess.run", made.run)
    monkeypatch.setattr("ticket_to_ride.ui.web.app.STATIC", made.static)
    monkeypatch.setattr("uvicorn.run", lambda *_, **__: made.steps.append("serve"))
    return made


def test_the_page_is_rebuilt_whenever_web_is_not_what_it_was_built_from(checkout: Checkout) -> None:
    def rebuilt() -> bool:
        checkout.steps.clear()
        build_client(checkout.static)
        return checkout.steps == ["make web"]

    assert rebuilt() and not rebuilt()
    (checkout.web / "src/App.svelte").write_text("changed", encoding="utf-8")
    assert rebuilt() and not rebuilt()
    (checkout.web / "src/old.ts").rename(checkout.web / "src/new.ts")
    assert rebuilt() and not rebuilt()
    (checkout.web / "src/new.ts").unlink()
    assert rebuilt() and not rebuilt()
    (checkout.web / "node_modules/b.js").touch()
    assert not rebuilt()
    # Built by hand since, from who knows what.
    checkout.run(["npm run build"])
    assert rebuilt() and not rebuilt()
    # An installed package: no web/ to build from.
    shutil.rmtree(checkout.web)
    assert not rebuilt()


def test_serve_builds_the_page_first_and_stops_if_it_cannot(
    checkout: Checkout, tmp_path: Path
) -> None:
    command = ["serve", "--db", str(tmp_path / "play.db")]
    checkout.returncode = 2
    result = CliRunner().invoke(cli, command)
    assert result.exit_code == 1 and "Not serving" in result.output
    assert checkout.steps == ["make web"]
    checkout.returncode = 0
    checkout.steps.clear()
    assert CliRunner().invoke(cli, command).exit_code == 0
    assert checkout.steps == ["make web", "serve"]
