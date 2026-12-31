"""`ttr serve`: the game server and the web client (PLAN.md §14.2).

FastAPI and uvicorn are the `web` extra and are imported only when the command runs, so
`ttr --help` stays instant and the rest of the CLI works without them.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import subprocess
from pathlib import Path
from typing import Annotated

import typer

from ticket_to_ride.agents.registry import TIERS


def fingerprint(web: Path) -> str:
    """A hash of everything the page is built from: all of web/ but the installed packages."""
    seen = hashlib.blake2b(digest_size=16)
    for folder, folders, names in os.walk(web):
        folders[:] = sorted(set(folders) - {"node_modules"})
        for path in (Path(folder, name) for name in sorted(names)):
            seen.update(f"{path.relative_to(web)}\0".encode() + path.read_bytes())
    return seen.hexdigest()


def build_client(static: Path) -> None:
    """Build the page unless it was built from exactly what is in web/ now, so that no server
    starts with an old one. Contents decide, not dates: on macOS make's go by the second.

    An installed package has no web/ beside it, and serves the page it came with.
    """
    root = static.parents[3]
    if not (root / "web").is_dir():
        return
    built_from = static / ".built-from"  # Vite empties the folder, so it never outlasts a build
    with (root / "web" / "package.json").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # servers that start together build it once
        sources = fingerprint(root / "web")
        if built_from.exists() and built_from.read_text(encoding="utf-8") == sources:
            return
        if subprocess.run(["make", "web"], cwd=root, check=False).returncode:
            typer.echo("Not serving: the page is out of date, and building it failed (see above).")
            raise typer.Exit(1)
        built_from.write_text(sources, encoding="utf-8")


def serve_command(
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port")] = 8000,
    database: Annotated[str, typer.Option("--db", help="The play store.")] = "runs/play.db",
    results: Annotated[
        str, typer.Option("--results-db", help="Arena games, rated alongside human ones.")
    ] = "runs/results.db",
    agents: Annotated[
        str, typer.Option("--agents", help="Comma-separated specs the server will seat.")
    ] = ",".join(TIERS),
) -> None:
    """Serve the game: play the heuristics, watch them, review finished games.

    The API is under /api and /ws; the client, built first if it has changed, everywhere else.
    """
    try:
        import uvicorn  # noqa: PLC0415 -- the web extra, loaded only here

        from ticket_to_ride.ui.web.app import STATIC, create_app  # noqa: PLC0415
    except ModuleNotFoundError as e:
        typer.echo(f"`ttr serve` needs the web extra ({e.name} is missing): uv sync --extra web")
        raise typer.Exit(1) from e

    build_client(STATIC)
    opponents = [text.strip() for text in agents.split(",") if text.strip()]
    app = create_app(db=Path(database), results=Path(results), opponents=opponents)
    typer.echo(f"serving on http://{host}:{port}  (play store: {database})")
    uvicorn.run(app, host=host, port=port, log_level="info")
