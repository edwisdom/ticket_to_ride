"""Run directories and the metrics record (PLAN.md §10, §11 "Tracking").

One directory per run, `runs/{timestamp}-{name}-{sha}[-dirty]/`:

    manifest.json     git sha and dirty flag, the diff's hash, uv.lock's hash, python and
                      torch versions, device, argv, OBS_VERSION, the encoder contract
    config.json       the resolved config
    workdir.patch     the uncommitted diff, when the tree was dirty
    metrics.jsonl     the record: one JSON object per line
    tb/               TensorBoard's rendering of the same numbers (`make tb`)
    checkpoints/      self-describing checkpoints

**`metrics.jsonl` is the record; TensorBoard is a view of it.** JSONL is greppable,
polars-readable, diffable and survives a crashed run; an event file is none of those. Every
number is written to both, from the same dict, so they cannot disagree.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

RUNS = Path("runs")


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, check=True, timeout=10)
    except OSError, subprocess.SubprocessError:
        return None
    return out.stdout


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def provenance() -> dict[str, Any]:
    """Where the code came from: sha, dirty flag, the diff and its hash."""
    sha = (_git("rev-parse", "--short=10", "HEAD") or "").strip() or None
    diff = _git("diff", "HEAD") or ""
    return {
        "git_sha": sha,
        "dirty": bool(diff.strip()),
        "diff_sha256": hashlib.sha256(diff.encode()).hexdigest() if diff.strip() else None,
        "diff": diff,
    }


class Run:
    """A run directory and its metrics writers."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.checkpoints = path / "checkpoints"
        # Opened on the first record, so reading a run's config holds no file open.
        self._metrics: Any = None
        self._tb: Any = None

    @classmethod
    def create(
        cls,
        name: str,
        config: dict[str, Any],
        manifest: dict[str, Any],
        root: Path = RUNS,
    ) -> Run:
        """A new run directory, with its manifest, config and (if dirty) the patch."""
        source = provenance()
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        sha = source["git_sha"] or "nogit"
        base = f"{stamp}-{name}-{sha}{'-dirty' if source['dirty'] else ''}"
        path = root / base
        # Two runs started in the same second (a league loop, a test) get distinct names.
        suffix = 1
        while path.exists():
            suffix += 1
            path = root / f"{base}-{suffix}"
        path.mkdir(parents=True)
        (path / "checkpoints").mkdir()
        if source["dirty"]:
            (path / "workdir.patch").write_text(source["diff"], encoding="utf-8")
        config_text = json.dumps(config, indent=2, sort_keys=True)
        (path / "config.json").write_text(config_text + "\n", encoding="utf-8")
        record = {
            "created_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "argv": sys.argv,
            "git_sha": source["git_sha"],
            "dirty": source["dirty"],
            "diff_sha256": source["diff_sha256"],
            "uv_lock_sha256": _sha256(Path("uv.lock")),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "config_sha256": hashlib.sha256(config_text.encode()).hexdigest(),
            **manifest,
        }
        (path / "manifest.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return cls(path)

    @classmethod
    def open(cls, path: str | Path) -> Run:
        """An existing run directory, for `--resume`. Metrics append."""
        path = Path(path)
        if not (path / "manifest.json").exists():
            raise FileNotFoundError(f"{path} is not a run directory (no manifest.json)")
        return cls(path)

    def config(self) -> dict[str, Any]:
        return json.loads((self.path / "config.json").read_text(encoding="utf-8"))

    def note_resume(self, info: dict[str, Any]) -> None:
        """Resumes are recorded in the manifest, so a curve's seams are explained."""
        manifest_path = self.path / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.setdefault("resumes", []).append(
            {"utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "argv": sys.argv, **info}
        )
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    def log(self, kind: str, step: int, metrics: dict[str, Any]) -> None:
        """One record: a JSONL line, and every finite number to TensorBoard under `step`."""
        line = {"kind": kind, "step": step, "utc": round(time.time(), 3), **metrics}
        if self._metrics is None:
            self._metrics = (self.path / "metrics.jsonl").open("a", encoding="utf-8")
        self._metrics.write(json.dumps(line, default=_plain) + "\n")
        self._metrics.flush()
        writer = self._writer()
        if writer is None:
            return
        for key, value in metrics.items():
            if isinstance(value, bool) or not isinstance(value, int | float):
                continue
            if math.isfinite(value):
                writer.add_scalar(key, value, step)

    def _writer(self) -> Any:
        if self._tb is None:
            try:
                # The rl extra; nothing else in tracking needs torch.
                from torch.utils.tensorboard import SummaryWriter
            except ImportError:
                self._tb = False
            else:
                self._tb = SummaryWriter(str(self.path / "tb"))
        return self._tb or None

    def close(self) -> None:
        if self._metrics is not None:
            self._metrics.close()
            self._metrics = None
        if self._tb:
            self._tb.close()


def _plain(value: object) -> object:
    """JSON for numpy scalars and arrays; anything else as its string."""
    tolist = getattr(value, "tolist", None)
    return tolist() if callable(tolist) else str(value)


def read_metrics(path: str | Path, kind: str | None = None) -> list[dict[str, Any]]:
    """Every record in a run's `metrics.jsonl`, optionally of one kind."""
    rows = []
    with (Path(path) / "metrics.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if kind is None or row.get("kind") == kind:
                rows.append(row)
    return rows
