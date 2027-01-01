"""`ttr train`, `ttr rate` and `ttr panel`: PPO training (Phase 6) and an agent's rating.

torch is imported inside the commands, never at module level, so `ttr --help` stays instant
and everything else works without the `rl` extra.

    ttr train --name scripted --opponents scripted
    ttr train --name league --opponents league --init runs/<run>/checkpoints/best.pt
    ttr train --name probe --opponents frozen:runs/<run>/checkpoints/best.pt --steps 30000000
    ttr train --resume runs/<run>
    ttr rate ppo:runs/<run>/checkpoints/best.pt
    ttr panel runs/<run>/checkpoints/best.pt --blocks 1000
    ttr panel look:runs/<run>/checkpoints/best.pt --blocks 100
    ttr league --dir runs/league1 --init <checkpoint> --population <a>,<b> --holdout <c>
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from ticket_to_ride.agents.registry import LEARNED, LEARNED_FAMILIES, parse_spec


def train_command(
    name: Annotated[str | None, typer.Option("--name", help="Names the run directory.")] = None,
    opponents: Annotated[
        str | None,
        typer.Option("--opponents", help="scripted, league, or frozen:<checkpoint>."),
    ] = None,
    init: Annotated[
        str | None, typer.Option("--init", help="Start from a checkpoint's weights.")
    ] = None,
    steps: Annotated[
        int | None, typer.Option("--steps", help="Learner steps; 0 = no limit.")
    ] = None,
    minutes: Annotated[float | None, typer.Option("--minutes", help="0 = no limit.")] = None,
    device: Annotated[str | None, typer.Option("--device", help="auto, cuda, mps or cpu.")] = None,
    config: Annotated[
        str | None, typer.Option("--config", help="A JSON file of config keys.")
    ] = None,
    overrides: Annotated[
        list[str] | None, typer.Option("--set", help="key=value for any config key; repeatable.")
    ] = None,
    resume: Annotated[
        str | None, typer.Option("--resume", help="A run directory to continue.")
    ] = None,
) -> None:
    """Train a PPO agent; every number goes to the run directory's metrics.jsonl.

    `touch <run>/STOP` ends a run cleanly, with a last evaluation and checkpoint.
    """
    from ticket_to_ride.rl.ppo import TrainConfig, train  # noqa: PLC0415 -- torch, lazily
    from ticket_to_ride.tracking import Run  # noqa: PLC0415

    if resume:
        cfg = TrainConfig.from_dict(Run.open(resume).config())
    elif config:
        cfg = TrainConfig.from_dict(json.loads(Path(config).read_text(encoding="utf-8")))
    else:
        cfg = TrainConfig()
    flags = {
        "name": name,
        "opponents": opponents,
        "init": init,
        "steps": steps,
        "minutes": minutes,
        "device": device,
    }
    pairs = [f"{k}={v}" for k, v in flags.items() if v is not None] + list(overrides or [])
    train(cfg.with_overrides(pairs), resume=resume)


def rate_command(
    agent: Annotated[
        str, typer.Argument(help="ppo:<checkpoint>, look:<checkpoint>, or a scripted bot.")
    ],
    blocks: Annotated[int, typer.Option("--blocks", help="Decks per opponent.")] = 1000,
    seed_root: Annotated[
        int, typer.Option("--seed-root", help="Block seeds are seed-root + i.")
    ] = 2_000_000_000,
) -> None:
    """Rate an agent on the main scale: two players, USA, against a fixed ladder of networks.

    Meant for networks playing alone. look:<checkpoint> comes out too high: its guess at the
    tickets reads our own networks best.
    """
    from ticket_to_ride.eval import ladder  # noqa: PLC0415

    networks = ladder.load(ladder.folder())
    result = ladder.rate(parse_spec(agent).player(), networks, seed_root=seed_root, blocks=blocks)
    console = Console()
    table = Table(title=f"{agent}: {result.rating:.0f} [{result.lo:.0f}, {result.hi:.0f}]")
    for column in ("opponent", "its rating", "score", "95% CI", "margin", "games"):
        table.add_column(column, justify="right")
    for rung, v in zip(ladder.LADDER, result.versus, strict=True):
        table.add_row(
            v.opponent,
            f"{rung.rating:.0f}",
            f"{v.score:.3f}",
            f"[{v.lo:.3f}, {v.hi:.3f}]",
            f"{v.margin:+.1f}",
            str(v.games),
        )
    console.print(table)


def panel_command(
    agent: Annotated[
        str, typer.Argument(help="A checkpoint written by `ttr train`, or look:<checkpoint>.")
    ],
    blocks: Annotated[int, typer.Option("--blocks", help="Seed blocks per opponent.")] = 1000,
    seed_root: Annotated[
        int, typer.Option("--seed-root", help="Block seeds are seed-root + i.")
    ] = 2_000_000_000,
    panel_blocks: Annotated[
        int, typer.Option("--panel-blocks", help="Blocks of the panel's own round robin.")
    ] = 5000,
    against: Annotated[
        str, typer.Option("--panel", help="Comma-separated tiers; must include h3.")
    ] = "h3,h5,h6",
) -> None:
    """Check a learned agent against a panel of heuristics, both seatings of every block.

    For the main rating use `ttr rate`: this one no longer tells strong networks apart.

    Nothing is recorded: `ttr arena --agents h3,...,ppo:<checkpoint>` puts a learned agent
    on the leaderboard.
    """
    from ticket_to_ride.eval.panel import evaluate  # noqa: PLC0415

    named = agent.partition(":")[0] in LEARNED_FAMILIES
    spec = parse_spec(agent if named else f"{LEARNED}:{agent}")
    policy = spec.player()
    assert spec.maps is not None and not isinstance(policy, str)
    result = evaluate(
        policy,
        spec.maps[0],
        panel=[t.strip() for t in against.split(",") if t.strip()],
        seed_root=seed_root,
        blocks=blocks,
        panel_blocks=panel_blocks,
    )
    console = Console()
    table = Table(title=f"{agent}: {result.elo:.0f} [{result.lo:.0f}, {result.hi:.0f}]")
    for column in ("opponent", "score", "95% CI", "win rate", "margin", "games"):
        table.add_column(column, justify="right")
    for v in result.versus:
        table.add_row(
            v.opponent,
            f"{v.score:.3f}",
            f"[{v.lo:.3f}, {v.hi:.3f}]",
            f"{v.win_rate:.3f}",
            f"{v.margin:+.1f}",
            str(v.games),
        )
    console.print(table)
    panel = ", ".join(f"{k} {v:.0f}" for k, v in result.panel_elo.items())
    console.print(f"panel ratings in the same fit: {panel}; {result.seconds:.1f} s of play")


def league_command(
    directory: Annotated[str, typer.Option("--dir", help="The loop's directory.")],
    init: Annotated[
        str | None, typer.Option("--init", help="The main agent's starting weights.")
    ] = None,
    population: Annotated[
        str, typer.Option("--population", help="Comma-separated permanent members.")
    ] = "",
    holdout: Annotated[
        str, typer.Option("--holdout", help="Comma-separated agents to evaluate against.")
    ] = "",
    iterations: Annotated[int, typer.Option("--iterations")] = 4,
    main_steps: Annotated[int, typer.Option("--main-steps")] = 40_000_000,
    exploiter_steps: Annotated[int, typer.Option("--exploiter-steps")] = 30_000_000,
    main: Annotated[
        list[str] | None, typer.Option("--main", help="key=value for the main agent.")
    ] = None,
    exploiter: Annotated[
        list[str] | None, typer.Option("--exploiter", help="key=value for each exploiter.")
    ] = None,
) -> None:
    """An exploiter league: the main agent trains against a growing population, and after
    each iteration an exploiter trained only against it joins (rl/exploiters.py).

    Rerun with the same `--dir` to continue; `--iterations` may be raised.
    """
    from ticket_to_ride.rl.exploiters import LoopConfig, load, run_loop  # noqa: PLC0415

    state_file = Path(directory) / "league.json"
    if state_file.exists():
        cfg = replace(LoopConfig.from_dict(load(state_file).config), iterations=iterations)
    else:
        if init is None:
            raise typer.BadParameter("a new league needs --init")
        cfg = LoopConfig(
            dir=directory,
            init=init,
            population=tuple(p for p in population.split(",") if p),
            holdout=tuple(h for h in holdout.split(",") if h),
            iterations=iterations,
            main_steps=main_steps,
            exploiter_steps=exploiter_steps,
            main=tuple(main or ()),
            exploiter=tuple(exploiter or ()),
        )
    run_loop(cfg)
