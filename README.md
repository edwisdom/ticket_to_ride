# Ticket to Ride — engine + self-play RL

A fast, exactly-correct Ticket to Ride (base USA map) game engine, and a platform for
training reinforcement learning agents against it via self-play.

**Goal:** iterate on algorithms until agents beat strong heuristic opponents, then humans.

## Status

| Phase | | |
| --- | --- | --- |
| 0 | Project scaffolding | done |
| 1 | Python reference engine | done |
| 2 | Rust core + differential harness | done |
| 3 | Heuristic agents + arena + Elo | done |
| 3.1 | Retire the Python engine; Rust becomes its own oracle | done |
| 3.2 | Rust performance (observation encoder) | done |
| 3.3 | Modal cloud runs | done |
| 3.4 | PPO spike on TTR-mini (tentative) | done |
| 4 | Web client: play the heuristics in a browser | built (4.1-4.3); your games against H3-H6 next |
| 5 | Determinization + ISMCTS | |
| 6 | PPO self-play + league | 6.0 done: past H6 (2025) by rushing; trainer, panel, exploiter league built. 6.1 next (PLAN §14.3) |
| 7 | ISMCTS + learned priors | |
| 8 | Scaling, public deployment, human gauntlet | |

The engine plays 2–5 players on the USA map and 2–4 on TTR-mini, and it is Rust
(`crates/ttr-core`). A Python reference engine came first and the two were byte-identical
over 700,000 games compared at every step; the Python engine is retired, and the Rust
engine is checked against:

- **a golden corpus** -- 71,400 games, hash-chained at every position, with observation
  digests -- first recorded and checked by the Python engine;
- **naive in-crate references** -- brute-force Steiner, exhaustive longest trail, a
  6300-way legality scan, a one-line-per-feature observation encoder;
- **mutation testing** over the rules, scoring, graph and observation code.

| | µs/step | full USA 2P games/s |
| --- | --- | --- |
| Rust, one thread | 0.14 | ~45,000 |
| Rust, 8 performance cores | 0.021 | ~303,000 |
| *(the retired Python engine)* | *6.6* | *~980* |

A training step also needs an observation (5,111 floats on USA) and a legal-action mask.
The encoder costs 12.0 µs per observation from scratch and 7.1 µs with its per-seat cache,
on one thread (126.9 before Phase 3.2). `VecEnv` -- one call per batch, buffers written in
place -- ran observe + mask + step at **~980,000 env-steps/s** over 1024 USA 2P games when
Phase 3.2 ended (`ttr bench --suite vecenv`). The observation has grown since: side by side,
version 3 runs about a sixth slower than version 2. Version 4 adds what every claim would change,
which takes twice as long as all the rest. A network that does not read it trains and looks ahead
without.

On an M2 Max. 407 Rust tests (and 8 `#[ignore]`d sweeps) and 328 Python tests; ttr-core line
coverage 96%.

Seven scripted agents, H0–H6, rated over 21,000 paired games in a few seconds. **H3 is the
Elo anchor, fixed at 1500**, which puts random play near the bottom of a chess-like scale.
Its identity is a hash of what it *plays* over a frozen probe set rather than of its
constants — a params hash would leave a reordered tiebreak or a fixed bug free to move
the anchor and silently re-base every rating ever recorded. The anchor moves only on
purpose: it did once, when H3 learned to plan the network its cards can pay for and to
spend its last turn on points (+36 Elo over its predecessor at USA 2P; docs/WORKLOG.md).
Above it, each tier adds what stepping through the losses of the tier below turned up:
H4's off-plan claims pay for the trains and cards they take from its plan. H5 prices a
ticket draw against its own network, so it draws tickets late, when they are cheap; it also
races for the longest route against the longest trail on the board, spends its trains on
points once its tickets are done, and late in the game plans the network its hand can pay
for. H6 chooses its network by the points its routes score, not by its cars alone.

| agent | usa 2P | mini 2P | usa 4P | µs/decision (usa 2P) |
| --- | --- | --- | --- | --- |
| h6 | 1876 [1854, 1897] | 1613 [1594, 1634] | 1794 [1787, 1801] | 25.2 |
| h5 | 1686 [1672, 1703] | 1552 [1536, 1568] | 1610 [1606, 1616] | 26.7 |
| h4 | 1596 [1582, 1611] | 1537 [1523, 1552] | 1559 [1556, 1563] | 25.7 |
| **h3** | **1500** (anchor) | **1500** | **1500** | 18.2 |
| h2 | 1327 [1310, 1343] | 1361 [1342, 1378] | 1346 [1340, 1351] | 11.4 |
| h1 | 686 [627, 738] | 929 [892, 959] | 781 [768, 794] | 0.2 |
| h0 | 136 [60, 205] | 658 [612, 701] | 310 [289, 329] | 0.3 |

Bradley–Terry MLE, 95% intervals from a bootstrap that resamples **seed blocks** rather than
games — games inside a block share a deck, and treating them as independent inflates
significance by about √P. Both seatings of every block are played, never one mirrored.
The cost column is `ttr bench --suite agents`: one thread, self-play, on an M2 Max.

## Quickstart

```bash
make setup             # uv sync --all-extras --dev (builds the Rust core), pre-commit hooks
make rust-test         # every Rust test's fast tier, a golden-corpus prefix included (~20 s)
make test              # the Python suite (CLI, eval, bindings), no torch
make lint type         # ruff + ty
make rust-sweep        # the #[ignore]d sweeps: the whole corpus, the naive references at width
make corpus            # every golden-corpus game still reproduces
uv run ttr map         # board data and the invariants it satisfies
uv run ttr bench       # engine throughput, one thread and all performance cores
uv run ttr bench --suite agents   # microseconds per decision, per heuristic
uv run ttr arena       # round robin over every tier, recorded to runs/results.db
uv run ttr leaderboard # refit ratings over everything recorded
uv run ttr serve       # play and watch the heuristics at http://127.0.0.1:8000 (Node >= 22.12)
```

A Rust toolchain is required: `uv sync` builds the engine's extension, `ttr_rust`, as a
workspace member, and rebuilds it whenever a Rust source changes.

`ttr arena --sprt h4,h3` stops as soon as a sequential test decides, on block boundaries
only — half a block is one seating.

### Playing the heuristics

`ttr serve` is the game server ([docs/WEB_PROTOCOL.md](docs/WEB_PROTOCOL.md)): play any of
H0-H6 on either map, watch two of them play with every hand and each decision's reasoning on
screen, and review a finished game move by move with each bot decision's candidates broken
down by term. The browser never holds hidden information -- no seed, no deck, nothing of an
opponent's hand beyond what is public -- and every game is recorded in `runs/play.db`, from
which it can be rebuilt and replayed. Rated games put you on the same leaderboard as the
bots, on the same H3-anchored scale: play H3, or run `ttr arena` first so the other bots are anchored
to it.

### The web client

`web/` is the browser client: Svelte and TypeScript, built by Vite into
`ticket_to_ride/ui/web/static/` (gitignored), which `ttr serve` serves. `ttr serve` builds it
first whenever `web/` is not what it was last built from, so a server never starts with an old
page. Node is needed only for that -- 22.12 or later; `web/.nvmrc` names 24 (`nvm install 24`).

```bash
uv run ttr serve       # then open http://127.0.0.1:8000
make web               # npm ci (when the lockfile changed) + the production build, by itself: a
                       # server already running picks it up on reload
make web-dev           # or: the dev server on :5173, hot reload, proxying /api and /ws to ttr serve
cd web && npm run check && npm test   # svelte-check and vitest
```

The board is drawn in the physical game's style with original art: Natural Earth geography,
cities at their real latitude and longitude, routes as chains of car spaces in the card
colours with a symbol on each for colour-blind players, claimed routes as raised trains in
the owner's colour, and the score track around the frame. Its geometry --
every car space of every track -- comes from `tools/gen_layout.py`, so the client only draws.
The lobby starts games against any bot or between two; the game screen shows what the bots'
observation holds (the opponent's known cards, the discards, what you cannot account for,
your tickets' remaining cost); spectating adds each decision's reasoning; and the review
scrubs a finished game with everything revealed, every bot decision broken down by term, and
what a bot that looks ahead took the other side's tickets to be (`#/review/{id}?at=N` links a
move). Development builds also serve a board gallery at `#/dev`.

`ticket_to_ride.engine` re-exports the extension, so Python code never names it:

```python
from ticket_to_ride.engine import Game, Rng

game = Game("usa", 2)
state = game.new_initial_state(42)
rng = Rng.stream(42, "policy")
while not state.is_terminal():
    legal = state.legal_actions()
    state.step(legal[rng.below(len(legal))])
print(state.final_scores())
```

Batched play for training is `VecEnv`, which writes observations and masks for every
environment into caller-owned buffers in one call.

### Training a learned agent

```bash
uv run ttr train --name scripted --opponents scripted      # PPO against H1-H6, from scratch
uv run ttr train --name league --opponents league --init runs/<run>/checkpoints/best.pt
uv run ttr train --opponents frozen:<checkpoint> --steps 30000000   # the exploitability probe
uv run ttr train --resume runs/<run>                       # `touch runs/<run>/STOP` ends a run
uv run ttr league --dir runs/league1 --init <checkpoint> --population <a>,<b> --holdout <c>
make tb                                                    # TensorBoard over runs/
uv run ttr rate ppo:runs/<run>/checkpoints/best.pt         # the main rating, USA 2P: a fixed ladder of networks
uv run ttr panel runs/<run>/checkpoints/best.pt            # a check against H3, H5 and H6, on the older scale
uv run ttr arena --agents h3,h5,h6,ppo:runs/<run>/checkpoints/best.pt --blocks 500
uv run ttr serve --agents h1,h2,h3,h4,h5,h6,ppo:runs/<run>/checkpoints/best.pt
uv run ttr serve --agents h6,look:runs/<run>/checkpoints/best.pt    # looking ahead: stronger
```

Each run gets its own directory under `runs/`: the manifest (git sha and dirty flag,
encoder contract, device), the config, `metrics.jsonl` -- the record; TensorBoard renders
it -- and self-describing checkpoints that refuse to load under a different encoder
contract. One exception: when the observation has only gained features at its end, an older
checkpoint still plays and can be trained further, on the features it started with.
Opponents are scripted tiers chosen where the learner scores about half, a league of its own
past checkpoints with the tiers kept as anchors, or one frozen checkpoint.
`ttr league` alternates: the main agent trains against a growing population, then an exploiter
trained only against it joins -- its score is the agent's approximate exploitability. Every
few million steps the agent plays H3, H5 and H6 on fixed seed blocks, both seatings, and
reads a rating on the scale above. `ppo:<checkpoint>` plays greedily on the CPU anywhere a
heuristic does: in the arena, on the leaderboard, and across the table in `ttr serve`.
`look:<checkpoint>` is the same network looking ahead (`rl/lookahead.py`, two players only):
once either side has 30 trains or fewer it guesses the other side's tickets from how it has
played (`rl/guess.py`), and plays its own moves out to the end of the game before it picks one.
That takes it 0.2 s as a rule and up to 0.7 s.

### On Modal

```bash
uv sync --group cloud                       # the Modal client; `modal token new` once
uv run ttr cloud bench --suite engine       # any ttr command, in a container, results pulled
uv run ttr cloud arena --agents h1,h2,h3 --blocks 100 --check-local
uv run ttr cloud run --cpu 16 -- arena --agents h3,h4 --blocks 2000
uv run ttr cloud pull                       # fetch any jobs not yet pulled
```

`infra/modal_app.py` builds the engine into a Linux image and runs each command in its
own directory on a `ttr-runs` Volume; arenas come back as their own databases and are
merged into `runs/results.db`. `--check-local` replays the arena here and requires every
game to match -- Linux x86 and macOS ARM agree game for game (12,800 games checked).
Credentials stay in `~/.modal.toml`.

## Layout

```
ticket_to_ride/
  data/       board data (generated from RULES.md), for `ttr map` and the UI; layout/, where
              the client draws each city and route (`make layout`)
  engine/     a thin re-export of the Rust engine
  agents/     agent specs and the registry (the heuristics are Rust); search and learned agents
  rl/         the encoder contract, networks, PPO and its league, checkpoints, learned agents
  tracking/   run directories and the metrics record (metrics.jsonl, TensorBoard)
  eval/       paired-seed arena (heuristics in Rust, learned agents on batched VecEnvs),
              the panel, Bradley-Terry ratings, SPRT, results store
  ui/web/     the game server (`ttr serve`): protocol, views, games, play store, ratings
web/          the browser client: Svelte + TypeScript, built by Vite into ui/web/static/
tools/        gen_board.py: RULES.md -> the engine's board data; gen_protocol.py: the web
              schema; gen_layout.py: the board's layout and basemap for the client;
              fit_tickets.py: plays games and fits what track tells of tickets (data/tickets.pt)
crates/
  ttr-core/   the engine, the observation encoder, H0-H6 -- pure Rust, standalone `cargo test`
  ttr-py/     thin PyO3 shim (`ttr_rust`); contains no game logic
  ttr-tools/  never shipped: the golden corpus (format, generator, checker) and bench-obs
tests/golden/ the golden corpus
```

[RULES.md](RULES.md) is the human-readable source of truth for the rules, the map, and
the destination tickets. It is transcribed into checked-in constants by
`tools/gen_board.py`, never parsed at runtime.

### Generated files

Generated files are checked in, each with a `--check` mode wired into pre-commit and the
test suite. **Do not edit them by hand; regenerate them.**

| Output | Source | Regenerate |
| --- | --- | --- |
| `data/maps/usa.toml`, `crates/ttr-core/src/board_gen.rs` | RULES.md | `make board` |
| `ui/web/protocol.schema.json` | `ui/web/protocol.py` | `make protocol` |
| `data/layout/{usa,mini}.json` | `data/layout/*.toml`, the maps, Natural Earth | `make layout` |
| `web/src/api/protocol.ts` | `ui/web/protocol.schema.json` | `cd web && npm run types` |

The golden corpus under `tests/golden/corpus/` is a **frozen fixture**, not a regenerated
output: `gen-corpus` checks it and refuses to rewrite it except at a `CONTRACT_VERSION` or
`OBS_VERSION` bump -- a diff means the engine plays a different game, never "regenerate it".

## Docs

- **[docs/CONTRACT.md](docs/CONTRACT.md)** — the frozen contract: PRNG, draw procedure and
  `state_hash()`, plus the golden-corpus format. Changing anything in it is a versioned
  event that re-signs the corpus.
- **[docs/PLAN.md](docs/PLAN.md)** — the approved implementation plan. Design of record:
  engine architecture, action/observation spaces, algorithm ladder, evaluation methodology,
  and the phase breakdown with exit criteria.
- **[docs/WORKLOG.md](docs/WORKLOG.md)** — dated log of what was done and why, including
  deviations from the plan.
- **[docs/WEB_PROTOCOL.md](docs/WEB_PROTOCOL.md)** — the game server's REST and WebSocket
  protocol; the Pydantic models in `ticket_to_ride/ui/web/protocol.py` are its source.
- **[docs/GOTCHAS.md](docs/GOTCHAS.md)** — traps already hit (with the fix in place), and
  known traps in work not yet written. Read before touching build config or the engine.
- **[docs/reproducibility.md](docs/reproducibility.md)** — the three reproducibility levels,
  what each actually promises, and the seeding discipline behind them.
- **[docs/NEXT_STEPS.md](docs/NEXT_STEPS.md)** — what to try next and why; a proposal under
  discussion.
- **[docs/lab_notebook.md](docs/lab_notebook.md)** — raw material for an eventual write-up:
  decisions and why, what we saw, what went wrong, the tradeoffs.
