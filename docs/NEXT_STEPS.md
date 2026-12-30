# What to try next, and why

*Updated 2026-12-30, after a night of self-play. Still a proposal to argue with. Once we agree,
PLAN.md §14.3 changes to match. The history and evidence are in
[lab_notebook.md](lab_notebook.md).*

## The short version

The night worked. An agent trained from scratch, only against itself, is the strongest we have by
a wide margin, and the first that finishes its tickets. It beats every October agent at least 95%
of the time and H6 88% of the time.

Our bots can no longer tell us how good it is. So I would do this, in order:

1. **You play it.** About ten games.
2. **Train again, twice as long, with a new seed.** One long night.
3. **Build search,** which can start now, since it can be written while the laptop trains.

## Where we stand

| Average per game against H6 | You (9 games) | October's best | The night's agent |
|---|---|---|---|
| Points from routes | 86 | 89 | 94 |
| Points from tickets | +34 | −23 | +7 |
| Tickets finished | 2.8 | 0.01 | 1.2 |
| Wins | 8 of 9 | 71% | 88% |
| Points ahead at the end | 42 | 17 | 34 |

Against H6, you and the agent look about level. Nine games can't say more than that.

PLAN.md's finish line for this phase has four parts:

| To finish Phase 6 | The night's agent | |
|---|---|---|
| A copy of it, trained only to beat it, wins 55% at most | 49%, the best of four copies | Yes |
| Rates 2050 or more against the scripted bots | 2143 | Yes |
| Wins 55% or more against every October agent | 95% or more | Yes |
| Finishes a ticket a game, and draws extra tickets in some games | 1.1 to 1.2; never draws | Half |

**I would drop the half it misses.** Drawing tickets was on the list as a sign that an agent isn't
just rushing. This one finishes tickets, so the sign has done its job. When I made it draw late by
rule, as you do, it broke even at best. If you beat it with late tickets, I'm wrong about this.

## What the night showed

**A slow fade is my best guess for what kept the tickets.** We pay the agent a small bonus for
keeping its play varied. In ten-minute trials the bonus faded fast, and the agent dropped its
tickets and rushed, even against itself. Over the night the bonus started at ten times October's
size and faded over more than five hours. The agent began to rush, left the rush again while the
bonus was still high, and then kept its tickets as its play sharpened.

**It was still improving when it stopped, slowly.** The final agent wins 63% against itself from
about 05:00, 59% from about 06:00 and 52% from about 07:00. By then the learning rate and the
bonus had both hit their lowest settings, so I can't tell whether it has run out of room or just
of schedule.

**What I don't know.** This is one run. It differed from the trials in more than the fade, and from
October's agents in more still, so I can't prove what mattered or how much was luck.

## The steps

### 1. You play it

Our best scripted bot now beats it in about one game in eight, and October's agents do worse. Only
near-copies of it come close. A person is the test that would teach us most: if you beat it, how
you do it tells us what to work on.

It's ready. The branch that shows the network its ticket offers is merged here, and the agent is in
the game's lobby as "PPO (self-play-night)". To start the game again later, from this worktree:

```bash
uv run ttr serve --agents ppo:runs/champions/self-play-night.pt,h6,h5,h3
```

Leave "Rated" ticked, so your seat is drawn at random. Every game is recorded in `runs/play.db`, and
I can study them afterwards the way I did your nine against H6.

**What ten games can say.** If you win eight or more, it isn't there yet. If you win two or fewer,
it's probably better than you. In between we'd need more games.

### 2. Train again, twice as long, with a new seed

Same recipe, about twelve hours, with the fade stretched to match.

- **It checks the result.** A second run with a different seed tells us whether the first was luck.
- **It shows where the ceiling is.** If twice the training wins clearly, more computing power is the
  next thing to buy. If it doesn't, the limit is elsewhere, and step 3 matters more.

**The catch:** it changes two things at once. If it comes out weaker, I won't know whether that's
the seed or the longer fade. I'd accept that to save a night.

The slow fade also has to go into the main code first. It is ten lines and lives in a script today.

### 3. Search at decision time

Before each move, play out many continuations with the network in both seats, and shift toward the
moves that did best. The [Stratego](https://arxiv.org/abs/2511.07312) team relied on this; the
[Generals.io](https://arxiv.org/abs/2606.23348) team didn't need it. It should get more out
of the same network, and we now have one worth searching with.

**One thing to fix first:** our sampler of possible hidden states
([resample.rs](../crates/ttr-core/src/resample.rs)) reshuffles the opponent's cards but keeps
their real tickets. Search built on it today would be cheating.

**The catch:** it's the biggest thing to build on this list, and it makes every move slower.

## What I'd leave for later

| Idea | Why it can wait |
|---|---|
| The style league (Phase 6.1) | It was meant to make agents play tickets and be hard to exploit, and self-play alone did both. Worth building if someone finds a style that beats this one |
| Starting from a copy of H6 | It was the fallback if self-play never found tickets |
| Memory of past moves, guessing the opponent's tickets | Worth trying once longer training stops helping |
| Bigger network | October's was worse in the same time. Worth another look if step 2 shows a ceiling |
| More players, other maps | The same recipe should run there. First make sure of this one |

## What should count as superhuman

- **Beat strong people, not bots.** Partway through the night the agent rated 1985, no higher than
  October's best, while beating them 95% of the time. Ratings against the scripted bots stopped
  measuring strength some time ago.
- **Fix the number of games in advance.** To show it's better than even, we'd need about 170
  games if it truly wins 60%, about 40 at 70%, and about 20 at 80%. (That allows a 5% risk of
  a false claim and a 20% risk of missing a real edge.)

## Questions for you

1. Would you play about ten games against it?
2. Can it have the laptop for twelve hours one night? If not, when would you pay for a GPU?
3. Are you happy to drop "draws extra tickets" from the finish line?
4. Who should it have to beat? You, a top-ranked online player, several of them?

## Keep these files safe

The night's agent, your games against it, a copy of October's runs and a copy of your nine games
against H6 are all in one git-ignored folder: `runs/` in the worktree
`.claude/worktrees/eager-driscoll-1a583f`. Cleaning up that worktree would delete them. I'd move them
into `runs/` in the main checkout.
