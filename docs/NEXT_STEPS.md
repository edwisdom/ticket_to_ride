# What to try next, and why

*2026-12-29, after Phase 6.0. This is a proposal to argue with, not a settled plan. Once we
agree, PLAN.md §14.3 changes to match. The history and evidence are in
[lab_notebook.md](lab_notebook.md).*

## The short version

October's learned agents never learned to use destination tickets. I think the main cause is
a gap in what we show them: **when an agent is offered three tickets, nothing in its input
says which three.** Every learned agent so far has picked its tickets blind.

So I would do this, in order:

1. Show the network the tickets on offer, and add a test that would have caught the gap.
2. Rerun October's first experiment with only that changed. It takes about 25 minutes and
   tells us whether I'm right.
3. Train from scratch by self-play, overnight instead of for half an hour.
4. Have you play the result. You are probably the strongest opponent this project has.
5. Add search at decision time, once the network alone stops improving.

I would put Phase 6.1, the style league, on hold. The case for it rests on agents that
couldn't see their tickets.

## Where we stand

On our scale the scripted bot H3 is 1500 and H6, the best scripted bot, is about 1876. The
best learned agent is at 2020–2045 and beats H6 about 70% of the time. You beat H6 in 8 of 9
recorded games. Nine games can't pin your rating down: they fit anything from level with H6
to far above it.

How each of you beats H6 says more than the ratings:

| Average per game against H6 | You | Best learned agent |
|---|---|---|
| Points from routes | 86 | 89 |
| Points from tickets | +34 | −23 |
| Tickets completed | 2.8 | 0.01 |

You score almost the same from routes and also finish your tickets. So giving up on tickets
is not the price of playing the routes well, and the gap is more than 50 points a game.

## What I found

The encoder ([obs.rs](../crates/ttr-core/src/obs.rs)) fills in a ticket's details only once
the ticket is in your hand. While three tickets are on offer, it writes nothing about them.
Four checks agree:

- **The input doesn't change.** Across 3,000 opening deals with 2,121 different offers, the
  ticket part of the input was identical every time.
- **The choices look random.** The agents keep two tickets worth 23.3 points on average.
  A random pair is worth 23.3. The two cheapest would be worth 19.0.
- **The losses match.** October's agents lost about 23 points a game on tickets, which is
  two random tickets, both failed.
- **Choosing for them helps at once.** I left two October agents untouched except that a
  rule keeps the two cheapest tickets. Both gained about 36 Elo with no training. That only
  makes the failures cheaper; it doesn't teach them to finish anything.

### Why this could explain October

A big part of playing tickets well is drawing three late, when your network is large, and
keeping one that is nearly or already connected. You did this five times in those nine
games, always from turn 50 on (your games last about 72). You kept one ticket each time,
worth 10 to 20 points, and completed all five.

An agent that can't see the three gets a random ticket from that move, and a random ticket
loses points on average. "Never draw tickets" was the right lesson for it to learn. And
practice couldn't help: with the offer hidden, its choices could never beat chance.

It would also explain why nothing we tried in October brought tickets back. Ticket shaping, a
ticket bonus, forced draws and the exploiter league all changed the rewards, the opponents or
the amount of practice. None of them gave the network the missing information.

### What I'm not sure of

The agents could always see the tickets they *held*, and they still chose not to finish them.
So the fix only works if being able to choose makes tickets worth holding. Your games suggest
it does. But rushing might still be the best answer to these particular bots, even with the
tickets visible. Step 2 will show which, and if the rush wins, step 3 matters more.

## The steps

### 1. Fix the input

Add the offered tickets by slot, what each keep choice would cost in trains, and the agent's
own longest route (it sees only its opponent's). Then add the missing test: at every kind of
decision, if two positions differ in something the player can see, the network's input must
differ too.

I tried the ticket part in a scratch copy. It's about 130 lines, the existing features stay
byte-identical, and the opponent never sees the offer.

**The catch:** this is a new observation version, so October's checkpoints stop loading. If
the new features go at the end, old agents could still play by reading only the part they
know. That is a small compatibility rule to carry; the alternative is to drop them.

### 2. Rerun October's first experiment

Same settings, same seed, same scripted opponents. October's curve is the comparison: 1518 at
10M steps, 1912 at 50M, 2019 at 121M. Watch tickets completed as closely as the rating.

**If tickets appear,** the gap was the main cause and we go on to step 3.
**If the rush stays,** the scripted bots reward it, and self-play is the real test.

*Not run yet: the laptop was at 3% battery and unplugged.*

### 3. Self-play from scratch, overnight

Start from random weights, with the current network in both seats. No scripted bots, no past
versions, no league. Start with more randomness than October did, then fade both the
randomness and the learning rate over the run.

- **October never tried this.** Every self-play and league agent started from the rusher, so
  they all inherited its habits.
- **It's what worked elsewhere.** The [Stratego](https://arxiv.org/abs/2511.07312) and
  [Generals.io](https://arxiv.org/abs/2606.23348) teams both report beating top humans this
  way, without a league. A [large comparison](https://arxiv.org/abs/2502.08938) found that
  plain methods like our PPO match or beat the specialised ones.
- **October's runs were short.** The longest was 41 minutes and 183M steps. A night is about
  2 billion.

**The catch:** those teams used 4 to 16 datacentre GPUs for a week. Our game is smaller, but
I don't know that one laptop night is enough. If the curve is still climbing in the morning,
that is the argument for renting a GPU.

The exploiter stays, as a measurement: train a fresh agent only to beat ours, and see how
often it wins.

### 4. You play it

Every rating we have comes from bots, and October showed how far that can mislead: the agent
rated 2020 lost 81% of its games to an agent trained for ten minutes to beat it. You don't
have to wait for step 3. Playing October's agent now would tell us how good the rush is
against a person: `uv run ttr serve --agents h6,ppo:<checkpoint>`. I checked that it starts.
It's best done before step 1 lands, because of the catch above.

### 5. Search at decision time

Before each move, play out many continuations with the network in both seats and shift toward
the moves that did best. The Stratego team did this; the Generals.io team didn't need it. I'd
wait until the network levels off, because search builds on whatever the network knows.

**One thing to fix first:** our sampler of possible hidden states
([resample.rs](../crates/ttr-core/src/resample.rs)) reshuffles the opponent's cards but keeps
their real tickets. Search built on it today would be cheating.

## What I'd leave for later

| Idea | Why it can wait |
|---|---|
| Style league (Phase 6.1) | It answers "why do they all rush?", which step 2 may answer for less |
| Memory of past moves, guessing the opponent's tickets | Worth having, but only after the agent can see its own |
| Bigger network | The 4x one was about 170 Elo worse in the same time |
| More players, other maps | Nothing here rules them out; the input is already built per map |

## What should count as superhuman

- **Beat strong people, not bots.** PLAN.md asks for a rating of 2050 against the scripted
  bots. October's agent with the two-cheapest rule already reads 2082, so that bar no longer
  means much.
- **Fix the number of games in advance.** To show it's better than even, we'd need about 170
  games if it truly wins 60%, about 40 at 70%, and about 20 at 80%. (That allows a 5% risk of
  a false claim and a 20% risk of missing a real edge.)

## Questions for you

1. Does the ticket story match how you think about the game? You know it better than I do.
2. Would you play about 20 games against October's agent? I expect you to win most of them. If
   you don't, the rush is stronger than I think and this plan changes.
3. Is the laptop free overnight, and at what point would you pay for a GPU?
4. Who should it have to beat? You, a top-ranked online player, several of them?

## Before anything else

October's checkpoints and training logs exist in one place: the git-ignored `runs/` folder of
a leftover worktree (`.claude/worktrees/game-ui-heuristic-testing-faef81`, 2.4 GB). Cleaning
up worktrees would delete them. The same goes for your nine games against H6, in
`.claude/worktrees/rtk-removal-f18a26/runs/play.db`. Both should be copied somewhere safe.
