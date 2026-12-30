# What to try next, and why

*Updated 2026-12-30, after the first test. This is still a proposal to argue with. Once we
agree, PLAN.md §14.3 changes to match. The history and evidence are in
[lab_notebook.md](lab_notebook.md).*

## The short version

October's learned agents ignore their destination tickets and win by rushing. On December 29
I found that they had been choosing tickets blind: when three were on offer, nothing in the
network's input said which three. I thought that was the main reason they ignore them.

**We tested it, and it isn't.** Once an agent could see the offer, it learned to pick
tickets sensibly. It still rushed, finished 0.03 tickets a game, and ended up no stronger
than October's agent was after the same training. The gap was a real fault, but fixing it
isn't enough.

What I now think matters more is that **training gives up on tickets in its first minute**,
while the agent still plays almost at random, and never tries them again. So I would do
this, in order:

1. Train by self-play from scratch, with exploration kept alive. Overnight.
2. If tickets still don't appear, start from a copy of H6, which already plays them.
3. Put the input fix into the main code.
4. Have you play the result. You are probably the strongest opponent this project has.
5. Add search at decision time, once the network alone stops improving.

## Where we stand

On our scale the scripted bot H3 is 1500 and H6, the best scripted bot, is about 1876. The
best learned agent is at 2020–2045 and beats H6 about 70% of the time. You beat H6 in 8 of 9
recorded games. Nine games can't pin your rating down: they fit anything from level with H6
to far above it.

| Average per game against H6 | You | October's best agent | New agent, offer visible |
|---|---|---|---|
| Points from routes | 86 | 89 | 89 |
| Points from tickets | +34 | −23 | −19 |
| Tickets completed | 2.8 | 0.01 | 0.03 |

You score almost the same from routes and also finish your tickets. So giving up on tickets
is not the price of playing the routes well, and the gap is still more than 50 points a game.

## What the test showed

I repeated October's first experiment and changed only the input: same settings, seed and
opponents, 120M steps, 28 minutes. PLAN.md's bar for playing the whole game is one completed
ticket a game. The agent managed 0.03.

- **It learned to choose.** It keeps an opening pair worth 19.2 points, almost the two
  cheapest (19.0). October's agents kept what amounts to a random pair (23.3).
- **Its choices now count.** Replacing them with random ones costs it 36 Elo. For October's
  agent the same swap cost 3, which is within the error.
- **It got no stronger overall.** From 100M to 120M steps its rating averaged 1995, and
  October's averaged 1994. So the rest of its play must be slightly weaker. With one run of
  each, I can't tell whether that is luck.
- **It still rushes.** It drew no extra tickets in 2,048 games.

### Why I think it gives up

**It stops trying almost at once.** At the start of training it draws tickets on about 1 turn
in 12. After 3M steps, which take 40 seconds, that is down to 1 in 60,000. After 5M it is
about one in a million, and it never really recovers. October's run did the same.

**At that moment it is right to stop.** A beginner finishes almost none of the tickets it
draws, so each one costs points. Later the same move would be worth another look, but the
agent no longer makes it.

**Then the rest of its play grows away from tickets.** Suppose a player with about 12 trains
left draws three tickets. How often is at least one within 6 trains? For you, 82% of the
time. For the new agent, 72% halfway through training and 56% at the end.

**One setting decides how fast.** We pay the agent a small bonus for keeping its play varied.
I tried four sizes in 30-second self-play trials. With October's size, ticket draws were down
to 1 turn in 1.8 million after 3M steps. With 20 times that, they were still at 1 turn in 170.

This is my best explanation now, and it deserves the same suspicion as my last one. It is
also possible that rushing is simply the best way to beat these scripted bots. Step 1 changes
both things at once. If tickets appear, we can work out afterwards which one mattered.

### What you do that it doesn't

You drew late tickets five times in those nine games, and the pattern is the same each time.
You had finished your own tickets. You had 7 to 19 trains left. You kept the ticket that
needed the fewest trains, 3 to 6 of them, worth 10 to 20 points. Then you built it.

### What I got wrong

I argued for shelving Phase 6.1, the style league, because the blind offer probably explained
the rush. It doesn't, so that argument is gone. I still wouldn't build the whole league
first, but its most useful ingredient, an agent that starts out playing tickets, is now
step 2.

## The steps

### 1. Self-play from scratch, with exploration kept alive

Start from random weights, with the current network in both seats. No scripted bots, no past
versions, no league.

- **Self-play, because the scripted bots reward rushing.** They finish their tickets if you
  give them time, so ending the game early hurts them. Two copies of a beginner have no
  tickets to deny each other. A finished ticket is a swing of about 20 points, which should
  then decide games. This is reasoning, not evidence.
- **From scratch, because habits stick.** Every self-play agent in October started from the
  rusher and kept rushing. The [Stratego](https://arxiv.org/abs/2511.07312) and
  [Generals.io](https://arxiv.org/abs/2606.23348) teams, who both report beating top humans,
  started from random play.
- **With much more exploration, because of the collapse above.** Start at about 20 times
  October's variety bonus, the only size I tried that kept ticket draws alive. It also makes
  the agent's play sloppier, so fade it out over the night, along with the learning rate.

It needs settings, not new code; I've checked that it runs. And we shouldn't have to wait for
morning to learn something: if tickets are going to appear, I'd expect completions to start
rising within the first hour.

**The catch:** those teams used 4 to 16 datacentre GPUs for a week. A laptop night is over 2
billion steps, more than ten times October's longest run. Our game is smaller, but I don't
know that it's enough. If the curve is still climbing in the morning, that is the argument for
renting a GPU.

### 2. If that fails, start from a copy of H6

H6 finishes about two tickets a game and draws more when it can use them. Train a network to
imitate it, then let it improve from there.

- **For:** it plays tickets from the first minute. It's also the most direct test of whether
  a ticket player can beat the rusher.
- **Against:** it starts with H6's habits, as October's agents started with the rush, and it
  could still drift back to rushing.

### 3. Put the input fix into the main code

Any agent that is going to play tickets needs it, whichever of the two steps above works. I
have it working in a scratch copy, in about 130 lines. The real version should also show the
agent its own longest route (it sees only its opponent's), and come with the test that would
have caught the gap: if two positions differ in something the player can see, the network's
input must differ too.

**The catch:** this is a new observation version, so October's checkpoints stop loading. If
the new features go at the end, old agents could still play by reading only the part they
know. That is a small compatibility rule to carry; the alternative is to drop them.

### 4. You play it

Every rating we have comes from bots, and October showed how far that can mislead: the agent
rated 2020 lost 81% of its games to an agent trained for ten minutes to beat it. You don't
have to wait for step 1. Playing October's agent now would tell us how good the rush is
against a person: `uv run ttr serve --agents h6,ppo:<checkpoint>`. It's best done before step
3 lands, because of the catch above.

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
| The full style league (Phase 6.1) | Step 2 tries its key ingredient first. Worth building if every agent still plays one way |
| Memory of past moves, guessing the opponent's tickets | Worth having once the agent plays its own |
| Bigger network | The 4x one was about 170 Elo worse in the same time |
| More players, other maps | Nothing here rules them out; the input is already built per map |

## What should count as superhuman

- **Beat strong people, not bots.** PLAN.md asks for a rating of 2050 against the scripted
  bots. October's agent, given a rule that keeps its two cheapest tickets, already reads
  2082. That bar no longer means much.
- **Fix the number of games in advance.** To show it's better than even, we'd need about 170
  games if it truly wins 60%, about 40 at 70%, and about 20 at 80%. (That allows a 5% risk of
  a false claim and a 20% risk of missing a real edge.)

## Questions for you

1. Is the laptop free overnight, and at what point would you pay for a GPU?
2. Would you play about 20 games against October's agent? I expect you to win most of them. If
   you don't, the rush is stronger than I think and this plan changes.
3. Who should it have to beat? You, a top-ranked online player, several of them?

## Before anything else

October's checkpoints and training logs exist in one place: the git-ignored `runs/` folder of
a leftover worktree (`.claude/worktrees/game-ui-heuristic-testing-faef81`, 2.4 GB). Cleaning
up worktrees would delete them. The same goes for your nine games against H6, in
`.claude/worktrees/rtk-removal-f18a26/runs/play.db`. Both should be copied somewhere safe.
