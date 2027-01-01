# What to try next, and why

*Updated 2027-01-01, after the third night and a search for what holds the agent back. Still a proposal to argue
with. Once we agree, PLAN.md §14.3 changes to match. The history and evidence are in
[lab_notebook.md](lab_notebook.md).*

## The short version

The third night worked, and it worked where we aimed. After practising with random hands of tickets, the network finishes
81% of its own tickets instead of 76%, and 75% of the ones DeepTTR would pick instead of 66%. It beats the second
night's network 57% of the time, and DeepTTR's 43% of the time, up from 38.5%. Looking ahead, it beats DeepTTR's network
66% of the time, up from 59%.

It still prefers cheap tickets, and each night adds less. The second night's network beat the first's 64% of the time,
the third's beats the second's 57%. So I'd repeat it only on a night when nothing better is ready.

We also know better where it loses. Late in the game the network picks the wrong routes, and practice doesn't mend
that, because it almost never tries the right ones. Look-ahead finds them, but our rule for trusting it was too
cautious.

1. **Let it act on what it sees.** A bolder look-ahead is built, and a match of 4,000 games decides today.
2. **Then look earlier, and for longer.** Each is one number to change and one match.
3. **Play DeepTTR at its best,** its large network looking ahead. That needs a rented machine.
4. **Play people.** Your games are still the test that counts.
5. **Build the map into the network.** That's the big step, and in the long run I expect the most from it.

## Where we stand

| It wins against | The first night's network | The second night's | The third night's | The third, looking ahead |
|---|---|---|---|---|
| H6, our best scripted bot | 86% | 88% | 90% | not played yet |
| DeepTTR, not looking ahead | 29.5% | 38.5% | 42.9% | 65.6% |

Looking ahead, the second night's network won 94% against H6 and 59.2% against DeepTTR's large network. Against
DeepTTR's small network it won 59 of 100 games when that looked ahead too.

| Average per game | Our new network | DeepTTR | You, against H6 |
|---|---|---|---|
| Points from routes | 88 | 78 | 86 |
| Points from tickets | +16 | +32 | +34 |
| Tickets finished | 1.6 | 2.8 | 2.8 |

**DeepTTR plays tickets the way you do.** It finishes nearly all it takes, and in over half its games it
draws more around turn 51.

## What holds it back

Measured with the second night's network, by swapping one thing at a time on the same deals. The rows overlap, so they
don't add up.

| Games lost in 100 against DeepTTR | The network alone | The full agent |
|---|---|---|
| Choosing the wrong routes, once a side is down to 30 trains | 22 | 6, by not knowing the tickets |
| Dearer tickets, which DeepTTR picks and finishes | 10 | not measured |
| Moves before 30 trains, as far as look-ahead can tell | 3 | 1 |
| Its own last turn | 2 | 0 |

- **Practice can't find the late routes.** Six in ten of them had less than 1 chance in 100,000 of being tried, and the
  third night left them there. Look-ahead finds most of them.
- **Look-ahead can't pick better tickets.** That has to come from training, and the third night made a start.

## The steps

### 1. Let it act on what it sees

Late in the game the agent plays every possible move out many times. Until now a move had to look about 12 wins in 100
better before it replaced the network's own choice. We set that before the agent could guess tickets, when its forecasts
were far too rosy. So it often sees a better move and leaves it.

The bolder rule spends the same number of trial games on telling the best few moves apart, and then plays the best. It
changes six late moves in ten instead of two.

**The test:** both rules play 2,000 games against DeepTTR's large network, on the same deals. The bolder one has to win
at least 2.5 more in 100, by more than luck explains. Then it may not lose more than 2 in 100 against H6.

**The catch:** we expect a gain because the agent's own forecasts say so, and those have flattered us before.

### 2. Then look earlier, and for longer

- **From 42 trains on, not 30.** With the cautious rule, looking earlier won nothing. But that rule changes only 2% of
  the first moves, so it couldn't have shown much. By the forecasts the bolder one also gains between 42 and 31
  trains, for more than twice the computing.
- **Three times as many trial games.** A move would take about 0.4 seconds instead of 0.2.

Each has to win 2 more games in 100 on the same deals, or we leave it.

### 3. Play DeepTTR at its best

That match tells us which program is better. In every match against its large network so far, DeepTTR played without
looking ahead. With it, a move takes that network about 10 seconds on this laptop. Showing that a 55% win rate is better
than even takes about 600 games, or three and a half days. I'd now expect ours to be slightly ahead, but that's an
estimate from other matches.

A rented machine needs hours. I'd expect about $25 for the match, and it could be twice that, so I'd start with a speed
test for $1. Our own big test matches could go there too, for a few dollars each, in under an hour instead of three.

**I'd keep DeepTTR as a test and never train against it.** It's the only outside test we have, and beating it would prove
less afterwards.

### 4. Play people

It reads people too. In the 14 games by you and your friend that we had recorded by then, it gave the tickets a person
really held 15 times the chance that a blind guess would. Since then it has won both games your friend played against
it, 122–107 and 118–105. The review now shows what it thought you held, move by move.

Play slowly, and expect it to go for your gaps. If you win eight games of ten, it isn't there yet. If you
win two or fewer, it's probably better than you.

### 5. Build the map into the network

Ours reads the board as one long list of numbers, and has to learn each route for itself. DeepTTR's reads each route,
city and ticket as a thing of its own, and knows which of them touch. It is also 17 times larger.

There is a first sign that this matters. Adding a tiny network that judges every route by the same rule was enough to win
57.6% against the same network without it.

It costs far more computing for each move. The estimate is $50 for one try on a rented GPU and $150 to $200 in all, and
it could be three times that. So I'd first see how far steps 1 to 3 take us. Meanwhile we're looking for a version small
enough to train here, which would begin by copying our current network instead of starting from nothing.

## What I'd leave for later

| Idea | Why it can wait |
|---|---|
| Another night of the same training | It still helps, but each night adds less. The network alone won 9 more games in 100 against DeepTTR after the second night, and 4.5 more after the third |
| Lessons about the late routes | They're built. With them the network alone wins 58% instead of 44% against DeepTTR's small network, but hardly more against its large one, and look-ahead finds most of those routes anyway |
| Teaching it to draw tickets in mid-game | It never tries, so practice can't teach it. But DeepTTR's draws were worth only about 3 wins in 100 to it, and even that could be luck |
| A mix of training opponents (the style league, Phase 6.1) | DeepTTR trained that way, so it's worth trying if practice alone isn't enough |
| Guessing your cards as well as your tickets | It's the next most useful guess, but days of work. First we'd test what knowing the real cards is worth |
| A better guess at your tickets | Knowing DeepTTR's real tickets would win us only about 6 more games in 100 than guessing them does |
| Memory of past moves | Worth trying once longer training stops helping |
| More players, other maps | The same recipe should run there. First make sure of this one |

## What should count as superhuman

- **Beat the best program first,** with both sides at full strength. DeepTTR calls itself superhuman. If ours
  can't beat it, ours isn't.
- **Beat strong people, not our own bots.** Those stopped telling us much some time ago: 88% against H6 gave
  no hint of losing to DeepTTR.
- **Beat people who are trying.** Your two games were quick ones. The games that count should be played
  slowly.
- **Fix the number of games in advance.** To show it's better than even, we'd need about 170
  games if it truly wins 60%, about 40 at 70%, and about 20 at 80%. (That allows a 5% risk of
  a false claim and a 20% risk of missing a real edge.)

**I take one suggestion back.** I'd proposed dropping "draws extra tickets" from PLAN.md's finish line for this
phase. The strongest network we know does it in over half its games, so I'd keep it. The swap above can't
show yet that it wins games by it.

## Questions for you

1. May we rent machines for the matches, for at most $40 in all?
2. Would you play about ten games against the new agent, at your own pace?
3. Who should it have to beat? You, a top-ranked online player, several of them?

## To start the games again

Run these from this worktree. Yours, at http://localhost:8000, with the new agent first in the list:

```bash
uv run ttr serve --agents look:runs/champions/self-play-third-night.pt,look:runs/champions/self-play-second-night.pt,ppo:runs/champions/self-play-third-night.pt,h6,h5,h3
```

Your friend's, at http://localhost:8001, with the same new agent, the first night's, and a separate record of games:

```bash
uv run ttr serve --port 8001 --db runs/play-friends.db --agents look:runs/champions/self-play-third-night.pt,ppo:runs/champions/self-play-night.pt
```

Both can be reached only from this laptop. Adding `--host 0.0.0.0` opens one to everyone on the same
Wi-Fi, with no password.

## Keep these files safe

All three nights' networks, everyone's games, the matches against DeepTTR and a copy of October's runs are in
one git-ignored folder: `runs/` in the worktree `.claude/worktrees/eager-driscoll-1a583f`. The second night's
training run is in `runs/` of the worktree `guess-tickets-f1ac33`, the third night's in `bigger-hands-d21fb5`, and the
search for what holds it back in `strongest-bot-13a6ed`. Cleaning up any of these worktrees would delete
what's in it. I'd move them all into `runs/` in the main checkout.
