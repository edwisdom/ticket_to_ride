# What to try next, and why

*Updated 2027-01-01, after the trial that chose the next night's settings. Still a proposal to argue with. Once we
agree, PLAN.md §14.3 changes to match. The history and evidence are in [lab_notebook.md](lab_notebook.md).*

## The short version

The third night worked, and it worked where we aimed. After practising with random hands of tickets, the network finishes
81% of its own tickets instead of 76%, and 75% of the ones DeepTTR would pick instead of 66%. It beats the second
night's network 57% of the time, and DeepTTR's 44% of the time, up from 37%. Looking ahead, it beats DeepTTR's network
66% of the time, up from 59%.

I had hoped a bolder look-ahead would add more at once. It won 1.3 more games in 100, give or take 2.4, where we had asked
for 2.5. So it stays off, and the next gain has to come from training.

There we found something to improve. Late in the night, about 99% of what a batch of games taught the network was luck.

1. **Train again, but learn more from each game.** Three settings change. They passed their trial today, and the night is
   ready to start.
2. **Play DeepTTR at its best,** its large network looking ahead. That needs a rented machine.
3. **Play people.** Your games are still the test that counts.
4. **Build the map into the network.** That's the big step, and in the long run I expect the most from it.

## Where we stand

| It wins against | The first night's network | The second night's | The third night's | The third, looking ahead |
|---|---|---|---|---|
| H6, our best scripted bot | 86% | 88% | 90% | not played yet |
| DeepTTR's large network, not looking ahead | 30% | 37% | 44% | 66% |

Looking ahead, the second night's network won 94% against H6 and 59% against DeepTTR's large network. Against
DeepTTR's small network it won 59 of 100 games when that looked ahead too.

**Training still makes the full agent better,** not only the network in it. On the same 2,000 games against DeepTTR's
large network, the full agent won 66% with the third night's network and 58% with the second night's.

**Our main rating** comes from games between our own networks and DeepTTR, with DeepTTR's large network fixed at 2200. It
replaces the one from the scripted bots, which couldn't tell our three nights apart. No DeepTTR rated here looks ahead.

| | Alone | Looking ahead and guessing tickets |
|---|---|---|
| First night | 2036 | not played |
| Second night | 2112 | 2261 |
| Third night | 2155 | 2317 |
| DeepTTR's small network | 2141 | not rated |
| H6, our best scripted bot | 1706 | |

`uv run ttr rate ppo:<network>` gives the number for a new network. The agents that look ahead are rated by their matches
against DeepTTR only. Against our own networks the champion would come out near 2490, because it guesses their tickets
best.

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
- **Neither practice nor look-ahead has taught it to pick better tickets.** After a night of practising with random hands it
  finishes more of what it holds, but still opens with the same two cheap ones. Against itself those really are best.

## The steps

### 1. Train again, but learn more from each game

What it practises stays the same. How it learns changes:

| | The third night | The next one |
|---|---|---|
| How much of what follows a move counts in judging it | 0.95 | 0.9 |
| How often it learns from each decision | twice | once, which leaves time for about 4 billion decisions instead of 2.4 |
| The bonus for varied play | starts high | starts lower |

Most of what follows a move is cards that had nothing to do with it. So the less of it counts, the less luck it learns
from.

**The trial said yes.** The old and the new settings each trained twice for 35 minutes, from the same point of the third
night.

| | The old settings | The new ones |
|---|---|---|
| Decisions in 35 minutes | 165 million | 268 million |
| Games won against each other | 49.5% | 50.5% |
| Games won against DeepTTR's large network, 2,000 each | 39.1% | 42.6% |

The lead is small, but it shows in all four pairings, and again on 80,000 games with fresh deals. The lead against
DeepTTR is less certain than it looks. One of the two old runs came out weak, and counted in points the lead is only
about half as big. A version that went further, counting 0.8, was no better.

**What I expect:** about 4 more wins in 100 against DeepTTR from nine hours of it. That's an estimate, and anything from
none to 8 wouldn't surprise me.

**The catch:** 35 minutes can't show what a whole night brings. And the three settings changed together, so we can't say
which of them helped.

It starts with one command, from the worktree `strongest-bot-13a6ed`:

```bash
.venv/bin/python runs/2027-01-01-what-next/night/start.py once-0.9 until=07:00
```

### 2. Play DeepTTR at its best

That match tells us which program is better. In every match against its large network so far, DeepTTR played without
looking ahead. With it, a move takes that network about 10 seconds on this laptop. Showing that a 55% win rate is better
than even takes about 600 games, or three and a half days. I'd now expect ours to be slightly ahead, but that's an
estimate from other matches.

A rented machine needs hours. I'd expect about $25 for the match, and it could be twice that, so I'd start with a speed
test for $1. Our own big test matches could go there too, for a few dollars each, in under an hour instead of two.

**I'd keep DeepTTR as a test and never train against it.** It's the only outside test we have, and beating it would prove
less afterwards.

### 3. Play people

It reads people too. In the 14 games by you and your friend that we had recorded by then, it gave the tickets a person
really held 15 times the chance that a blind guess would. Since then it has won both games your friend played against
it, 122–107 and 118–105. The review now shows what it thought you held, move by move.

Play slowly, and expect it to go for your gaps. If you win eight games of ten, it isn't there yet. If you
win two or fewer, it's probably better than you.

### 4. Build the map into the network

Ours reads the board as one long list of numbers. DeepTTR's reads each route, city and ticket as a thing of its own, and
knows which of them touch. It is also 17 times larger.

That costs far more computing for each move. Even the smallest useful version would get through only about half as many
games a night on this laptop. On a rented GPU I'd estimate $50 for one try and $150 to $200 in all, and it could be three
times that. So I'd first see how far another night or two take us.

## What I'd leave for later

| Idea | Why it can wait |
|---|---|
| A bolder look-ahead | It failed its match today. It gets in DeepTTR's way more, but pays for half of that with its own points |
| One rule for all routes, beside what it knows about each | Practice clearly knows which way to push it, towards blocking. But one step that way won only 0.6 more games in 100, and it would cost a fifth of a night's games |
| Looking ahead earlier, or for three times as long | Both were to follow if the bolder rule passed. With today's rule, looking from the first move on brought nothing |
| Starting some practice games in the middle | By our measurements it helps only towards the end of a night. Worth a trial after the next one |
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

1. May the laptop train again tonight, and from when?
2. May we rent machines for the matches, for at most $40 in all?
3. Would you play about ten games against the new agent, at your own pace?
4. Who should it have to beat? You, a top-ranked online player, several of them?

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

The six networks behind the main rating are in `runs/ladder` of the main checkout, also outside git.

All three nights' networks, everyone's games, the matches against DeepTTR and a copy of October's runs are in
one git-ignored folder: `runs/` in the worktree `.claude/worktrees/eager-driscoll-1a583f`. The second night's
training run is in `runs/` of the worktree `guess-tickets-f1ac33`, and the third night's in `bigger-hands-d21fb5`. The
search for what holds it back, today's trial and the script that starts the next night are in `strongest-bot-13a6ed`.
Cleaning up any of these worktrees would delete what's in it. I'd move them all into `runs/` in the main checkout.
