# What to try next, and why

*Updated 2026-12-31, after the second night and our first games against another program. Still a proposal
to argue with. Once we agree, PLAN.md §14.3 changes to match. The history and evidence are in
[lab_notebook.md](lab_notebook.md).*

## The short version

Last night worked. The agent now works out your tickets from your track, and a second night of training
made its network stronger. Together they beat yesterday's look-ahead agent 74% of the time.

Then we played DeepTTR, a rival program from November. Its network beats ours 61.5% of the time. Our full
agent, looking ahead, beats that same network 59% of the time. Most of that gain comes from guessing its tickets:
without the guess it wins 43%.

DeepTTR can look ahead too. When it does, on its smaller network, ours still won 59 of 100 games. That's probably a real
lead, but luck could explain it. Against its large network I'd expect about an even match, so what tonight's training
adds could decide who is ahead.

The gap between the networks is tickets. DeepTTR takes bigger ones and finishes them, much as you do. Ours
nearly always holds two cheap ones. It has only ever played against itself, so it never practised anything
else.

1. **Make it practise bigger hands.** In part of tonight's training games it would be dealt its tickets at
   random.
2. **Play the new agent.** Your games are still the test that counts.
3. **Play DeepTTR at its best,** its large network looking ahead. That's the match that tells us which program is
   better.
4. **Teach the network what look-ahead finds.** Then it plays those moves by itself, at once and all game long.
5. **If all that isn't enough, build the map into the network.** That needs a rented GPU.

## Where we stand

| It wins against | The first night's network | The second night's | The new agent |
|---|---|---|---|
| H6, our best scripted bot | 86% | 88% | 94% |
| DeepTTR, not looking ahead | 29.5% | 38.5% | 59.2% |
| DeepTTR's smaller network, looking ahead | not played | not played | 59% |

The new agent is the second night's network, looking ahead and guessing tickets.

| Average per game | Our new network | DeepTTR | You, against H6 |
|---|---|---|---|
| Points from routes | 89 | 78 | 86 |
| Points from tickets | +14 | +33 | +34 |
| Tickets finished | 1.5 | 2.9 | 2.8 |

**DeepTTR plays tickets the way you do.** It finishes nearly all it takes, and in over half its games it
draws more around turn 51.

**Looking ahead hides our gap rather than closing it.** The new agent plays its own tickets no better. It
gets in the way of DeepTTR's about twice as often, which costs DeepTTR about 9 points a game.

## Why DeepTTR's network beats ours

I swapped one kind of decision at a time, on the same 250 deals:

| Our new network against | We win |
|---|---|
| DeepTTR as it is | 37% |
| DeepTTR, never drawing tickets after the opening | 40% |
| DeepTTR, with our network choosing its tickets | 47% |
| DeepTTR, while it also chooses *our* tickets | 30% |

- **Its choice of tickets is most of its edge,** and mostly the choice at the opening. Offered the same
  three tickets, ours usually takes the cheaper hand when the two disagree.
- **Better tickets alone make ours worse.** With DeepTTR's choices it finishes two in three, where DeepTTR
  finishes nearly nine in ten. So its taste for cheap tickets makes sense, given what it can finish.

## The steps

### 1. Make it practise bigger hands

In part of its games its opening tickets would be picked at random, and now and then it would have to draw
more late on. It learns to finish what it's given, and then which tickets are worth taking.

Three checks tell us quickly whether it works, and each takes minutes:

| | Today | DeepTTR |
|---|---|---|
| Share of tickets it finishes, when DeepTTR chooses them | 66% | 89% |
| Share it finishes when it has to keep all three opening tickets | 56% | |
| Its network's wins against DeepTTR's, over 1,000 games | 38.5% | |

**I'd keep DeepTTR as a test and never train against it.** Training on a copy of it might close the gap
faster. But it's the only outside test we have, and beating it would prove less afterwards.

**The same run could teach it to guess your tickets.** Today only look-ahead guesses, and only from 30 trains on.
The network itself is never asked what you hold. It could be, at every position, as an extra task in training,
which costs next to nothing. DeepTTR's network does this, but I haven't found a clean measurement of what it
brings. It belongs with the bigger hands: while both sides always hold two cheap tickets, there is little to guess.

**The catch:** the agent may get worse before it gets better, as it did on the first night. It's one run, so
luck will play a part. And with two changes at once we couldn't say which one helped.

### 2. Play the new agent

It reads people too. In the 14 recorded games by you and your friend, it gave the tickets a person really
held 15 times the chance that a blind guess would. It also blocks more than before.

Play slowly, and expect it to go for your gaps. If you win eight games of ten, it isn't there yet. If you
win two or fewer, it's probably better than you.

### 3. Play DeepTTR at its best

We've had the smaller version of this match, against DeepTTR's small network. On the same 50 deals ours won 49% with
nobody looking ahead, 75% when only ours did, and 59% when both did. So look-ahead helps DeepTTR a lot too.

Its large network is stronger. Going by how each of its networks does against ours, I'd expect about an even match.

A look takes that network about 10 seconds on this laptop, so 100 games would need about 14 hours. A close match
needs far more: showing that a 55% win rate is better than even takes about 600 games. So I'd wait for the next
agent, then price a rented GPU and ask you.

### 4. Teach the network what look-ahead finds

Look-ahead wins us 22 more games in 100 against DeepTTR's network, but it has to find the same ideas again in every
game. It never touches training, because looking at every late move would leave us about a thousand times
fewer games.

A teacher is cheaper. Look-ahead checks a small share of the training moves, and where it finds a clearly better
one, the network learns that move. DeepTTR did this. In the two phases where it began, its rating rose from 990 to
1226, though those phases also brought new opponents and 5 million more games. A Hanabi program that copied its
look-ahead kept about a quarter of the gain. So I'd expect part of it, and look-ahead would still add to the
stronger network.

It has to be built first. A look also needs to get cheaper: two thirds of its time goes into asking the network
about 22,000 positions, and 85% of what the network reads there is zeros that could be skipped.

### 5. Build the map into the network

Ours reads the board as one long list of numbers. DeepTTR's reads each route, city and ticket as a thing
of its own, and knows which of them touch. It is also 17 times larger. If practice stalls, this is what
I'd try next. It's too slow to train here, so I'd price a rented GPU first and ask you.

## What I'd leave for later

| Idea | Why it can wait |
|---|---|
| A mix of training opponents (the style league, Phase 6.1) | DeepTTR trained that way, so it's worth trying if practice alone isn't enough |
| Guessing your cards as well as your tickets | It's the next most useful guess, and the ticket guess has paid off: 16 more wins in 100 against DeepTTR. I'd still close the ticket gap first |
| Deleting half of the ticket guess | One half reads only our own network and helps against nobody else. It's worth keeping only if the network is to learn from look-ahead |
| Looking ahead from the first move | It won 59.8% against DeepTTR's network, and starting at 30 trains won 59.2% on the same deals. No gain we can see, for far more computing |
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

1. What should tonight's training include: bigger hands, guessing your tickets as well, or lessons from look-ahead?
2. Would you play about ten games against the new agent, at your own pace?
3. Who should it have to beat? You, a top-ranked online player, several of them?

## To start the games again

Run these from this worktree. Yours, at http://localhost:8000, with the new agent first in the list:

```bash
uv run ttr serve --agents look:runs/champions/self-play-second-night.pt,ppo:runs/champions/self-play-second-night.pt,h6,h5,h3
```

Your friend's, at http://localhost:8001, with only the first night's agent and a separate record of games:

```bash
uv run ttr serve --port 8001 --db runs/play-friends.db --agents ppo:runs/champions/self-play-night.pt
```

Both can be reached only from this laptop. Adding `--host 0.0.0.0` opens one to everyone on the same
Wi-Fi, with no password.

## Keep these files safe

Both nights' networks, everyone's games, the matches against DeepTTR and a copy of October's runs are all in
one git-ignored folder: `runs/` in the worktree `.claude/worktrees/eager-driscoll-1a583f`. The second night's
training run is in `runs/` of the worktree `guess-tickets-f1ac33`. Cleaning up either worktree would delete
what's in it. I'd move both into `runs/` in the main checkout.
