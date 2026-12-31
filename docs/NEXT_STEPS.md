# What to try next, and why

*Updated 2026-12-31, while steps 2 and 3 were running overnight. Still a proposal to argue with. Once we agree,
PLAN.md §14.3 changes to match. The history and evidence are in [lab_notebook.md](lab_notebook.md).*

## The short version

You and the night's agent have won one game each, and your friend lost two of three to it. Five games
can't say who is better, but yours showed a weak spot: it can leave a gap in its own track for turns
on end, and it rarely blocks yours.

The same agent can now look ahead. Late in the game it plays every legal move out many times on
guesses at what it can't see, then picks. That version beats the plain agent about two games in
three, with no new training, and you can play it now.

So search moves from last to first:

1. **Play the look-ahead agent.** It's built, and your games are the real test.
2. **Teach it to guess your tickets.** Today it imagines random ones, and that misleads it badly.
3. **Train on from the night's agent.** Started on December 31, after the guessing test.
4. **Play DeepTTR.** It's a rival program we didn't know about, and the best outside test there is.

## Where we stand

| Average per game against H6 | You (9 games) | October's best | The night's agent |
|---|---|---|---|
| Points from routes | 86 | 89 | 94 |
| Points from tickets | +34 | −23 | +7 |
| Tickets finished | 2.8 | 0.01 | 1.2 |
| Wins | 8 of 9 | 71% | 88% |
| Points ahead at the end | 42 | 17 | 34 |

Against H6, you and the agent look about level. Against each other, so far you are:

| Your two games | You | The agent | | You | The agent |
|---|---|---|---|---|---|
| Points from routes | 83 | 93 | | 70 | 88 |
| Points from tickets | +36 | −4 | | +24 | +2 |
| Longest route | 10 | 0 | | 0 | 10 |
| **Total** | **129** | 89 | | 94 | **100** |

It builds better-paying routes. You finish your tickets: five of five, to its two of four.

**Your friend's three games look the same.** They lost 92 to 97 and 91 to 108, then won 118 to 67. They
finished nine of ten tickets, to its two of six. The first game was theirs until the last turn, when
they drew tickets and had to keep one they couldn't finish. Drawing cards wins it 102 to 97.

PLAN.md's finish line for this phase has four parts:

| To finish Phase 6 | The night's agent | |
|---|---|---|
| A copy of it, trained only to beat it, wins 55% at most | 49%, the best of four copies | Yes, but the test is too easy |
| Rates 2050 or more against the scripted bots | 2143 | Yes |
| Wins 55% or more against every October agent | 95% or more | Yes |
| Finishes a ticket a game, and draws extra tickets in some games | 1.1 to 1.2; never draws | Half |

**The first test missed the weak spot.** The copies never found the moves that look-ahead finds, and
with those it loses two games in three. I'd add "look-ahead built from it wins 55% at most" to the
list.

**I would drop the half it misses.** Drawing tickets was on the list as a sign that an agent isn't
just rushing. This one finishes tickets, so the sign has done its job. When I made it draw late by
rule, as you do, it broke even at best.

## What your two games showed

**The second one turned on Salt Lake City.** From turn 52 the agent's track was in two halves, north
and south. By turn 60 one more claim, Helena to Salt Lake City, would join them, finish a ticket and
take the longest route. On turn 61 you held three locomotives and could have taken that route first.
I replayed that moment 600 times with the hidden cards dealt again:

| Your move on turn 61 | You win | If its tickets are guessed at random |
|---|---|---|
| Claim Helena to Salt Lake City | 89% | 96% |
| Claim Denver to Helena, which the agent would have done in your seat | 16% | 75% |
| Draw a ticket, as you did | 9% | 54% |

With the cards as they really lay, the block wins the game 96 to 76.

**I first gave you the wrong odds.** I told you 94%, 75% and 52%, using the last column's method.
Random tickets rarely fit the track the agent has built, so it looked much worse off than it was. The
first column keeps the tickets it really held. You couldn't see those, but you could see the gap.

**Your reading of it was right for H6 and wrong for this agent.** You told me you were playing
quickly, watching how fast it ran out of trains, and took it to be laying the last ones for points.
H6 does play that way: once down to 8 trains, it joins two pieces of its track 4% of the time. This
agent does so 37% of the time. When it gets that low, the map is worth a look.

**The agent has the same blind spot.** In your seat it would never have made that block, and it left
its own gap open for ten turns. My guess is that self-play won't fix this by itself: against itself
it blocks only about once in two games, so a gap seldom gets punished.

## What the night showed

**A slow fade is my best guess for what kept the tickets.** We pay the agent a small bonus for
keeping its play varied. In ten-minute trials the bonus faded fast, and the agent dropped its
tickets and rushed. Over the night it started higher, faded for five hours, and the tickets stayed.

**What I don't know.** This is one run, so I can't prove what mattered or how much was luck. It was
still improving, slowly, when it stopped.

## The steps

### 1. Play the look-ahead agent

A separate session built it, and I checked it in real games through the server. In the lobby it's
called "PPO + look-ahead".

| | Games | It wins |
|---|---|---|
| Against the plain agent | 340 | 66% (62% to 70%) |
| Against H6 | 200 | 87%, where the plain agent wins 86% |

It looks once either side is down to 30 trains, and changes about one move a game. A look takes about
0.2 seconds, or 1 second at worst. Heavy work on the laptop slows it down: one move took 20 seconds
while I was testing with every core busy.

**The catch:** it plays best against itself, because then it knows exactly how its opponent will
reply. Against H6, which plays differently, I can't see a gain. You play differently too. That makes
your games the real test.

I'd save your next games for this version, and take your time over them. The map is bigger now and
your ticket cities stay lit, so it should be easier to watch what it's building. **What ten games can
say:** if you win eight or more, it isn't there yet. If you win two or fewer, it's probably better
than you. In between we'd need more.

### 2. Teach it to guess the other side's tickets

A person reads your track and guesses where you're heading. The agent doesn't. When it looks ahead, it
deals you tickets at random, and most don't fit your track. So it thinks it's winning when it isn't.

Take turn 53 of your first game. Your trains ran unbroken from Los Angeles to Miami and to Chicago,
and both your tickets were finished, worth 36 points. Look-ahead would have pictured you with tickets
like Montreal to Vancouver, losing 9 points on them, and given itself an 89% chance. You won by 40.

It's the same across many games:

| At 538 late positions, the side to move | Wins |
|---|---|
| In the games as they really ended | 50% |
| By its look-ahead, with random tickets | 83% |
| By the same look-ahead, told the real tickets | 54% |

In nearly half its looks, its first choice already seems to win more than 95% of the time. Then no
other move can look better, even when one is.

In my trial, the version told the real tickets won 85% of its games against the plain agent. The same
version without them won 58%. That's cheating, but it shows how much a good guess could be worth.

**This is how superhuman Stratego was built:** train by self-play, learn to guess what is hidden, then
look ahead on those guesses. Two tickets make only about 400 possible hands, so we can weigh every one
of them. There are three ways to do it, and the overnight session compares them:

| Way to guess | A hand is likely if | Catch |
|---|---|---|
| A rule | your track wastes few trains on the way to it | People detour |
| Bayes' rule | our own network, holding it, would have made your moves | You aren't our network |
| A small network | hands like it went with tracks like yours in self-play | It knows only the players it saw |

In Skat, where all three kinds were compared, any decent guess brought most of the gain. A taste of the
first: on turn 53 of your first game it puts your real pair 16th of 378.

**The catch:** nobody guesses perfectly, so the real gain will be smaller than the trial's.

### 3. Train on from the night's agent

I first proposed a new run with a new seed. A run of the same length would mostly buy back what we have,
so the overnight session continues from the night's agent, with three changes:

- **The part that judges positions sees everything,** your tickets and cards included, in training only.
  In DouDizhu that made plain PPO far stronger.
- **The bonus for varied play goes back up, then fades again,** so it tries moves it had given up on,
  such as blocks.
- **The version that plays is an average of recent ones,** which steadies it.

**The catch:** it still won't tell us how much of the first night was luck.

After that, the network could learn from look-ahead's choices instead of only from its own. That is
how it might learn to block. DeepTTR improved a lot while doing this, though other things changed too.

### 4. Play DeepTTR

It plays the full US map, its code and weights are public, and it calls itself superhuman. Beating it
would be the first evidence that ours is the best Ticket to Ride program. It wouldn't replace games
against strong people. It needs a download of about 116 MB from a little-known project, so I'd read its
code before running any of it.

## What I'd leave for later

| Idea | Why it can wait |
|---|---|
| The style league (Phase 6.1) | It was meant to bring tickets and make agents hard to beat. Self-play brought the tickets, and look-ahead goes at the weak spots more directly |
| Starting from a copy of H6 | It was the fallback if self-play never found tickets |
| Memory of past moves | Worth trying once longer training stops helping |
| Bigger network | October's was worse in the same time. Worth another look if step 2 shows a ceiling |
| More players, other maps | The same recipe should run there. First make sure of this one |

## What should count as superhuman

- **Beat strong people, not bots.** Partway through the night the agent rated 1985, no higher than
  October's best, while beating them 95% of the time. Ratings against the scripted bots stopped
  measuring strength some time ago.
- **Beat people who are trying.** Your two games were quick ones, so they say even less than two
  careful games would. The games that count should be played slowly.
- **Fix the number of games in advance.** To show it's better than even, we'd need about 170
  games if it truly wins 60%, about 40 at 70%, and about 20 at 80%. (That allows a 5% risk of
  a false claim and a 20% risk of missing a real edge.)

## Questions for you

1. Would you play about ten games against the look-ahead version, at your own pace?
2. May I download DeepTTR and play our agents against it?
3. Are you happy to drop "draws extra tickets" from the finish line?
4. Who should it have to beat? You, a top-ranked online player, several of them?

## To start the games again

Run these from this worktree. Yours, at http://localhost:8000, with look-ahead first in the list:

```bash
uv run ttr serve --agents look:runs/champions/self-play-night.pt,ppo:runs/champions/self-play-night.pt,h6,h5,h3
```

Your friend's, at http://localhost:8001, with only the trained agent and a separate record of games:

```bash
uv run ttr serve --port 8001 --db runs/play-friends.db --agents ppo:runs/champions/self-play-night.pt
```

Both can be reached only from this laptop. Adding `--host 0.0.0.0` opens one to everyone on the same
Wi-Fi, with no password.

## Keep these files safe

The night's agent, your games against it, your friend's games, look-ahead's test games, a copy of
October's runs and a copy of your nine games against H6 are all in one git-ignored folder: `runs/`
in the worktree `.claude/worktrees/eager-driscoll-1a583f`. Cleaning up that worktree would delete
them. I'd move them into `runs/` in the main checkout.
