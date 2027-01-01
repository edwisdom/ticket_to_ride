# Worklog

Reverse-chronological log of what was actually done, and why. Append an entry per work
session. Decisions that deviate from [PLAN.md](PLAN.md) belong here, with the reason.

---

## 2027-01-01 — The main rating comes from a fixed ladder of networks

`eval/ladder.py` and `ttr rate` rate an agent on USA with two players against six fixed networks. The panel
(`ttr panel`, H3, H5, H6) stays as a check that nothing broke and for other maps.

- **The scale.** One Bradley-Terry fit over 6,000 games for each pair of the six, and their matches against DeepTTR
  (500 to 3,000 games each). DeepTTR's large network, not looking ahead, is 2200. The six: 1663, 1889, 1987 (the first
  night at 0.66, 1.03 and 1.39 billion decisions), 2036, 2112 and 2155 (the three nights), each ± 10 or less.
- **They are fixed.** A newcomer's rating is the only thing fitted, so nobody moves the scale. Each file is checked by its
  hash. When an agent beats the top rung nine times in ten, add a stronger one, rated on this same scale.
- **Training.** With `ladder=<folder>` each check also logs `eval/rating`, and that picks `best.pt`.
- **The files** are in `runs/ladder` of the main checkout; worktrees find them there.
- **The scripted bots on it:** H6 1706, H4 1678, H5 1670, H3 1630, H2 1441, the October rusher 1456. Rated by each network
  on its own they move by about 100 to 180 points. H1 and H0 win too rarely to rate.
- **Agents that look ahead** are rated from DeepTTR's matches only: 2261 and 2317. On the ladder the third night's full
  agent gets about 2490 (432 games), because its guess reads our own networks best.

The scripts of the first fit are in `runs/2027-01-01-ratings` of the worktree `eager-driscoll-1a583f` (not in git).

---

## 2027-01-01 — The next night's recipe passes its trial, and a rule that all routes share doesn't pay yet

The new way of learning that the entry below proposes was tried against the old one. It is a little stronger for the
same time, also against DeepTTR, so the next night should use it. `night/start.py` starts that night with one command. A
match showed that a better network is worth at least as much in the full agent as it is alone. The small rule that all
routes share was measured: self-play knows which way to push it, but a step that way wins next to nothing. Scripts and
results are in `runs/2027-01-01-what-next/` of the worktree `strongest-bot-13a6ed` (not in git).

### The trial

`policy_lambda` is new: the policy can judge its moves by less of what follows, while the values learn as before. Every
run started from the third night's checkpoint at 0.83 billion decisions, with the rest of that night's schedule squeezed
into 35 minutes, on an otherwise idle laptop. "One pass" means that a batch of games is learned from once, not twice.
The marks for passing were written down first. The first two recipes ended within 1 in 100 of each other, so both ran
again with another seed.

| | decisions | wins in 100 against the start | against the old recipe's two runs | alone against DeepTTR's large network | of the third night's road |
| --- | --- | --- | --- | --- | --- |
| the third night's recipe | 165 million | 51.3 | | 40.8 | 42% |
| the same, another seed | 164 million | 51.2 | | 37.5 | 42% |
| one pass, lambda 0.9 | 268 million | 51.4 | 50.5 and 50.6 | 41.9 | 45% |
| the same, another seed | 269 million | 51.5 | 50.4 and 50.5 | 43.2 | 49% |
| one pass, lambda 0.8 | 271 million | 51.2 | 50.4 | 42.5 | 51% |

Margins: ± 0.4 between our own networks (40,000 games a pair), ± 3 against DeepTTR (1,000 games each on the same deals,
where the start won 38.9), ± 1 on the road.

- **One pass with lambda 0.9 passes.** It is ahead in all four pairs, by 0.5 in 100. Its mark was to be no more than 0.5
  behind. Two runs of the same recipe differ by 0.2 and 0.3.
- **It doesn't only beat its own kind.** With both runs of each recipe together, it wins 42.6 ± 2.4 in 100 against
  DeepTTR and the old recipe 39.1 ± 2.3: 3.4 ± 2.5 more.
- **It makes 1.6 times as many decisions,** 128,000 a second instead of 78,000. Its values foresee the results as well as
  before: explained variance 0.788 and 0.791 at the end, against 0.781 and 0.782.
- **It gets further along the third night's road.** That night went on from the same checkpoint for seven hours and won
  56.0 ± 0.4 in 100 against it in the end. `trials/road.py` asks how much of that change in play a run made in its 35
  minutes. I thought of this after the first matches, so it supports the choice but didn't make it. Play changes sooner
  than strength: in games, all runs gained only 1.2 to 1.5 of those 6.
- **Lambda 0.8 had to be 1 in 100 ahead of 0.9 and wasn't** (49.8 ± 0.4 against it). It got furthest along the road, but
  with one seed only. It can wait for another trial.

What nine hours of it bring, 35 minutes can't say.

### Starting the night

`.venv/bin/python runs/2027-01-01-what-next/night/start.py once-0.9 until=07:00`, from that worktree, trains from the
third night's `learner` weights. The random hands are kept, and 2,048 games are played as a check every 100 million
decisions. It watches the first minute and prints the speed and how to look at it or stop it. `keeper.py` outlives the
app, goes on from the last checkpoint if training dies or hangs, and stops it at the given time. `look.py` shows the
night beside the third one at the same point, with four alarms.

It was tried for eight minutes: 127,000 decisions a second, explained variance 0.785 to 0.794. Training was killed once
on purpose and went on by itself, and everything had stopped before the given time.

### A better network is worth as much in the full agent

The full agent is the network plus look-ahead from 30 trains on. How much of a network's gain is left in it? Three
versions played DeepTTR's large network on the same 1,000 deals, each from both sides.

| 2,000 games each | wins in 100 | behind today's agent |
| --- | --- | --- |
| today's agent: the third night's network throughout | 66.4 ± 2.0 | |
| the second night's network for its own moves, the third's in the playouts | 60.0 ± 2.1 | 6.4 ± 2.7 |
| the second night's network throughout | 58.1 ± 2.1 | 8.3 ± 2.7 |

- **Nothing gets lost.** When both play alone, the third night's network wins 4.5 ± 3.9 more in 100 against DeepTTR than
  the second's. In the full agent it wins 8.3 ± 2.7 more. So training still makes the full agent stronger.
- **About three quarters come from the agent's own moves.** Better playouts add 1.9 ± 2.3.

### A rule that all routes share doesn't pay yet

Our network has weights of its own for each of the 100 routes, so it learns route by route what a claim is worth. The
rule proposed below would stand beside it and be the same for all routes. It reads exact facts about a route, such as
its points, what it saves on our tickets and how far it sends the other side round. Our network says how much each fact
counts right now.

Is there anything left for self-play to teach it? Like the signal in the entry below, this was measured on 11.7 million
decisions, and nothing learned from them (`rule_push.py`). How far an update gets for the same luck, where our network's
own weights are 1:

| | a third of the way, lambda 0.9 | at the end, lambda 0.9 | at the end, lambda 0.8 |
| --- | --- | --- | --- |
| the rule on the facts themselves | 2.0 ± 0.4 | 5.0 ± 2.0 | 3.1 ± 0.6 |
| on 32 numbers made from them | 1.8 ± 0.4 | 4.7 ± 1.7 | 2.9 ± 0.6 |
| on 32 numbers made from another route's facts | 0.6 ± 0.1 | 1.2 ± 0.7 | 0.8 ± 0.2 |
| on 32 numbers without any facts | 0.6 ± 0.1 | 1.2 ± 0.5 | 1.0 ± 0.2 |

- **So self-play knows which way to push it, and that is towards blocking.** The strongest push is for routes that join
  two pieces of the other side's track and for those that send its likely tickets the long way round.
- **But the first step that way is worth next to nothing.** `rule_step.py` gives the third night's network the rule with
  one step along the measured push and lets it play, without any training. The best length wins 50.6 ± 0.4 in 100 against
  the network without it, twice that length 50.3 and five times 47.0. Two single batches' luck, as steps of twice that
  length, win 50.0 and 48.6 ± 0.5.
- **It would cost a fifth of a night's decisions:** 1.9 µs on top of 7.7 for each (`rule_time.py`).
- By the mark set before measuring it was worth a trial, because that mark only asked how steep the hill is. How high it
  is, a played step shows, and that takes two minutes. Next time that comes first.
- It was built, reviewed and taken out again (`da699a9`, `c181d02`, out with `00a9925`), because code that nobody trains
  only costs. Lessons had taught a similar scorer the same blocking: it won 57.6 ± 1.2% against the network without it,
  but only +1.0 ± 6.2 in 100 against DeepTTR's large network.

Two things to know for a later try. A weight's usual push must be measured without the bonus for variety at full weight,
or that bonus drowns it. The first two measurements got that wrong; the table is from new ones. And the chip adds up
this rule correctly, also out of 2.7 GB of stored observations (`chipcheck/`).

### Checks

All Python tests, `ruff` and `ty` pass. The test of `policy_lambda` checks that the policy's judgement changes, that the
values learn exactly as before, and that the setting left alone changes nothing. Row 4's match was counted again from
its game files. A sub-agent reviewed the code of both settings, and another tried to refute the measurement of the rule:
it found the mistake with the bonus and proposed to play the step.

After the merge, the session that started this one counted both matches again from the game files and got the same
numbers. It also played the four pairs on 10,000 fresh deals each: 50.5, 51.0, 50.5 and 50.7 in 100 for the new recipe
(± 0.6 each). In points, the lead against DeepTTR is 0.9 ± 1.2 a game. Across these games a point is worth about 1.6
wins in 100, so the points speak for half the lead that the wins do.

---

## 2027-01-01 — The bolder look doesn't pass, and what a batch of training teaches

The match that was to decide about `lookahead.BOLD` is played: the rule stays off. While it ran, two questions were
worked out without building anything: what the next night should train, and how small a network built on the map could
be. All scripts and results are in `runs/2027-01-01-what-next/` of the worktree `strongest-bot-13a6ed` (not in git).

### The bolder look stays off

Both rules looked ahead with the third night's network, in both seats of the playouts, against DeepTTR's large network
on the same 1,000 new deals, each from both sides. To pass, BOLD had to win at least 2.5 more in 100, clear of the
margin.

| 2,000 games each | BOLD | today's rule | difference |
| --- | --- | --- | --- |
| wins in 100 | 67.7 ± 1.9 | 66.4 ± 2.0 | **+1.3 ± 2.4** |
| points ahead at the end | 9.7 | 8.0 | +1.7 ± 1.2 |
| DeepTTR's points from tickets | 20.9 | 24.2 | −3.3 ± 1.0 |
| our points from tickets | 16.6 | 17.6 | −1.1 ± 0.5 |
| our points from routes | 86.9 | 87.7 | −0.8 ± 0.3 |

- **It gets in DeepTTR's way more, and pays for about half of that with its own points.** The first half of the match
  gave +1.0 and the second +1.7, so neither was a fluke. It also takes 1.7 times as long.
- **The bot's own forecasts promised about 10 wins more.** They have now been far too rosy twice. They can say what is
  worth a match, not what a change will bring.
- The match against H6 was not needed. Looking from 42 trains on and three times as many playouts were to follow only if
  the rule passed.
- **Today's agent wins 66.4 ± 2.0** with the third night's network. That confirms the morning's 65.6 on 250 deals.

### What one batch of training tells the network

To find out how much a batch teaches at all, the third night's learner played itself for 11.7 million decisions, in 180
batches as large as training's (65,000), without learning. What the batches agree on is signal; the rest is luck. The
part that only holds the bonus for variety in balance is taken out (`signal_gpu.py`, `signal_read.py`). The same was done
with the checkpoint at 0.83 billion decisions, a third of the way into that night.

| | a third of the way | at the end |
| --- | --- | --- |
| signal in a batch's push on the network (squared) | 2.7 ± 0.9% | 0.9 ± 0.4% |
| share of it from moves with more than 40 trains left, which are 62% of all | 45 ± 8% | 11 ± 7% |
| bonus for variety that the push would balance (in use: 0.014 and 0.005) | 0.015 ± 0.001 | 0.005 ± 0.001 |

How far an update gets for the same amount of luck, where the third night's recipe is 1:

| | a third of the way | at the end |
| --- | --- | --- |
| lambda 0.9 instead of 0.95 | 1.31 ± 0.08 | 1.43 ± 0.14 |
| lambda 0.8 | 1.80 ± 0.23 | 2.16 ± 0.41 |
| lambda 0.5 | 2.6 ± 0.5 | 3.6 ± 1.0 |
| lambda 1 | 0.65 ± 0.08 | 0.56 ± 0.13 |
| half the tables start with 40 trains left | 0.96 ± 0.08 | 1.28 ± 0.06 |

- **Training judges moves by too much of what follows.** That is what `gae_lambda` sets. It has been 0.95 since the
  start, and nobody had tested it. The critic sees both hands, so its verdict soon after a move is good. What comes later
  is mostly cards the move had nothing to do with.
- **The price is trusting the critic's mistakes.** With 0.8 the push agrees with that of the real results to 0.90 ± 0.08
  a third of the way and 0.79 ± 0.20 at the end, where 1 is full agreement. With 0.9 it is 0.96 ± 0.05 and 0.90 ± 0.12.
  Before 30 trains, 0.8 undervalues a claim on the ticket plan against a blind draw by 0.35 wins in 100, and 0.9 by 0.1
  (`lambda_bias.py`, 5 million decisions).
- **With a lower lambda the bonus for variety must go up,** or it counts for less: 1.3 times at 0.9 and 1.75 times at
  0.8.
- **Starting tables in mid-game helps only at the end of a night.** Most of what the third night gained does come late:
  if the two networks differ only until a side has 40 trains, the third beats the second 51.0 ± 0.6 to 49.0 (16,000
  games), until 20 trains 54.5 ± 0.9, and to the end 57.8 ± 0.9.
- **Learning only from the moves with the largest surprises,** as two recent papers do, would cost us more than it
  saves. The top half keeps 79% of the signal and the top quarter 54%, and both teach the value network that sure things
  are open (`signal_rows.py`).

This measures pushes, not wins. Nobody has trained with a lower lambda here yet.

### What the next night should change

Nothing in what it practises, three things in how it learns. A trial of two hours should come first.

1. **Lambda 0.9 for the policy only,** or 0.8 if the trial is clearly for it. The value keeps learning with 0.95. That is
   a new setting, four lines and a test.
2. **One pass over each batch instead of two** (`epochs`), at a higher learning rate (1.6e-4 falling to 4e-5). The second
   pass sees the same luck again and takes 3.9 of the 12.6 µs a decision. That makes about 3.5 billion decisions a night,
   not 2.4 (estimate). Every run so far made two passes.
3. **A bonus for variety that starts at half the third night's level.**

Lessons from look-ahead stay out: in the full agent they showed no gain.

### How small a network built on the map could be

The bare sketch (32 numbers a route, two rounds of messages between routes and cities) has fewer multiplications than
our network, yet takes 5.7 times as long to choose and 8.9 times as long to learn. Over 90% of that is moving memory
(estimate). Our inputs already hold exact distances along the map, so the rounds can go. Without them about 234,000
weights would do. After an hour of copying the third night's network it would make 40 to 65% of a plain night's decisions
(estimate).

Cheaper is one small rule for all 100 routes *beside* our network: 36,640 new weights that start at zero, so there is
nothing to copy. It should cost about a fifth of a night's decisions (estimate, not timed). Ten minutes on the graphics
chip, without training, can show first whether its weights get more signal than that costs.

### A trap: wrong gradients on this laptop's graphics chip

PyTorch up to 2.13 gets some matrix products wrong on M1 and M2 chips, without a word, when they add up more than 32,768
rows ([report](https://github.com/pytorch/pytorch/issues/193487)). We have 2.13. Each size was tried 20 times with the
chip's memory full of old numbers (`chip_stress.py`):

| | right every time | wrong every time |
| --- | --- | --- |
| rows added up, in a plain product | 32,768, 40,000, 51,200 and 65,536 | 32,769, 33,000 and 70,000 |
| positions × 100 routes, in a rule shared by the routes | 320, 400, 512 and 1,024 | 328 and 700 |

How wrong depends on what lies in memory: off by 9% of the largest entry at best, by millions of times at worst.
`PYTORCH_MPS_PREFER_METAL=1` didn't cure the gradient at 328. Training adds up about 8,200 rows a step and lessons 51,200
(`lesson_rows` 512), so nothing trained so far is affected. **Anyone who changes `lesson_rows`, or trains a rule shared
by routes, must first compare a gradient with the processor's.**

### Checks

No code changed, apart from a comment at `lesson_rows`. The signal at the third night's end was also measured on the
processor alone, with two other sets of 2.6 million decisions, and agrees within the margins.

---

## 2027-01-01 — A bolder look-ahead, and lessons about routes

Edwin asked what holds the bot back most, and for the best idea to be built. Two things are built, both off by default:
a bolder rule for look-ahead, and lessons that teach the network late claims it never tries. The report with the ranking
and the tests to run next is `runs/2027-01-01-what-next/report.md` in the worktree `strongest-bot-13a6ed` (not in git).

### Where the games with DeepTTR are lost

Found in the 250 deals that our versions have all played against DeepTTR's large network (our own last turn: in 500).
The rows overlap, so they don't add up.

| games lost in 100 | our network alone | the full agent |
| --- | --- | --- |
| which route to claim, once a side is down to 30 trains | 22 ± 4 | 6 ± 5, by not knowing the tickets |
| dearer tickets, which DeepTTR chooses and finishes | 10 ± 5 | not measured |
| moves before 30 trains, as far as today's look-ahead can tell | 3 ± 2, by its playouts | 1 ± 4 |
| our own last turn | 2 ± 1 | 0 |

**Training does not find the late claims by itself.** Of the 1,085 moves that look-ahead played instead of the network's
own in 500 games, six in ten had less than 1 chance in 100,000 of being tried. After 1.87 billion more decisions the
third night's network gives them no more: 64% of them have less than that, where it was 62%.

### A bolder look (`lookahead.BOLD`)

Look-ahead leaves the network's move only for 5 wins in 100 more and 2.5 standard errors. That was set on 30 December,
when it still dealt the other side random tickets and its playouts promised 83 wins in 100 where games gave 50. Since it
guesses the tickets they promise 57, and nobody had set the rule again. On 100 redeals one standard error is 5 wins in
100, so in truth a move had to look 12 better.

BOLD spends as many playouts on telling the best moves apart: after the same screening the best ten get 20 redeals, the
best five of those 40 more and the best two 60 more. Then it plays whichever won most. On 175 late positions out of 86
games with DeepTTR, each rule judged by redeals that it had not used itself:

| rule | playouts a look | changes the move | wins gained in 100 looks |
| --- | --- | --- | --- |
| today's | 1,180 | 18% | 3.1 ± 1.2 |
| today's, and the best simply wins | 1,180 | 59% | +1.1 ± 0.4 on that |
| **BOLD** | 1,170 | 62% | **+1.4 ± 0.4** |
| BOLD with half the playouts | 590 | 55% | +0.9 ± 0.3 |
| BOLD with nearly three times as many | 3,080 | 66% | +1.8 ± 0.6 |

These are the bot's own forecasts, and they flatter: by them today's rule should gain 42 games in 100, and matches say
22.

**It could start earlier.** Looking from the first move won no more games than looking from 30 trains (59.8 and 59.2%).
But today's rule hardly changes an early move, so that could not have shown much. The same forecasts by stage:

| trains of the side with fewest | our decisions in a game | today's rule | BOLD |
| --- | --- | --- | --- |
| 45–43 | 32 | 0.0 ± 0.1 | 0.4 ± 0.7 |
| 42–37 | 4 | 0.5 ± 0.7 | 1.1 ± 1.0 |
| 36–31 | 3 | 1.4 ± 1.4 | 3.0 ± 1.8 |
| 30–0 | 14 | 3.1 ± 1.2 | 4.5 ± 1.3 |

(Wins gained in 100 looks. 127, 81, 62 and 175 positions.) Starting at 42 trains takes 2.4 times the playing out of
starting at 30; starting at the first move 14 times.

**It also trusts our own network less about strangers.** The guess at the tickets mixes two answers: what our network
makes of the other side's play ("with this hand, would I have done that?"), and what a small network knows of anyone who
lays track for tickets. Our network's answer counts for as much as it explains the play, against a stranger whose every
claim has a chance of e^-4. DeepTTR plays enough like our network to be half taken for it: a third of the guess came
from our network, and was worse than nothing. With e^-3 that is gone, and our own network is still known when it plays.
At late decisions, the chance that the guess gives to the hand really held (geometric mean):

| the other side | decisions | asking both, e^-4 (today) | asking both, e^-3 (BOLD) | the small network alone |
| --- | --- | --- | --- | --- |
| DeepTTR's large network | 300 | 1 in 174 | **1 in 128** | 1 in 118 |
| our own network | 200 | 1 in 4.3 | 1 in 4.4 | 1 in 40 |
| people | 120 | 1 in 19 | 1 in 18 | 1 in 18 |
| H6 | 150 | 1 in 106 | 1 in 106 | 1 in 106 |

Dealt evenly it is 1 in 1,420 against DeepTTR. e^-3 was chosen by our own network's claims, nine in ten of which average
more than e^-2.3 a game, not by DeepTTR's.

**In games it has hardly been tried.** Before it had its new guess, BOLD won 65 of 100 games against DeepTTR's large
network, and today's rule 64 on the same deals. That difference, +1 ± 11, says nothing yet. The test that decides is
fixed in the report: 2,000 games each on new deals, about 3 hours on a free laptop.

### What training can do now

- **The observation is version 4.** After everything it had comes `claims`, a row for each route with what claiming it
  would change: the trains it saves on my tickets, the points it finishes or gives up, how far round the other side
  would have to go for the tickets it may hold, the points that puts out of its reach, and whether it touches or joins
  its track (`crates/ttr-core/src/claims.rs`). It names no hidden ticket: it counts every ticket the seat does not hold
  itself, four times over by how much shorter its way has become. Networks from before read only what they know, and for
  them it isn't worked out.
- **`route_scorer`: one small network for every route** (`nets.RouteScorer`). Ours has weights of its own for each of
  the 100 routes, so it has to meet a situation on every one of them to learn what to do there. The scorer reads a
  route's row and the public state of play, and says two things: what to add to the network's liking of the route, and
  how much more that liking is to count. It starts at zero, so a network that gains one plays on as it did, and it
  speaks only from 30 trains on.
- **`lessons`: what moves led to that self-play never makes** (`rl/lessons.py`). In some of the positions its games
  reach, 13 moves each are played on to the end, by the same network in both seats and with the same luck to come. After
  each update the scorer takes one step towards the results, by least squares. Nothing else in the network learns from
  them, and the scorer learns from nothing else.

No night has been trained with these yet. The graphics chip was busy, so they have run only in small tests on the
processor.

### What the scorer is worth

Taught outside training, on 56,000 lessons from the champion's own self-play, and played on deals it had not met:

| | with the scorer | without, on the same deals |
| --- | --- | --- |
| our network against the same network without it, 4,000 games | 57.6 ± 1.2% | |
| against DeepTTR's small network, 500 games | 57.8 ± 4.1% | 44.2 ± 4.2% |
| against DeepTTR's large network, 300 games | 41.7 ± 5.1% | 40.7 ± 5.2% |

- **It gets in the other side's way.** The small network's tickets bring it 14.8 points a game instead of 31.1: it
  finishes 2.0 of them, not 2.7, and misses 0.8, not 0.4. Our own routes score 3.5 points less. An earlier form did the
  same (58.2 ± 4.2%).
- **Against the large network hardly any of the gain is left in wins:** +1.0 ± 6.2 in 100, where it is +13.6 ± 5.1
  against the small one. Its tickets do bring it 22.6 points a game instead of 32.3, and our average margin is −1.2
  points instead of −7.1 (+6.0 ± 3.4).
- **It learns other moves than look-ahead finds.** Of the moves that look-ahead changes in games with DeepTTR, the
  taught network makes 7% by itself.
- **Look-ahead sees nothing in its other moves.** By the playouts they are worth −0.6 ± 1.2 wins in 100 looks, and
  starting the look from the moves of two earlier forms was worth −1.2 ± 1.7 and −2.8 ± 1.7 wins in 100 games.
- **The playouts may be wrong about them.** From 425 late positions, played on with the real hands, DeepTTR's tickets
  bring it 19.5 points, because our network plays its seat: it draws no more tickets and misses more of those it has. In
  the real games from there they brought 34.0. (The third night's network makes 21.6 in that seat, the first night's
  16.4.) So only a match can tell what the full agent gains from the taught network. In a first 50 games against the
  large network, look-ahead that starts from the taught network's move won 31, as today's agent had on the same deals.
- **It does not make dear tickets pay.** With an earlier form in both seats, each side finished 1.4 tickets instead of
  1.6. So train it only together with `random_opening_keeps`.

### What did not work, and why

- **Teaching the whole network.** Outside training, from 20,000 lessons, it learned nothing that held for other
  positions. And when the first version in the trainer still sent the lessons through the whole network, 200 steps on
  them alone left one that won 37% against what it had been.
- **A scorer with one number.** When it could only add to the network's liking it won 46 to 55%, where two numbers won
  57%. The network knows things about a route that the facts don't tell.
- **Judging by lessons kept back.** Of two scorers with the same gain on them, one won 57% of its games and the other
  50%. Only games tell.
- **Letting it speak before 30 trains.** There are no lessons from there. It cost the first form 3.6 ± 1.8 games in 100,
  and the form that is built 0.7 ± 1.5.
- **Other players in the playouts.** With H5 and H6 in the other seat, look-ahead chose worse moves: −3.4 ± 2.9 wins in
  100 decisions (150 decisions against DeepTTR's small network).
- **Counting points instead of wins in the playouts.** 425 late positions were played on twice with the same move: by
  the playouts, and in our plain network's real games against DeepTTR. The wins of 32 playouts foretell how the real
  game ended better than their margins do, and the margins add nothing to the wins.
- **Asking the network that plays for the other side's tickets.** The output that `guess_coef` teaches is no help to
  look-ahead. At 498 late decisions against DeepTTR it gives the hand really held 1 chance in 400, where the small
  network of `ticket_net.py` gives 1 in 130, and the two together do no better than the small one alone. (Measured on
  the third night's network after 1.45 billion decisions.)
- **Fitting the small ticket guesser again.** On 20,000 games of the third night's network, with openings at random and
  with players who draw later and keep the tickets that suit their track, it knows DeepTTR no better (e^0.04 ± 0.05
  times the chance for the real hand), nor people (e^−0.10 ± 0.17). The present file stays.

### Also changed

- **A plain network could make the review fail.** `LearnedAgent.explain` ranked moves by their probability, which is 0
  for a legal move far enough down, so that move was missing and look-ahead's explanation of it stopped with an error.
  It ranks by logit now.
- **A new run keeps the scorer** of the checkpoint it starts from, without being asked to.

### Checks

- **407 Rust tests and the 8 sweeps, 328 Python tests,** ruff, `ty` and clippy. `claims.rs` is in the list for the
  mutation tests, but they have not been run on it.
- **Every game in the corpus went as before** (`gen-corpus --check --play-only`, all seven files); then it was signed
  for version 4 and checked whole.
- **With the options off nothing changes.** Four short training runs (against scripts, in the league, against a frozen
  network, with a population) end with the weights they ended with before, to the bit. Six older networks and the
  look-ahead agent keep their content addresses, and today's agent replays four of its games with DeepTTR move for move.

---

## 2027-01-01 — A third night, with hands the network would not pick

DeepTTR's network beats ours because it takes bigger tickets and finishes them
([lab_notebook.md](lab_notebook.md), "The rival that plays its tickets"). Ours has only ever met itself, with two cheap
tickets on nearly every side. Training now has two additions, both off by default.

**The third night trained with both. It made a better network, and by the rule set beforehand the new champion.** It wins
42.9% of its games against DeepTTR's network, where the second night's won 38.5%, and 57.2% against the second night's
own. It finishes more of the tickets it holds. It still never chooses a bigger hand, and its guess at the other side's
tickets is worse than the one look-ahead uses now.

### What the third night brought

2.4 billion decisions from 0:19 to 8:59, at 77,000 a second, without a break. What plays is the average of the weights
at the end: `runs/20270101-001854-selfplay-third-night-5cc0a4e53c/checkpoints/latest.pt` in the worktree
`bigger-hands-d21fb5` (not in git). In each row both networks played the same deals.

| | second night | third night | difference |
| --- | --- | --- | --- |
| wins against DeepTTR's network, 1,000 games | 38.5% ± 2.8% | **42.9% ± 2.9%** | **+4.5 ± 3.9** |
| the same on new deals, 2,000 games | 36.9% ± 2.0% | 44.0% ± 2.1% | +7.1 ± 2.7 |
| tickets it finishes when DeepTTR chooses them, 500 games | 66.4% ± 3.0% | 74.6% ± 2.5% | +8.2 ± 3.2 |
| wins against DeepTTR's network with those tickets | 30.2% ± 3.9% | 38.4% ± 3.9% | +8.2 ± 5.0 |
| tickets it finishes when it must keep all three, 2,000 games against itself | 56.3% ± 1.3% | 58.8% ± 1.3% | +2.5 ± 1.3 |
| wins against DeepTTR's network, looking ahead, 500 games | 59.2% ± 4.2% | **65.6% ± 3.8%** | **+6.4 ± 5.2** |
| wins against the second night's network, 4,000 games | | **57.2% ± 1.3%** | |

DeepTTR finishes 88% of its own tickets when nobody looks ahead. The rule was: clearly more wins than 38.5% in the first
row, and at least half in the last. The second row was added because the first left little room, and does not count
for the rule.

- **Bigger hands cost it less than they did.** With the tickets that DeepTTR would choose, the second night's network won
  7.2 ± 3.9 games in 100 fewer than with its own. For the third night's that is 2.8 ± 4.1.
- **But it does not choose them.** On 20,000 offers its first choice is the second night's in 91%: two tickets for 23
  points, and all three in 1.8% of offers, where it was 1.7%. While the bonus was large it tried three in 8% of its
  openings. As the bonus faded, that fell to 2.4%.
- **That is no longer for want of trying.** After a night of such hands the critic puts keeping all three 17.6 wins in
  100 below the best choice on the median offer (14.0 before). Games agree: made to keep three, it wins 32.8% against
  itself. So for this network, against itself, the cheap hand really is the better one.
- **It still never decides to draw tickets in mid-game**, as expected from the trials.
- **We can't say what did it.** No run went without the additions, so it may be just another night of training. It gained
  8.2 ± 5.0 wins in 100 with DeepTTR's hands and 6.2 ± 2.2 with its own (both rows above): too close to tell whether the
  practice with bigger hands is behind it.
- **Against DeepTTR it isn't clear that a night brings less than the one before.** The second night added 8.9 ± 3.6 wins in
  100 (1,000 games) and the third 6.2 ± 2.2 (3,000). Against the network before it each did add less: the second night's
  won 63.7%, the third night's 57.2%.
- **The first hours only won back what starting again costs.** It scored 47.6% against the network it began as over the
  first 400 million decisions, 50.5% over the next 400 million, and 57.3% over the last. Starting again means a high
  learning rate and a large bonus for variety.

### How good its own guess is

How many times likelier than by even odds each guess finds DeepTTR's real tickets, over 10,770 decisions in 200 games of
the second night's network:

| trains of the side with fewest | the network's own guess | the guess in use | own / in use |
| --- | --- | --- | --- |
| 45 | 0.8 | 1.0 | 0.75 [0.68, 0.83] |
| 41–44 | 0.7 | 0.9 | 0.81 [0.64, 1.04] |
| 36–40 | 0.7 | 1.2 | 0.55 [0.43, 0.68] |
| 31–35 | 1.3 | 1.7 | 0.77 [0.55, 1.06] |
| 26–30 | 1.7 | 2.4 | 0.74 [0.51, 1.05] |
| 21–25 | 2.1 | 3.6 | 0.59 [0.41, 0.86] |
| 16–20 | 3.3 | 6.0 | 0.54 [0.36, 0.81] |
| 11–15 | 3.3 | 9.8 | 0.34 [0.21, 0.54] |
| 0–10 | 6.2 | 37.0 | 0.17 [0.11, 0.25] |
| **30 or fewer, where look-ahead asks** | **3.6** | **10.4** | **0.34 [0.25, 0.47]** |

- **Early on it is worse than even odds.** It learned from games where the other side mostly holds what our own network
  would keep, and DeepTTR keeps other hands. In its own games it finds them 1.4 times likelier at 45 trains.
- **Late in the game it reads the track less well than the small network does**, even in its own games: 13.8 against 21.7
  at 15 trains or fewer.
- Look-ahead should keep the guess it has.


### What training can do now (`rl/ppo.py`)

- **`random_opening_keeps`: hands the network would not pick.** With this probability, seat by seat, the environment
  picks which opening tickets are kept, every legal choice alike. As with `forced_ticket_draws`, the pick is not
  trained on as the network's own choice. How it plays the hand is.
- **`ticket_entropy`: trying out other hands.** It multiplies the bonus for variety, but only where tickets are kept:
  at the opening and after a draw.
- **`guess_coef`: a guess at the other side's tickets.** The policy network gets one more output, which says for each
  ticket how likely the other side is to hold it. It learns from the tickets really held. Nothing uses it in play yet.
  Networks from before load, play and are addressed exactly as they were.
- **`--init` takes over the critic too**, if the checkpoint has one. The second night's critic explains 0.81 of the
  variance in results from the first update on, so the policy waits for it 2 million steps instead of 10.

The log has the share of each kind of opening hand (`policy/opening_p_*`), and how hands that were picked for the
network do (`games/picked_two/*`, `games/picked_three/*`).

### Three trials of ten minutes

Each starts from the second night's network. They were there to catch damage, not to pick a winner.

| | start | guess only | hands only | both |
| --- | --- | --- | --- | --- |
| wins against the start, averaged weights, 6,000 games | 50% | 50.2% ± 1.1% | 48.0% ± 1.1% | 47.9% ± 1.1% |
| the same with the learner's own weights, 2,000 games | 50% | 44.0% ± 1.9% | 45.0% ± 1.9% | 44.3% ± 2.0% |
| tickets finished with hands picked at random, own weights | 63% | 62% | 64% | 64% |
| tickets finished when it must keep all three, own weights | 56% | 53% | 57% | 57% |
| opens with three tickets, by its own choice | 1.6% | 1.8% | 1.4% | 7.7% |
| steps a second | | 79,000 | 79,000 | 76,500 |

- **No damage beyond the usual dip.** Going back to a high learning rate and more variety costs the learner's own
  weights a few points at first. It did on the second night too: 46.7% against its own start after 74 million steps.
  The bigger hands also cost the averaged weights two points.
- **The network does not choose big hands just because it practises them.** With hands only, its share of openings
  with three tickets fell a little. So "both" also had `ticket_entropy` 20.
- **Why 20.** By the critic, keeping three costs 14 points of win rate on the median offer, and is best on only 4% of
  offers. A bonus five times the usual would have moved the share of threes from 4.1% to 4.5%. Twenty times moves it
  to about 9%. That costs 1.5 points of win rate early in the night and, as the bonus fades, 0.06 at its end.
- **Forced draws start at 35 trains, not 20.** Nearly half of DeepTTR's later draws come with more than 20 trains left.
  At 1 in 100 decisions, about one seat in eight is made to draw.

**What this cannot fix:** the network still never decides to draw tickets in mid-game. It gives that move a chance of
less than 1 in a billion, so neither forced draws nor a larger bonus teaches it anything about that choice. DeepTTR draws
in 54% of its games.

---

## 2027-01-01 — The review shows what the bot thought you held

The best bot works out which tickets the other side holds, and nobody could see it. Edwin asked for it in the
review of a finished game. At every move there is now a panel, "What the bot thought you held": the likeliest
tickets with their chances and small maps, the ones really held marked, and a held one the bot missed with the
chance it gave that. Between the bot's moves the last guess stays. Until a side is down to 30 train pieces the
panel says that the bot wasn't using its guess yet.

**What it shows in the two saved games.** While you lay no track the bot knows nothing: each of your tickets
gets 8 or 9%, like many others. Then it learns fast.

| chance given to a ticket you held | first track | using it from here | near the end |
| --- | --- | --- | --- |
| game 1: Los Angeles – Seattle | 25% (move 56) | 82% (move 69) | 67% (move 112) |
| game 1: Calgary – Salt Lake City | 12% | 18% | 40% |
| game 1: Houston – Winnipeg, drawn at move 75 | | 4% (move 79) | 80% |
| game 2: Oklahoma City – Sault St. Marie | 10% (move 55) | 66% (move 64) | 81% (move 105) |
| game 2: Denver – Pittsburgh | 10% | 30% | 85% |

- **It is the guess the bot played by.** A look hands over the guess it dealt its playouts by
  (`explain_with_guess` in `rl/lookahead.py`), and the review works it out again from the saved moves, so old
  games have it too. A test notes every guess during play, restarts the server and compares. Other random
  numbers would fail it.
- **Only a finished game has it.** The guess rules out the tickets the bot holds itself, so in a running game it
  would give those away. It is on `ReviewPly`, and no other message has a field for it. Tests search everything
  that is sent while a game is played or watched, and check that the server doesn't even ask.
- **It costs the big map nothing.** That is as large as before at every size. What was at the top of the side
  column starts 243 pixels lower.
- **The bot plays as before.** Both games open, which takes the same identity and the same answer at each of
  the bot's moves, and apart from the guess the reviews are the same as the old ones.
- **Opening a review takes 12 to 16% more work.** That is by processor time in the two games, with every third
  of the bot's moves asked both ways. All of it is the guesses before 30 trains, which play never needed. The later
  ones are free, because the look makes them anyway. At the 0.19 s that a look takes on a quiet laptop it comes
  to about a second a game. That is an estimate: the laptop was too busy to time it by the clock.

**Also mended:** a ticket pointed at when its panel went away left the map dimmed.

**On a phone the review had no map.** It was squeezed to nothing beside the panels, and the page was 649 pixels
wide on a screen of 375. In a tall window the map now takes the full width with the panels under it, as in a game
that is being played: 351 × 238 on that phone, and 706 × 478 in a window of 768 × 1024, where it was 314 × 213.

---

## 2026-12-31 — The agent guesses the other side's tickets, and learns for a second night

Look-ahead used to imagine random tickets for the other side. It now guesses them from the track that
side has laid. With the guess the agent beats itself without it 0.715 [0.689, 0.740] over 1,000 games. That
flatters it, because its playouts know exactly how its own network answers. Against two strangers that go for
their tickets, H6 and a snapshot of the first night, the guess is worth 4 points in 100 [2, 6] over 900 games. Both
already lost nine games in ten, though. Against DeepTTR's network, where games are close, it is worth 16
(0.434 to 0.592 over 500 games; [lab_notebook.md](lab_notebook.md), "The rival that plays its tickets").

A second night of self-play made a network that beats the first night's 0.637 [0.631, 0.643] over 20,000 games. With
the guess it is the new agent, and it beats the one of 30 December 0.738 [0.712, 0.763] over 1,000 games.

### The guess (`rl/guess.py`)

For every hand of tickets the other side may hold (about 350 hands of two, 2,900 of three), it says how
likely that hand is. The redeals behind each look are drawn from that. It asks two who know different
things:

- **Our own network, by Bayes' rule.** If it had held this hand, how likely would it have been to keep
  it at the start, and then to make every claim the other side made? Nothing else says as much about how
  our network plays.
- **A small network that knows what track says of tickets** (`rl/ticket_net.py`: 6,266 numbers, 30 kB in
  `data/tickets.pt`). It looks at what each ticket would still cost, and at how far out of the ticket's
  way each claim was. It can't tell one ticket from another, so it can't learn who likes which.
  `tools/fit_tickets.py` plays the games it learns from, and none of them is H6's.
- **The better our network explains the other side's play, the more its answer counts.** After a few
  claims the guess is nearly all one or nearly all the other.

A twentieth of even odds is mixed in, for what both get wrong. The guess is handed a `Record`, which holds
what its seat has seen of the game and nothing else.

### What each guess is worth

How much likelier than by even odds each guess finds the hand the other side really holds: 200 new games of each
kind, with the new network, from 30 trains on. These are logarithms: +1 is 2.7 times as likely, +2.4 is 11 times,
+3.7 is 40 times, and below 0 is worse than not guessing.

| hands of | wasted trains alone | our network | the small network | both, as built |
| --- | --- | --- | --- | --- |
| our network | +0.60 | +3.74 | +1.69 | **+3.73 ± 0.07** |
| our network, made to keep three tickets | +0.38 | +4.14 | +1.36 | **+4.07 ± 0.12** |
| our network, made to draw more later | +0.38 | +0.15 | +1.40 | **+1.48 ± 0.10** |
| H3 | +2.24 | −0.02 | +3.68 | **+3.68 ± 0.15** |
| H5 | +2.68 | −0.06 | +4.52 | **+4.52 ± 0.11** |
| H6, never fitted on | +1.37 | −0.51 | +2.40 | **+2.40 ± 0.15** |
| the rusher, never fitted on | −0.80 | −1.92 | −0.57 | **−0.68 ± 0.09** |

- **Our network is by far the best on its own hands, and no use on other bots'.** H6 never plays what our network
  would have played with its tickets, so the hand it really holds looks impossible. Even of the first night's
  network, the second night's can tell little this way: +1.3, where the first told +3.5 of itself.
- **The small network works for players it never saw, as long as they lay track for their tickets.** The
  rusher hardly makes any, and there it is worse than even odds.
- **A network of 876,000 numbers, which sees the whole board,** did better on the players it was
  fitted on and worse on H6. It was dropped. In a match it scored 0.635 where Bayes' rule alone scored
  0.725, on the same 100 decks.
- **No hard rules.** "A finished ticket is a held ticket" is not in it: every hand keeps some chance.

**It works on people.** The 14 recorded games by people were scored once, after everything was settled. At two positions
a game with 30 trains or fewer, the guess gives the hand a person really held 15 times the chance that even odds do
(+2.74 [+2.07, +3.51]), and it beats even odds in all 14 games. Over all 342 late decisions of the bots in those games it
gains +3.50, and in the median one the real hand is 6th on its list. All of this is the small network's work. Wasted
trains alone gain +1.72, and Bayes' rule with our own network nothing (−0.16 [−0.89, +0.56]).

**The forecast is nearly right now.** How often the network's own move wins its playouts, at 1,395 late
positions of 160 new games against itself, which the side to move really won 0.502 of the time:

| the other side's tickets | forecast | squared error |
| --- | --- | --- |
| dealt evenly, as before | 0.846 | 0.335 |
| from the small network alone | 0.590 | 0.166 |
| from the guess | 0.569 | 0.129 |
| the real ones | 0.552 | 0.121 |

The guess takes away 96% of the error that knowing the tickets takes away.

### Games

USA, two players, every deck from both seats. Intervals are over decks.

| | first deck | games | score | margin |
| --- | --- | --- | --- | --- |
| look-ahead with the guess v without | 5,600,000,000 | 1,000 | **0.715 [0.689, 0.740]** | +4.8 |
| look-ahead told the real tickets v without | 5,600,000,000 | 300 | 0.803 [0.760, 0.847] | +5.6 |
| the new agent v the one of 30 December | 5,900,000,000 | 1,000 | **0.738 [0.712, 0.763]** | +6.6 |
| the new agent v H6 | 5,700,000,000 and 5,660,000,000 | 400 | **0.940 [0.917, 0.963]** | |
| the new agent v the first night's network with the guess | 5,910,000,000 | 500 | 0.596 [0.554, 0.636] | +4.3 |

The first two rows are the first night's network. The new agent is the second night's, with the guess.

### Against players it doesn't know

Our own network is the one player whose answers the playouts get exactly right. These four are strangers. Every column is
on its own decks, the same ones down the column.

| | H6 | a snapshot of the first night | quickfade | the rusher |
| --- | --- | --- | --- | --- |
| goes for its tickets | yes | yes, finishes 1.1 a game | no | no |
| our network alone | 0.873 | 0.822 | 0.920 | |
| looking ahead, tickets dealt evenly | 0.885 | 0.902 | 0.990 | 0.995 |
| looking ahead with the guess | 0.938 | 0.935 | 0.990 | 0.980 |
| what the guess adds | +0.052 [+0.022, +0.083] | +0.033 [+0.005, +0.061] | 0.000 [−0.015, +0.015] | −0.015 [−0.040, +0.005] |
| games, and which network of ours | 400, first night | 500, second | 200, second | 200, first |
| first deck, in billions | 5.70 and 5.66 | 5.80 | 5.81 | 5.72 |

- **Against players that go for their tickets the guess adds 4 points** (+0.042 [+0.021, +0.063] for H6 and the snapshot
  together). Against those that don't, it is wrong and costs nothing we could measure (−0.007 [−0.020, +0.005]).
- **Looking ahead helps against strangers without a guess too:** 8 points against the snapshot and 7 against quickfade. Only
  against H6 did it add next to nothing.
- **The new agent beats the snapshot 0.935, and the agent of 30 December beats it 0.874,** on the same 250 decks.
- The snapshot is the first night's network after 0.93 of its 2.2 billion decisions. Of the learned agents from elsewhere only
  DeepTTR goes for its tickets, and that is tested on its own. Quickfade and October's champions finish at most 0.07 a game.

**It blocks more.** Counted over 100 games in each cell. A block is a claim that leaves an open ticket of the other side at
least two trains longer.

| | blocks a game, against the plain network | against H6 | tickets made against H6, of two |
| --- | --- | --- | --- |
| the plain network | 0.28 | 0.31 | 1.16 |
| look-ahead, 30 December | 0.34 | 0.29 | 1.24 |
| the same with the guess | 0.63 | 0.40 | 1.27 |
| the new agent | 0.49 | **0.46** | **1.47** |

The 0.63 is against the one player whose play the guess knows exactly. Against a stranger it blocks about half as often again
as before, and H6 misses no more tickets for it.

### The second night

`self-play-night.pt` played itself for another 6.9 hours, 1.59 billion decisions, with three changes to `ttr train`:

- **The value that judges moves sees both hands** (`critic`), in training only. It adds to the policy network's
  own value, starts at nothing, and learned alone for the first 10 million decisions.
- **The bonus for variety and the learning rate went back up and faded over the whole night:** the bonus from 0.025 to
  0.005 by equal ratios (last night's ended at 0.01), the learning rate from 1e-4 to 2e-5. Both follow the clock, so a
  slow night still ends where it should.
- **What plays is an average** of the learner's weights over about the last 500 updates (`average`).

`train/explained_variance` in the metrics now speaks of the value with both hands in view.

The new network, `self-play-second-night.pt`, scores **0.637 [0.631, 0.643]** against `self-play-night.pt` over 20,000
fresh games, both plain. The bar was 0.55.

- **It was chosen by matches.** The last four checkpoints and seven averages of 2 to 16 of them scored 0.628 to 0.643. The
  last one won or drew every direct match of 40,000 games against its closest rivals. Averaging checkpoints on top of
  the running average added nothing.
- **It was still improving when it stopped.** It scored 0.51 after 74 million decisions, 0.58 after 500 million, 0.62 after
  a billion and 0.64 after 1.6 billion (4,000 games each). In the last two hours it still gained 1.1 ± 0.3 points an hour,
  as in the two before, though the learning rate had faded to a fifth. So there is more to get from training on.
- **It got better against everyone, most of all against other networks.** Both networks, plain, on the same 10,000 fresh
  decks against each opponent:

| against | the first night's | the second night's | Elo | winning margin |
| --- | --- | --- | --- | --- |
| the first night's network | 0.500 | 0.641 | +101 [+96, +106] | +7.1 |
| the rusher | 0.949 | 0.965 | +67 [+52, +84] | +5.5 |
| H6 | 0.864 | 0.879 | +23 [+13, +33] | +1.8 |
| H5 | 0.928 | 0.930 | +6 [−7, +18] | +2.3 |
| H4 | 0.931 | 0.933 | +4 [−8, +17] | +2.5 |
| H3 | 0.946 | 0.948 | +6 [−9, +19] | +3.2 |

  Every gain in margin is clear, with intervals of about ±0.6 at the widest. **So against H3 to H5 the win rate no
  longer shows progress.** Even the full agent, on the same 100 decks, scores 0.975 against H3 where its plain network
  scores 0.970. H6 still tells players apart: with look-ahead and the guess both networks get 0.94 against it.

- **It also gains against older versions of the first night's network,** which finish 1.1 to 1.35 tickets a game. Against six
  snapshots from 0.93 to 1.94 billion decisions it scores 6 to 15 points more than the first night's network does (2,000
  games each).

### What didn't help

- **Looking earlier and longer.** From 36 trains, on 200 redeals and with a lower bar for leaving the
  network's move: 0.525 [0.460, 0.585] over 200 games, at twice the time a look. The numbers stay.
- **Fitting the small network again on the new network's games.** Done and compared on 300 new games of each kind:
  within 0.13 of the present one everywhere, better on some hands and worse on others. The present file stays. The other
  half of the guess needs no fitting, because it asks whichever network plays.

**The cards are the next thing to guess.** They are still dealt evenly. With the tickets dealt evenly too, knowing the
real cards takes the forecast's error only from 0.313 to 0.297. With the real tickets known, it halves it, from 0.116 to
0.054 (120 games).

### Checked

- **Nobody found a leak.** A separate reviewer tried to prove one. In 72 pairs of games that differ only in
  what the seat cannot see, the guess was the same to the last bit, and so was the whole look in the 28 pairs
  where that was compared. Of a player who moves at random, whose tickets have nothing to do with its
  play, an honest guess finds the real hand half-way down its list on average: it was at 0.504 ± 0.005 over
  4,011 games. And the guess forecasts no better than the real tickets do.
- **The same question gets the same answer,** on fast and slow cores, with one thread or eight, and through a
  real server that was stopped in the middle of a game and started again.
- **A look takes 0.19 s as a rule and 0.66 s at worst** on a quiet laptop (245 looks), of which the guess is 0.04 s
  as a rule. With training and a match running beside it the slowest took 2.0 s.
- **The review also cut 100 lines, and one cut was wrong:** a redeal must say how many moves have been made,
  because the page shows it. The full test run caught that.
- **All 14 games recorded with people open for review on this build,** with every move as it was (on copies of the
  databases).

**Files.** The new agent is `runs/champions/self-play-second-night.pt` in the worktree `eager-driscoll-1a583f`, played as
`look:` and its path. The training run, the matches, the recorded games, the notes and every script are in `runs/` of the
worktree `guess-tickets-f1ac33`: `20261231-020434-selfplay-second-night-92358067c2-dirty` and
`2026-12-31-ticket-guessing`. `runs/` is git-ignored, so copy it out before a cleanup.

---

## 2026-12-31 — The small ticket maps are back, and a server builds its own page

**The tickets you hold show their small map again.** The bigger map had turned them into lines of text.
The lit cities show where tickets go, but not which two belong together, or how far apart they are, and
Edwin missed that.

- **The log gives up the room, so the big map keeps its size.** The tickets sit two to a row, each with
  its map (`TicketMap.svelte`, which the ticket box uses too). Two tickets take 53 pixels where two lines
  took 44, and four take 108 where four lines took 87.
- **Watching two bots stays at a line a ticket.** That list lies under the big map, and small maps made
  the big one up to 49 pixels narrower.
- **On a phone, your cards and tickets show in full.** They were squeezed into 100 pixels before, which
  hid the last line.
- **Checked** old against new at seven window sizes with 2 to 8 tickets: in every one of 84 cases the big
  map is as wide as it was, and no city name is cut.

**`ttr serve` builds the page before it starts.** The page is built and git-ignored, so merging the new
look into `main` didn't carry it anywhere. A server started from the main checkout would still have shown
the page built there on 18 October.

- **It builds unless the page was made from exactly what is in `web/` now.** If the build fails, it says so
  and doesn't start. An installed package has no `web/` beside it and serves the page it came with.
- **It compares contents, not dates.** Letting `make` decide would have been less code, but the one on
  macOS goes by whole seconds, and missed a change made 0.05 s after a build.
- **Servers that start together build it once.** The second waits for the first.
- **The browser asks for the page every time** (`Cache-Control: no-cache`). Without that it may go on
  showing an old one.
- **Checked** by starting a server in a brand-new copy, one in the main checkout with October's page, and
  two at the same moment on an old page. All of them served the new one.

`main` is on GitHub, up to this entry. Trained agents and saved games aren't: `runs/` is git-ignored.
Pictures of the page before and after, at the same moments of Edwin's two games, are in
`runs/2026-12-31-before-and-after`.

---

## 2026-12-30 — Four branches merged, and the odds at turn 61 corrected

The four entries below were built side by side, each on its own branch, and are now together: the
look-ahead agent, the bigger map with lit ticket cities, the movable ticket box, and the player's
own points.

- **One conflict could have gone unnoticed.** The new layout removed the line the points sat on.
  Taking the layout's side everywhere is right, and it silently drops the points from the play
  screen: the type check, the tests and the build all still pass. They are now a row of the players'
  table (`SeatTable.svelte`).
- **Checked by playing the merged version** through a server of its own, at 1500 × 850, 1280 × 720,
  930 × 1180 and 768 × 1024: opening tickets, a later ticket draw, the box dragged to every edge, a
  claim by clicks, a finished ticket, the final scores, a watched game and a review. The points on
  screen matched the engine's each time.
- **A click between two car spaces did nothing.** Only the spaces themselves answered to the pointer.
  The whole route does now. This was older than the new map.
- **A test left Python in another folder.** `test_exploiters.py` changed folder for good, so 13 tests
  after it failed whenever the whole suite ran at once with torch installed. Also older than these
  branches.
- **A look takes 0.16 s as a rule and 0.95 s at worst** on a quiet laptop (45 looks in four games).
  With every core busy, one took 20 s. Fewer threads are slower when it is quiet, and did not
  rescue it when it was not.

**The odds at turn 61.** The first-games entry below gives Edwin's three moves 94%, 75% and 52%. Those
come from dealing the agent's tickets at random, which flatters the side to move (see "What holds it
back" in the next entry). With the tickets it really held, 600 redeals of the cards each:

| Edwin's move | tickets as they were | tickets dealt at random |
| --- | --- | --- |
| Helena – Salt Lake City, the block | 0.890 ± 0.025 | 0.955 ± 0.017 |
| Denver – Helena, the agent's choice | 0.158 ± 0.029 | 0.750 ± 0.035 |
| draw tickets, as played | 0.088 ± 0.023 | 0.535 ± 0.040 |

The order is the same, and about twice as much was at stake. Script and output:
`runs/2026-12-30-first-games` (`turn61.py`).

**Three more games against a person.** A friend of Edwin's played the plain agent, on the old, smaller
map. All rated, and the friend moved first each time. The games are in `runs/play-friends.db`.

| | game 1: friend | agent | game 2: friend | agent | game 3: friend | agent |
| --- | --- | --- | --- | --- | --- | --- |
| routes | 48 | 100 | 65 | 82 | 78 | 96 |
| tickets | +44, 4 of 5 | −13, 0 of 2 | +26, 3 of 3 | +16, 2 of 2 | +30, 2 of 2 | −29, 0 of 2 |
| longest route | 0 (25 trains) | 10 (31) | 0 (30) | 10 (34) | 10 (39) | 0 (38) |
| total | 92 | **97** | 91 | **108** | **118** | 67 |

Game 1 turned on the friend's last move. With the final round under way they drew tickets, and the
cheapest of the three cost them 10. Drawing cards wins 102–97, and the best claim open to them wins
106–97. The page said "Final round: 2 turns left", which counts the turn of each player, so it's easy
to think one more is coming.

---

## 2026-12-30 — The agent looks ahead, and a person can play it

The trial below is now an agent. `look:<checkpoint>` is the same network looking ahead late in the
game, in the web lobby, in matches and in ratings. The night's agent with it beats itself without it
0.659 [0.621, 0.697] on the same decks from both seats. Against H6 it scores 0.870 [0.815, 0.920]
and the plain agent 0.860 [0.810, 0.910]. A look takes 0.2 s as a rule and 0.8 s at worst. Nothing
was trained or tuned.

```bash
uv run ttr serve --agents h6,ppo:runs/champions/self-play-night.pt,look:runs/champions/self-play-night.pt
```

### First, the leak

`resample_from_infoset` kept every opponent's real tickets. It now deals again everything the seat
cannot see, for any number of seats: hands, tickets, open offers, both decks and the next reshuffle.
That last one was a second leak, and the trial had it too: a playout that outlasted the deck saw the
discard come back in its real order. Only tests relied on the old behaviour. Two new ones hold the
redeal to this, and each of six leaks put back on purpose fails at least one of them.

### The agent (`rl/lookahead.py`)

The trial's rule and numbers: once either side has 30 trains or fewer, every move (one payment per
route) on 12 redeals, then the best five and the network's own on 100 fresh ones, and another move
only for a gain of 0.05 and 2.5 standard errors.

- **It decides as the trial did.** On the same redeals at 152 late positions it chose the trial's
  move every time. Every playout ended the same too, once ties in the screening were broken the same
  way.
- **It knows only what its seat sees.** A test deals the hidden things again and requires the same
  move, and the same end to every playout behind it. The night's agent itself passed the same check
  at 179 late positions of its own games.
- **The same question gets the same answer.** The redeals are drawn from the game, the seat and the
  turn. The server needs that, because it rebuilds and reviews a game by asking for every past move
  again.
- **It is a player of its own in the ratings,** and the rule's numbers are part of its identity.
  Change one and it is a new player; a game begun against the old one can no longer be carried on.

### Games

USA, two players, the same decks from both seats. Intervals are over decks.

| | decks | games | score | margin |
| --- | --- | --- | --- | --- |
| look-ahead v plain | 3,100,000,000–099 | 200 | 0.670 [0.615, 0.725] | +9.8 |
| look-ahead v plain | 3,200,000,000–069 | 140 | 0.643 [0.593, 0.700] | +7.4 |
| both together | | 340 | **0.659 [0.621, 0.697]** | +8.8 |
| look-ahead v H6 | 3,100,000,000–099 | 200 | 0.870 [0.815, 0.920] | +37.2 |
| plain v H6 | the same | 200 | 0.860 [0.810, 0.910] | +35.9 |

- **As the trial said.** On the trial's own 100 decks it scores 0.635 [0.590, 0.685], and the trial
  0.655. It looks 12.7 times a game and changes 1.1 moves (counted over 50 of the games); the trial,
  12.6 and 1.1.
- **Against H6 the gain is too small to see:** +0.010 [−0.025, +0.045] on the same decks. It looks 19
  times a game there and changes 0.4 moves (over 16 games). The trial saw the same from 20 trains.
- What it is worth against a person is still unknown.

### Time

| through the real server | typical | worst |
| --- | --- | --- |
| a look (140 of them, in eight whole games) | 0.17 s | 0.57 s |
| any other move | 1 ms | 6 ms |
| reconnecting to a late game after a restart (two games) | | 2.6 s, 6.9 s |
| opening a review for the first time (two games) | | 1.8 s, 5.8 s |

The slowest look found anywhere was 0.77 s, in a game against H1. The last two rows ask for every
past look again. The server used to do the first of them on its event loop, which would have held up
everybody's games; it uses a worker thread now, once per game however many connections ask. Other
requests were answered within 9 ms meanwhile.

### What holds it back: the tickets it imagines

Tickets dealt at random seldom fit the track the other side has built, so playouts make that side
look worse off than it is. At 538 late positions from 60 games of the plain agent against itself, for
the side to move:

| | win rate | margin |
| --- | --- | --- |
| how those games ended | 0.50 | 0 |
| playouts, as the agent does them | 0.83 | +24 |
| playouts with the real tickets kept, in a build made only for this check | 0.54 | +3 |

So most looks start near the top of the scale, with little room for a gain to show. "No room" below
means the network's own move already won over 0.95 of its playouts, so nothing could beat it by 0.05.
From 44 of the look-ahead games against the plain agent:

| trains left, the lower side | looks | playouts | really won | no room | changed |
| --- | --- | --- | --- | --- | --- |
| 21 to 30 | 199 | 0.82 | 0.69 | 15% | 9.5% |
| 11 to 20 | 169 | 0.93 | 0.64 | 46% | 10.7% |
| 10 or fewer | 218 | 0.96 | 0.68 | 74% | 4.6% |

Nearly half of all looks (46%) had no room. Tickets dealt to fit the track should therefore make the
comparisons truer and let more gains show. The place for them is `deal_tickets` in `resample.rs`.

Until then the win rate in a review is for comparing moves and not a chance of winning. Its
explanation there says so, and so does GOTCHAS.md. The win rates in the entry below are the same kind.

**Files.** `runs/2026-12-30-look-ahead`: the 740 games (`matches.db`), the arena's output, the eight
server games' times, and the scripts behind the checks.

---

## 2026-12-30 — A bigger map, and the player's ticket cities lit on it

Edwin found the map too small to follow what the bot was building. It now fills half to two thirds
of the window, its city names can be read, and the cities of the player's own tickets are lit on it.

| window | map before | now | city names before | now |
| --- | --- | --- | --- | --- |
| 1500 × 850 | 881 × 597 | 1095 × 742 | 7.4 px | 12.7 px |
| 1280 × 720 | 690 × 467 | 886 × 600 | 5.8 px | 12.6 px |
| 930 × 1180 | 536 × 363 | 906 × 614 | 4.5 px | 12.3 px |
| 768 × 1024 | 374 × 253 | 744 × 504 | 3.1 px | 12.5 px |

- **The room came from moving panels, not from small type.** In a wide window height was the limit,
  and the player's own panel under the map used it up. It is now in the side column, with both
  players' numbers in one table and each ticket on one line. In a tall window width was the limit,
  so the map takes all of it and the panels go under it in two columns. The names on the player's
  tickets went from 9 px, and 2 px at 768, to 14.
- **City names are placed for the size they are drawn at** (`web/src/board/labels.ts`, with tests).
  The layout's own places are for smaller lettering. A name now goes where it hides the least track,
  clear of other names and of the dots.
- **A lit city differs in shape as well as colour:** a star around its dot, and a gilded, framed
  name. Pointing at a ticket, by mouse, keyboard or tap, dims the map and enlarges its two cities,
  and a click holds that. While tickets are on offer nothing dims the map. Finished tickets stay
  lit, smaller and paler. Only the player's own are lit (`web/src/game/lights.ts`), even at the end
  of a game, when the bot's are laid open.

Checked by playing in Chrome at each size with real clicks, and once by touch emulation: the
opening, draws, claims and a later ticket draw, with every click compared to the move the server
got. WebKit, Safari's engine, draws the same. Watching and reviewing keep their layout and the size
of their map.

A nearly square window gains only the larger names. At 1024 × 768 the map is still 630 × 427: beside
it the panels take the width, and under it they would take the height. On a phone the map did not
show at all. It is now 366 px wide upright (390 × 844) and 273 on its side (667 × 375), with names
of 5 to 6 px. Not tried on a real phone or tablet.

---

## 2026-12-30 — The ticket box opens beside the map, and can be moved

Edwin could not look at the board while choosing tickets, because the box lay on it. It now opens
in the corner of the window where it hides the least of the map, and its header drags it anywhere
in the window, by mouse or touch.

| window | map hidden before | now | what the box covers instead |
| --- | --- | --- | --- |
| 1500 × 900 | 24% | 0 | most of the log |
| 930 × 800 | 87% | 0 | the log and the last lines of "On the table" |
| 768 × 1024 | 96% | 0 | part of the log |

- **It measures the map and knows nothing of the layout** (`web/src/game/placement.ts`, with
  tests), because the layout was being rebuilt at the same time. Four corners are enough to look
  at: no other spot in the window hides less. The bottom right one goes first, and gives way only
  to one that hides a hundredth of the map less. With the map moved by hand to the right or to the
  bottom of the page, the box opened across from it.
- **Once moved, it stays where the player put it**, or as near to that as keeps all of it in the
  window. A smaller window brings it along, and a larger one gives it its place back. The tab keeps
  the spot for the rest of the game, through a reload.
- **One box for every size**, with two tickets to a row and the buttons in the fourth place. The
  tickets shrink in a narrow window. With one to a row the box grew tall there, and in the new
  layout hid 39% of the map at 375 × 667. What does not fit scrolls: all three tickets and both
  buttons stay in reach down to 300 × 180.
- **The header cancels its own press, and has to.** Pulled quickly off the top bar, the box
  uncovered the "Play" link, and Chrome dragged that link instead: it looks for something to drag
  where the button went down, after the box has left.

Checked by playing: opening tickets and a later draw at each width, dragged by mouse and by touch
emulation in Chrome, and at 930 by mouse in WebKit, Safari's engine. Not tried on a real phone or
tablet. The same games pass with the new layout merged in (`f5e43f8`), where the box hides none of
the map at 15 of 17 window sizes, upright phones included. The other two are 700 × 600, with 2%
hidden, and 667 × 375, with 80%: that layout leaves the map only 130 px wide there.

---

## 2026-12-30 — The points on screen include completed tickets

A player's own panel showed only the points for laying trains, so completing a ticket changed
nothing and the number was wrong. It now shows the real total and what it is made of:
"16 points = trains 8 + tickets 8 (unfinished would cost 34)".

- **Nothing is settled early.** Unfinished tickets cost points, and the longest-route bonus is
  awarded, only at the end. Until then the cost stands apart in brackets. At the end both join the
  sum, and the total is the score sheet's.
- **The bot's points are called "train points".** Its tickets stay hidden during play, and a bare
  "45 points" would be compared with the player's full total. The score sheet's "Routes" column has
  the same name now.
- **The message format is the same.** The server already sent each of the player's own tickets with
  the engine's word on whether it is connected, so the client only adds up
  (`web/src/game/points.ts`). The engine works out those flags and the final score separately, so a
  test compares them at every move of 40 games. It also checks that the bot's points never include
  a ticket.

Checked by playing two whole games against H3 in a browser. A claim that completed one ticket took
the line from 6 points to 16, and one that completed three took it from 49 to 95. The first game
ended with two tickets unfinished, at 65 + 29 − 20 + 10 = 84, as on the score sheet. Watching two
bots and reviewing a game show the same line for both seats.

The track around the map still counts train points only, as on the real board.

---

## 2026-12-30 — The first games against a person, and a test of look-ahead

Edwin played the night's agent twice and each won once. The game the agent won turned on a gap in
its own track: Edwin could have closed it and didn't, and the agent had left it open for ten
turns. The agent's network finds that move once it is allowed to look ahead. Used late in the
game, with the other side's tickets hidden, look-ahead beats the plain agent 0.662 [0.620, 0.705].
Nothing was trained, and none of it is in the main code.

### The two games

| | game 1: Edwin | agent | game 2: Edwin | agent |
| --- | --- | --- | --- | --- |
| routes | 83 | 93 | 70 | 88 |
| tickets | +36, 2 of 2 | −4, 1 of 2 | +24, 3 of 3 | +2, 1 of 2 |
| longest route | 10 (41 trains) | 0 (40) | 0 (37) | 10 (44) |
| total | **129** | 89 | 94 | **100** |

Both rated; Edwin moved first in game 1 and second in game 2. Nobody claimed a route before turn
34, and the games took 64 and 65 turns. No claim by either player lengthened an open ticket of the
other by 2 trains or more. The agent seldom does that at all: 0.26 such claims a game against
itself (100 seats), 0.02 that put a ticket out of reach.

### How positions were judged

By playouts. Deal again what the player to move cannot see, try each move on the same redeals, and
let the agent's network play both seats greedily to the end. Moves are screened on a few redeals
and the best ones judged on fresh ones.

**The first version knew too much.** The engine's redeal (`resample.rs`) keeps the other side's
real tickets. With it, 35 of the 80 decisions from turn 33 on seemed to have a clearly better move
(0.08 or more in win rate, and 2.5 standard errors), by a median of 0.47 for the agent's. With the
tickets dealt again as well it is 19 of 80: 6 of the agent's 41, by 0.20 at most, and 13 of
Edwin's 39, by 0.46 at most. Edwin's count means less, because the agent stands in for Edwin in
the playouts and does not follow Edwin's plan.

### Game 2, turn 61

| Edwin's options | win rate | margin |
| --- | --- | --- |
| claim Helena–Salt Lake City with 3 locomotives | 0.94 | +28 |
| claim Denver–Helena, the agent's choice in that seat | 0.75 | |
| draw tickets, as played | 0.52 | +2 |

(250 redeals, tickets hidden; the claim beats the draw by 0.42 ± 0.03.) With the agent's real
tickets it is 0.88 against 0.07, and with the cards as they lay, 96 to 76 instead of 94 to 100.
The network gives that claim a probability of about 1e-21.

From turn 52 the agent's track was in two halves: Helena, Omaha, Duluth and Winnipeg in the north,
Denver through Los Angeles to Houston in the south. It claimed two other routes, reached Salt Lake
City on turn 60 and joined the halves on turn 62. That made the longest route and finished
Duluth–Houston, a swing of 36 points before counting the claim itself. The two routes through Salt
Lake City were already the agent's best moves on turns 52 and 54, and Edwin's best to take away on
turns 53 and 55.

Edwin hadn't looked at the agent's routes. They were playing quickly, watching how fast it ran out
of trains, and took it to have connected everything and to be laying the last ones for points. That
is a fair reading of H6 and not of this agent. After first reaching 8 trains or fewer:

| | seats | joins two pieces of its track | finishes a ticket |
| --- | --- | --- | --- |
| H6, against the agent | 156 | 4% | 8% |
| the agent, against H6 | 400 | 37% | 24% |
| the agent, against itself | 1,569 | 33% | 24% |

In game 1 the agent's biggest mistake was its opening choice. It kept Montreal–New Orleans and
Oklahoma City–Sault St. Marie (0.28) over Montreal–New Orleans and Boston–Miami (0.53; 800 redeals,
± 0.02).

### Look-ahead in real games

Once either side has N trains or fewer, one player tries every legal move (one payment per route)
on 12 redeals, then the best five and its usual move on 100 to 200 fresh ones. It changes its move
only for a gain of 0.05 and 2.5 standard errors. Same decks from both seats, against the plain
agent:

| starts at | other side's tickets | score | games | moves changed a game |
| --- | --- | --- | --- | --- |
| 12 trains | hidden | 0.585 [0.545, 0.625] | 200 | 0.5 |
| 20 | hidden | 0.583 [0.530, 0.636] | 120 | 0.7 |
| 30 | hidden | 0.655 [0.600, 0.710] | 200 | 1.1 |
| 30, and the opening tickets | hidden | 0.675 [0.610, 0.740] | 120 | 1.0 |
| the opening tickets only | hidden | 0.508 [0.472, 0.545] | 120 | 0.1 |
| 20 | **known** | 0.850 [0.792, 0.908] | 120 | 1.5 |
| never (control) | | 0.500 | 20 | 0 |

- **It is a real gain without training:** +117 Elo [+85, +151] over the two 30-train rows.
- **It had a perfect model of its opponent,** the same network. Against H6, which it models
  wrongly, it scored 0.885 [0.837, 0.933] and the plain agent 0.860 [0.810, 0.910] on the same 200
  decks and seats: no difference we can see. It started at 20 trains there and changed 0.15 moves a
  game, against 0.7 in the same test against itself. What it is worth against a person is unknown.
- **Knowing the tickets is worth more than looking ahead.** That is why search must not be built on
  the engine's redeal as it stands, and why guessing the tickets deserves a try.
- **The night's agent is easier to beat than its five challengers suggested.** They reached 0.491
  at best. It still meets the letter of PLAN.md §14.3's exploiter test, but that test missed this.
- About 0.8 s a decision on one core.

### A server for a visitor

The lobby assumed H3 was on offer, so a server started with only the night's agent opened with no
bot selected and refused to start a game. It now falls back to the first bot the server offers. A
friend of Edwin's plays on port 8001 with a separate store, `runs/play-friends.db`, so their games
stay apart from Edwin's.

**Files.** `runs/2026-12-30-first-games`: scripts, output, a copy of both games, and
`look-ahead-engine.patch`, the redeal that hides tickets.

---

## 2026-12-30 — Self-play from scratch overnight: strength and tickets together

One laptop night of pure self-play from random weights gives the strongest agent so far, and the
first that finishes its tickets. On fresh decks it rates 2143 [2122, 2164], beats H6 88% of the
time and every October agent at least 95% of the time, and completes 1.1 to 1.2 tickets a game
against the scripted bots. It never draws extra tickets. One run, not repeated.

### Setup

Every run here uses the trial build with the offer visible ("The ticket offer made visible", below),
October's settings and seed, and the current network in both seats: `opponents=league
league_self=1 league_past=0 patience=0`. The entropy coefficient fades geometrically, equal
ratios in equal steps. **That fade is not in the main code**, which fades it by cosine; it is
ten lines in the run's `checks/scripts/selfplay.py`.

### Three short trials to pick the settings

| steps | A: 0.2 to 0.01 in 40M | B: A plus ticket credit | October, against scripted bots |
| --- | --- | --- | --- |
| 10M | 1344 | 1458 | 1518 |
| 20M | 1802 [1777, 1828] | 1872 [1844, 1900] | 1654 |
| 30M | 1917 | 1849 | 1739 |
| 40M | 1963 [1938, 1993] | 1908 | 1867 |
| 50M | 1954 [1927, 1979] | 1938 [1913, 1965] | 1912 |

- **Self-play learns faster than the scripted bots teach.** After 40M steps, under ten minutes,
  A beat October's rusher 0.855 [0.826, 0.885] and `league1/main_3`, the toughest of the five
  October agents tried, 0.680 [0.641, 0.719].
- **It rushes anyway.** A's completions fell from 0.19 to 0.02 a game once the coefficient was
  below about 0.08. The scripted opponents are not the only cause of the rush.
- **Ticket credit** (`ticket_shaping=0.03`, potential-based) made no lasting difference: 0.504
  [0.477, 0.530] head to head at 50M.
- **C, held at 0.1:** 1602 at 20M. Draws came back, to 1 turn in 433, but completions fell from
  0.18 to 0.09. Stopped at 21.8M.
- **Some ticket play would already have paid.** A copy of A at 46M that favours routes on its own
  tickets' paths and finishes any ticket within 3 trains beat the original 0.590 [0.563, 0.616].
  Pushed all the way, the same rule lost, 0.197 (at 30M). The agent just never tried it.

Curves: [data/2026-12-30-self-play-trials.csv](data/2026-12-30-self-play-trials.csv).

### The night

`runs/20261230-013142-selfplay-night-nogit`: coefficient 0.1 to 0.01 over 1.9 billion steps,
learning rate 3e-4 to 3e-5, ticket credit 0.03. 2.2 billion steps in 372 minutes, 103k a second,
no mask violations.

| steps | coefficient | rating | vs H6 | vs the Dec 30 rusher | completed a game | ticket points | a draw, per turn | turns |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 40M | 0.096 | | | | 0.06 | −23.1 | 1 in 1,100 | 77 |
| 100M | 0.089 | 1423 | 0.143 | 0.231 | 0.52 | −13.2 | 1 in 750 | 83 |
| 300M | 0.070 | 1354 | 0.045 | 0.061 | 0.81 | −6.3 | 1 in 1,600 | 80 |
| 500M | 0.055 | 1425 | 0.109 | 0.238 | 0.89 | −5.6 | 1 in 970 | 79 |
| 550M | 0.052 | 1619 | 0.298 | 0.557 | 0.96 | −2.4 | 1 in 2,100 | 78 |
| 600M | 0.049 | 1716 | 0.541 | 0.819 | 0.68 | −6.4 | 1 in 20,000 | 71 |
| 800M | 0.038 | 1798 | 0.670 | 0.881 | 1.03 | +1.5 | 1 in 51,000 | 69 |
| 1,000M | 0.030 | 1957 | 0.766 | 0.906 | 1.21 | +6.2 | 1 in 650,000 | 67 |
| 1,500M | 0.016 | 2121 | 0.867 | 0.969 | 1.36 | +9.8 | 1 in 120 million | 64 |
| 2,200M | 0.010 | 2136 | 0.869 | 0.967 | 1.44 | +11.7 | 1 in 5 billion | 64 |

(Ratings are the training evaluations, 256 paired blocks. Completions, ticket points, draws and
turns are its self-play games over the 10M steps before. Every 10M steps:
[data/2026-12-30-self-play-night.csv](data/2026-12-30-self-play-night.csv).)

- **It started to rush too,** down to 0.06 completions at 40M, and then left the rush on its own
  while the coefficient was still above 0.085. The fast trials passed that level within minutes.
- **Then it stayed weak for 400M steps.** The coefficient kept its play loose, and its rating
  flat near 1350, until about 0.055.
- **Strength came in one stretch,** 500M to 1,500M. Completions dipped to 0.68 as it began, the
  point where the trials lost theirs, and recovered.
- **It was still improving, slowly.** The final agent scores 0.633 [0.606, 0.658] against itself
  at 1.21B, 0.586 [0.561, 0.613] at 1.58B, 0.518 [0.490, 0.545] at 1.94B. The learning rate and
  the coefficient had both reached their floors by 1.9B, so this doesn't say whether the method
  or the schedule had run out.

What made the difference is not isolated. The night differs from trial B in its length, in the
speed of the fade and in starting at 0.1 instead of 0.2.

### The finished agent

Fresh decks, 1024 paired blocks per opponent, playing greedily:

| against | score | its points a game: routes, tickets, longest | completed | theirs |
| --- | --- | --- | --- | --- |
| H3 | 0.950 | 95.6, +3.7, 96% of games | 1.07 | 46.7 |
| H5 | 0.926 | 95.4, +4.6, 92% | 1.10 | 60.7 |
| H6 | 0.877 | 93.8, +6.5, 83% | 1.20 | 74.3 |

**Against every learned agent we have** (512 paired blocks each): October's rusher 0.956, league
champion 0.964, `league1/main_0` to `main_3` 0.956 to 0.965, `exploiter_0` to `exploiter_3` 0.958
to 0.969, the two probes 0.984 and 1.000, the ticket runs 0.991 and 0.999, the 4x network 0.985.
Today's: the offer-visible rusher 0.952, trials A and B at 50M 0.931 and 0.919.

**When it fails to beat H6** (286 of 2,048 games) H6 has finished 3.2 tickets instead of 2.1, and
the agent 0.66 instead of 1.28 and has the longest route in 42% of games instead of 90%. It wins
64%, 87% and 95% of the games in which it finishes no, one and two tickets.

**It chooses its opening tickets by more than price.** The pair it keeps is worth 22.5 points, close
to a random pair (23.3), yet replacing it with a random pair costs 59 Elo and with the two
cheapest 34. A copy held to the two cheapest scores 0.393 against it.

**The ticket rule no longer helps:** 0.408 [0.382, 0.434]. It plays its tickets better than that.

**Late draws would be worth nothing to it as a bolted-on rule.** Draw once, late, if the unseen
tickets make it pay on average; keep the best fit; build it:

| draws when it has | drew in | score against itself |
| --- | --- | --- |
| 4 to 12 trains left, needing 3 or fewer | 9% of games | 0.502 [0.493, 0.511] |
| 5 to 15, needing 4 or fewer | 18% | 0.496 [0.484, 0.510] |
| 7 to 20, needing 6 or fewer | 54% | 0.439 [0.418, 0.462] |

Its games against itself last 64 turns; Edwin's games against H6 lasted about 72. That leaves
less time for a late ticket to pay.

### Can it be beaten?

PLAN.md §14.3 asks that a 30M-step exploiter warm-started from the agent score at most 0.55. Five
challengers, each trained only against the final agent playing greedily, with October's exploiter
settings unless noted, then scored on 512 fresh paired blocks:

| starts from | learning rate | score |
| --- | --- | --- |
| the agent | 3e-4, as in October | 0.379 [0.350, 0.408] |
| the agent | 1e-4 | 0.460 [0.431, 0.490] |
| the agent | 3e-5, where its own training ended | 0.491 [0.467, 0.517] |
| the agent, trained with its ticket credit | 1e-4 | 0.430 [0.403, 0.456] |
| the Dec 30 rusher | 3e-4 | 0.064 [0.050, 0.081] |

In October the rusher lost 0.812 to a fresh challenger, and the league champion 0.604 to one
warm-started from the rusher.

October's learning rate is too coarse for this agent: that copy got worse as it trained. The
gentler copies kept their strength and still never pulled ahead. So we found no small change to
its own play that beats it. A quite different style still might, and these tests would not have
found it.

**Against §14.3's bar:** hard to exploit, yes (0.491 at most, limit 0.55). At least 2050 on the
panel, yes (2143). At least 0.55 against every ancestor, yes (0.956 at worst). A completed ticket a
game against the panel, yes (1.07 to 1.20), but the same line asks for ticket draws in some games,
and it made none in 2,048 games against H6.

### Merged, and ready to play

`OBS_VERSION` 3 (the entry below) is merged into this branch. The code is that branch's, unchanged,
and the only conflict was this file. Version 3 begins with the trial build's 3,499 floats, so the
agent plays on it as it did there. The fast Rust and Python tests pass. Two full games and their
reviews ran through the game server, and a few moves by hand in the page. It is in the lobby as
"PPO (self-play-night)", from `runs/champions/self-play-night.pt`, a copy of `checks/final.pt`.
Edwin's games against it go in `runs/play.db`.

### Not done

One run, not repeated, so nothing here separates the method from luck. Nobody has played it. It
has not been trained or tested with more players or on another map.

**Files.** `checks/` in the run's folder holds the final agent (`final.pt`), every check's output,
the scripts, tonight's raw notes and the trials' logs. `runs/20261230-references` holds the two
agents it was measured against during training.

---

## 2026-12-30 — `OBS_VERSION` 3: the tickets on offer, and a test that nothing visible is missing

Version 2 wrote a ticket's details only once the ticket was held, so learned agents chose which
tickets to keep without seeing them. Version 3 shows the offer. A trial build measured what that
is worth first (the entry below): agents choose their tickets well and rush exactly as before. So
this is no cure for the rush, but both candidate next steps need it.

Version 2's features are unchanged. Three blocks follow them, for 3,511 floats on USA and 1,275
on mini:

| block | USA | mini | what it tells the seat to act |
| --- | --- | --- | --- |
| `offer`, 3 slots | 123 | 75 | each ticket on offer: which one, points, connected, dead, trains still needed |
| `keep`, 7 actions | 21 | 21 | each set it could keep: points, the cheapest tree over it and the open tickets already held, trains left after that |
| `public` | 12 | 10 | its own longest route, which of its cards the table has seen it take, passes in a row, the turn number |

`offer` and `keep` are the trial build's, value for value. They are filled only for the seat
that is choosing.

### The test that was missing

Every feature had a test that it moves when the thing it describes moves. None asked what was
left out. `tests/obs_visible.rs` lists everything the seat to act can see, reads the same list
back out of its observation alone, and compares the two at every decision of random and H3
games, on both boards at every table size. Where they agree, two positions that differ in
anything visible cannot share an observation. The list takes `State` apart field by field, so a
new field does not compile until someone decides whether a player sees it. A second test deals
everything hidden again, an opponent's offer included, and requires the same observation.

It is why `public` holds more than the longest route that was asked for. Version 2 left out
three more things a player sees, and the test would have needed a standing exception for each:

- **Which of my cards the table has seen me take.** An agent was told this about its opponents
  and not what they know of it.
- **Passes in a row**, which end the game once everyone has passed.
- **The turn number past 200**, where `clock.turn` stops.

The last two never came up in two-player games (3,000 random and 200 H3 games at each table;
the longest on USA took 131 turns). At five players on USA, 2,997 of the random games and 178
of H3's run past turn 200.

What a player only remembers -- tickets returned, when each route was claimed -- is still not
in the observation. Those are the history features (6.2), which become version 4.

### Older checkpoints still play

A checkpoint now loads if this build's observation *begins with* the one it was trained on, and
its network reads only those floats (`leading` in `rl/encode`, about ten lines). The digest of
those leading blocks must match, and `BEGINS_WITH` must name the older version. That table is
keyed by the running version, so the next bump refuses every older checkpoint until someone adds
a line. Version 1, which had version 2's layout and other values, stays refused.

October's five agents play move for move as they do on version 2, and the stored ratings of two
agents reproduce to four decimals on the CPU (October's best 2039.9, the trial's best 2013.3).
An older checkpoint can be an opponent (`--opponents frozen:<checkpoint>`) but not a starting
point: `--init` and `--resume` stop before the first step.

**A trap.** The digest covers field descriptions too. Rewording one in an old block, even to fix
a typo, retires every older checkpoint. `test_checkpoint.py` pins the digests, so it would say so.

### Re-signing the corpus

`gen-corpus --check --play-only` passed for all 71,400 games, then `--write`: only the version
and each file's 700 observation digests changed. As it stood, `--write` would also have swapped
the 1,400 recorded H3 games for new ones, because it played them again and H3 has been re-tuned
since: today it plays 7 of them the same way. It now replays the recorded games.

### How it was checked

- **Bit for bit**, over 1,173,683 observations from random and H3 games in every configuration:
  the first 3,355 floats (1,169 on mini) equal version 2's, and the first 3,499 (1,265) equal
  the trial build's.
- **`naive_obs`** recomputes all three blocks from scratch.
- **Six deliberate breaks** of the encoder -- the offer never written, the offer shown to
  everyone, and so on -- were each caught by the right one of the two visibility tests.
- **Mutation testing** over `offer`, `public` and `Derived::compute`: 96 mutants, all caught. A
  first pass missed three, all in `offer`. Two only resized an array that had room to spare,
  which is simplified away. The third showed that no test offered an already finished ticket
  beside an open one; one does now.
- **The full local checks**: 386 Rust tests and the 7 sweeps, 255 Python tests, the whole
  corpus, clippy, ruff, ty. Line coverage was not re-measured: `llvm-tools` is missing here.

### Cost

Single-threaded µs per observation, USA 2P, medians of five alternating runs on a machine that
was also running another job:

| positions | version 2 | trial build | version 3 |
| --- | --- | --- | --- |
| random, from scratch | 10.1 | 11.6 | 12.0 |
| random, cached | 5.6 | 7.0 | 7.1 |
| H3, from scratch | 6.9 | 8.4 | 8.9 |
| H3, cached | 3.8 | 5.2 | 5.4 |

Over 1,024 games at once, observe + mask + step runs at 629k env-steps/s against version 2's
758k (best of nine runs each). That is 0.27 µs more per step, where a training step takes about
13 µs. Most of it is `offer`, which rebuilds the distance table `Derived` has just built and
prices up to seven trees; sharing the table is the first saving to make if it ever matters.

### Next

Choosing between self-play from scratch and starting from a copy of H6. Both train on this
version, with October's rushing agent as the reference opponent.

---

## 2026-12-30 — The ticket offer made visible: better choices, the same rush

The December 29 review found that the encoder never writes the tickets on offer into the
observation (`obs.rs` fills a ticket's details only once it is held), so every learned agent
had been keeping tickets blind ([lab_notebook.md](lab_notebook.md), "The offer nobody
showed"). The guess was that this explained the rush. It doesn't: the same run with the offer
visible chooses its tickets well, rushes exactly as before, and is no stronger.

### The run

October's stage 1 again (`config.json` of `20261019-215719-scripted-bf04e4f171`, seed 0),
capped at 120M steps: 28 minutes, ~77k steps/s. `runs/20261230-001513-offer-visible-nogit`,
trained from a scratch copy of `0bf9de91fb` plus the `workdir.patch` beside it. **None of it was
in the main code then;** the entry above landed it. The patch makes `OBS_VERSION` 3 on USA 2P:
3,499 floats, the first 3,355 byte-identical to version 2, then two blocks filled only for the
seat that is choosing:

- `offer`, three slots: present, which ticket, points, connected, dead, trains still needed.
- `keep`, the seven keep actions: total points, the cheapest tree over those tickets and the
  open ones already held, and the trains that would be left.

**The control is October's own run.** The unchanged code, on October's config and seed,
reproduces its first 1.5M steps: 1,810 of 1,882 logged numbers are identical and the other 72,
all entropies, agree to within two parts in a million.

| steps | rating, offer hidden | rating, offer visible | vs H6 | completed a game | ticket points |
| --- | --- | --- | --- | --- | --- |
| 10M | 1518 [1495, 1537] | 1243 [1214, 1268] | 0.045 / 0.002 | 0.10 / 0.12 | −21.5 / −20.7 |
| 20M | 1654 [1634, 1674] | 1712 [1692, 1733] | 0.176 / 0.197 | 0.05 / 0.13 | −22.5 / −17.2 |
| 30M | 1739 [1719, 1761] | 1849 [1827, 1872] | 0.234 / 0.410 | 0.03 / 0.12 | −22.5 / −17.1 |
| 50M | 1912 [1887, 1938] | 1906 [1884, 1930] | 0.494 / 0.471 | 0.01 / 0.11 | −23.0 / −17.3 |
| 70M | 1940 [1916, 1966] | 1923 [1898, 1948] | 0.527 / 0.527 | 0.02 / 0.09 | −22.9 / −17.6 |
| 90M | 1953 [1927, 1981] | 1973 [1947, 2000] | 0.580 / 0.584 | 0.03 / 0.05 | −22.5 / −18.2 |
| 100M | 1979 [1953, 2004] | 1988 [1963, 2017] | 0.607 / 0.613 | 0.03 / 0.05 | −22.4 / −18.4 |
| 110M | 1999 [1972, 2029] | 1993 [1965, 2019] | 0.652 / 0.596 | 0.02 / 0.04 | −22.6 / −18.4 |
| 120M | 2019 [1992, 2048] | 1994 [1967, 2023] | 0.660 / 0.629 | 0.02 / 0.03 | −22.8 / −18.7 |

(Pairs read hidden / visible. Ratings are the training evaluations, 256 paired blocks.
Completions and ticket points are the training games within 1M steps.) From 35M steps on the
two differ by −3 on average over 18 evaluations. Every evaluation of both runs is in
[data/2026-12-30-offer-visible.csv](data/2026-12-30-offer-visible.csv).

On fresh decks, 1024 paired blocks per opponent, with the choice of tickets sometimes
overridden and every other move left to the network:

| agent | tickets chosen by | rating | vs H6 | ticket points | completed |
| --- | --- | --- | --- | --- | --- |
| hidden, 135M | itself | 2030 [2015, 2047] | 0.666 | −23.0 | 0.01 |
| hidden, 183M (its best) | itself | 2046 [2030, 2061] | 0.713 | −22.9 | 0.01 |
| | at random, as many | 2043 [2027, 2059] | 0.705 | −22.7 | 0.01 |
| visible, 120M | itself | 2006 [1991, 2023] | 0.627 | −18.7 | 0.03 |
| | at random, as many | 1970 [1956, 1985] | 0.575 | −22.9 | 0.02 |
| | the two cheapest | 2005 [1989, 2020] | 0.624 | −18.6 | 0.02 |

Head to head, visible at 120M scores 0.480 [0.459, 0.501] against hidden at 135M. Its opening
pair is worth 19.2 points (two cheapest 19.0, random 23.3) and it drops the dearest of the
three 91% of the time. So it learned to lose less, which is worth 36 Elo to it, and the rest of
its play is that much weaker than October's. One run of each cannot say whether that is luck.

### Why there are still no tickets

**Drawing dies in the first 40 seconds, in both runs.** The policy's probability of a ticket
draw on a main-turn decision
([data/2026-12-30-ticket-draws.csv](data/2026-12-30-ticket-draws.csv)):

| steps | 0.07M | 1M | 2M | 3M | 5M | most, after 5M |
| --- | --- | --- | --- | --- | --- | --- |
| hidden | 1 in 12 | 1 in 394 | 1 in 17,000 | 1 in 74,000 | 1 in 780,000 | 1 in 41,000 |
| visible | 1 in 12 | 1 in 500 | 1 in 24,000 | 1 in 62,000 | 1 in 1,160,000 | 1 in 157,000 |

Advantages are normalized and the entropy coefficient is 0.01, so by the entropy-regularized
fixed point (`pi ∝ exp(A / 0.01)`) an action a tenth of a standard deviation worse than the
mean is held near `exp(-10)`, 1 in 22,000. Draws are bad for a near-random player and are gone
before the player improves. October's forced draws did not train the draw itself as the
learner's choice, so they had no direct way to bring it back.

Four 3M-step trials bear this out: self-play from scratch (`opponents=league league_self=1
league_past=0`, no code needed, ~103k steps/s), everything else as above.

| entropy coefficient | 0.01 | 0.05 | 0.1 | 0.2 |
| --- | --- | --- | --- | --- |
| a ticket draw, per main turn at 3M steps | 1 in 1,790,000 | 1 in 33,000 | 1 in 3,500 | 1 in 170 |
| ticket draws a game | 0.000 | 0.001 | 0.016 | 0.389 |
| tickets completed a game | 0.13 | 0.16 | 0.14 | 0.16 |
| points per train | 1.37 | 1.24 | 1.20 | 1.16 |

So 0.2 keeps the move alive at the price of sloppier play, and would have to be annealed.
Three million steps are too few to say whether completions follow.

**The network it builds stops suiting tickets.** Of the tickets a player can't see, how many
would its own track nearly reach? Measured with 8 to 15 trains left (Edwin and H6: the first
turn with 15 or fewer), pricing every ticket as the encoder does (agrees with it on 1,382 of
1,382 offered tickets):

| player | need 6 trains or fewer | at least one of three does | nearest of three needs | already joined on its last turn |
| --- | --- | --- | --- | --- |
| Edwin, 9 games against H6 | 43% | 82% | 4.4 trains | 2.6 of 27 |
| H6 | 38% | 76% | 4.5 | 2.0 of 26 |
| hidden, 183M | 26% | 59% | 6.1 | 0.1 of 28 |
| visible, 58M | 34% | 72% | 5.3 | 0.8 of 28 |
| visible, 120M | 24% | 56% | 6.3 | 0.1 of 28 |

A draw on the last turn, only to cash in tickets already joined, would lose the visible agent
7.7 points on average. The value is in drawing earlier and then building, as Edwin does:

| turn | trains left | kept | passed over |
| --- | --- | --- | --- |
| 50 | 17 | Nashville–Portland, 17 points, 3 trains | 4 points for 4 trains; 16 for 4 |
| 52 | 19 | Duluth–El Paso, 10 points, 3 trains | 17 for 9; 9 for 7 |
| 54 | 14 | Los Angeles–Miami, 20 points, 6 trains | 8 for 8; 9 for 6 |
| 62 | 8 | Phoenix–Portland, 11 points, 5 trains | 20 for 10; 13 for 9 |
| 64 | 7 | Atlanta–San Francisco, 17 points, 3 trains | 10 for 8; 9 for 9 |

Edwin's own tickets were all finished each time, and all five of these were completed.

### Not done

The encoder change is not landed (it has been since: the entry above). It still needs the agent's
own longest route, the naive reference, the layout digest, the golden corpus re-signed, and a test
that positions a player can tell apart give different observations. No exploitability probe of the
new agent. One seed per arm. What to try next is in [NEXT_STEPS.md](NEXT_STEPS.md); PLAN.md §14.3 is
unchanged until it is agreed. The check scripts and their output are in the run's `checks/`.

---

## 2026-10-19 — Phase 6.0: PPO passes H6 by rushing, and the infrastructure Phase 6 keeps

PPO on USA 2P passes H6 in 11 minutes and plateaus 150 Elo above it, **by rushing**: long
routes, the longest route, a game ended before the heuristics finish their tickets, and no
tickets of its own. A learner trained only against that agent beats it 81% in 30M steps.
Self-play turns the rush into a longest-route race that beats its predecessor 80% but
loses ground to the heuristics (§11's pool-overfit alarm), and is much harder to exploit.
A 4x network is worse at equal wall-clock. Neither ticket shaping nor a ticket bonus
moved the learner off the rush, which says the rush is close to the best reply to these
opponents rather than an exploration failure alone. So Phase 6.0 ends by building the
remedies the measurements point to -- an exploiter league, a magnet and an entropy floor,
forced ticket exploration -- and running four iterations: exploitability ~0.55, no collapse,
slow gains against held-out agents, and a population that is still all rush variants.

| stage | steps | wall-clock | panel rating (fresh decks) | vs H6 | probe at 30M |
| --- | --- | --- | --- | --- | --- |
| scripted pool, from scratch | 183M | 41 min | **2025 [2009, 2040]** | 0.686 | **0.812** (fresh) |
| self-play league, from it | 89M | 24 min | 1973 [1958, 1987] | 0.598 | 0.000 fresh, 0.604 warm |
| scripted pool, 2x1664 | 91M | 41 min | 1862 (eval decks) | 0.414 | -- |
| exploiter league, from the racer | 160M | 4 x ~25 min | 1985 (eval decks) | 0.643 | 0.54-0.58 (warm) |

Ratings are on the README's scale (H3 = 1500; H6 reads 1876 in the same fit), from 1000
paired blocks per panel member on decks no training eval used. Every run: USA 2P, MPS,
1024 envs x 64 steps, 8 minibatches of 8k, 2 epochs, clip 0.2, lr 3e-4, entropy 0.01,
GAE lambda 0.95, gamma 1, `V_margin` weight 0.3, grad clip 1.

### Built, and kept

It replaces `ticket_to_ride/rl/ppo_spike.py`, which is deleted.

- **The trainer** (`rl/ppo.py`, `ttr train`). Masked categorical policy, `V_win` and a
  `V_margin` head (`tanh(margin / 40)`, weight 0.3), PPO with **per-seat GAE**: a seat's
  trajectory is its own decisions, with everything between them -- a heuristic's reply, a
  frozen network's, the other seat's in self-play -- part of its environment. Terminal
  rewards land on each seat's last decision; a trajectory the rollout cuts is bootstrapped
  from the current position, negated when the other seat is to move. Opponents
  (`rl/league.py`): `scripted` (H1-H6 drawn by `p(1-p) + 0.01`, `p` an EMA of the learner's
  score against the tier), `league` (§7.1's mix: 50% self, 35% past checkpoints by PFSP
  `(1-p)^2`, 15% scripted), `frozen:<checkpoint>` (the exploitability probe). An optional
  potential-based ticket term (`rl/shaping.py`), a ticket bonus, forced ticket draws, a
  permanent population, a magnet and an entropy floor -- all off by default; see below.
- **Run directories** (`tracking/`): `runs/{ts}-{name}-{sha}[-dirty]/` with manifest (git
  sha, dirty flag and patch, uv.lock hash, torch, device, argv, OBS_VERSION, the encoder
  contract), config, `metrics.jsonl` as the record and TensorBoard as a view of the same
  dicts (`make tb`), and **self-describing checkpoints** (`rl/checkpoint.py`: arch kwargs,
  encoder contract with a layout digest, config, optimizer, progress, league state)
  every 15 minutes, plus `latest.pt` and `best.pt`. Loading under a different contract is
  a hard error. `--resume` continues the counters, the league and the optimizer on fresh
  decks; `touch <run>/STOP` ends a run with a last evaluation and checkpoint.
- **What is logged.** Per update: policy, value and margin loss, entropy overall and per
  decision phase (opening keep, main, second draw, keep), the policy's mass per action type
  at the main choice, action-type frequencies, approx KL, clip fraction, explained variance
  (both heads), grad norm, steps/s with the env / network / bookkeeping / update split,
  `mask_violations` (asserted 0; the run stops otherwise). Per finished game, aggregated per
  update and per opponent: score and win rate, margin, tickets kept / completed / failed,
  ticket draws, ticket points, points per train, longest-route rate, trains left, turns.
- **The panel** (`eval/panel.py`): paired seeds (both seatings of each block) against H3,
  H5 and H6, scores with block-bootstrap intervals (`stats.bootstrap_mean`), and an implied
  rating from one Bradley-Terry fit (`stats.bradley_terry`, `stats.bootstrap_elo`) over the
  agent's games and the panel's own round robin on 2000 blocks, anchored at H3 = 1500. In
  that fit H5 reads ~1662 and H6 ~1870 (README: 1686, 1876).
- **Learned agents everywhere a heuristic goes.** `ppo:<checkpoint>` in
  `agents/registry.py`: greedy, CPU inference (`rl/agent.py`); identity = blake2b of the
  weights plus a behaviour hash over fixed probe games against H3; plays only the board it
  learned (the server refuses a game on another). `eval/lockstep.py` plays any lineup with
  a learned agent on the arena's seed blocks and rotations with batched `VecEnv`s, so
  `ttr arena --agents h3,...,ppo:<checkpoint>` records it and it shows on both
  leaderboards; `ttr serve --agents ...,ppo:<checkpoint>` seats it. `ttr panel` rates a
  checkpoint.
- **Engine additions** (behaviour-preserving): `VecEnv.outcomes()` records every finished
  game with the arena's own code (`arena::outcome`, factored out of `play_one`), including
  learner moves in the action counts; `VecEnv.assign` advances only the environment it
  assigns (it scanned the whole batch, which was most of the training loop's bookkeeping).

### Stage 1: the scripted pool

From scratch, opponents H1-H6 drawn by `p(1-p) + 0.01`, with the `V_margin` head -- the
probe's setup plus the two changes asked for. `runs/20261019-215719-scripted-bf04e4f171`.

| steps | minutes | rating [95%] | vs H3 | vs H5 | vs H6 |
| --- | --- | --- | --- | --- | --- |
| 10M | 2.3 | 1518 [1495, 1537] | 0.588 | 0.307 | 0.045 |
| 20M | 4.6 | 1654 [1634, 1674] | 0.785 | 0.451 | 0.176 |
| 30M | 6.8 | 1739 [1719, 1761] | 0.873 | 0.607 | 0.234 |
| 40M | 9.1 | 1867 [1846, 1891] | 0.926 | 0.795 | 0.428 |
| 50M | 11.4 | 1912 [1887, 1938] | 0.961 | 0.824 | 0.494 |
| 71M | 15.9 | 1940 [1916, 1966] | 0.973 | 0.852 | 0.527 |
| 91M | 20.3 | 1953 [1927, 1981] | 0.965 | 0.846 | 0.580 |
| 111M | 24.8 | 1999 [1972, 2029] | 0.953 | 0.895 | 0.652 |
| 131M | 29.2 | 2013 [1986, 2042] | 0.977 | 0.904 | 0.646 |
| 151M | 33.6 | 2021 [1993, 2049] | 0.973 | 0.912 | 0.660 |
| 172M | 38.0 | 2030 [2003, 2060] | 0.979 | 0.893 | 0.693 |

(Training evals: 256 blocks on fixed decks, so successive points face the same deals.)
It passes H6 at ~50M steps and **plateaus at ~2020 from ~120M (27 min)**: the mean over
111-146M is 2012, over 151-181M 2022. Stopped at 183M. The `p(1-p)` weighting made a
curriculum of it -- H1 first, then H2/H3 -- and by the end H6 took a quarter of the games.
Slower to H6 than the 3.4 probe read (52.5% at 23M, 200 unpaired games), probably the
curriculum: H6 barely played until the learner could beat it.

**What it learned is a rush.** Per game against the pool at the end: tickets kept 2.0
(the minimum), **completed 0.01, drawn 0.00**, ticket points -22.9, points per train
1.99, the longest route in 89% of games, 0.3 trains left, 65 turns. Against H6 (64
blocks): 87 route points from 11 claims, mostly 5- and 6-car routes, and the game ends at
turn 64 with H6 still holding 10.8 trains -- H6 completes 2.1 of 3.1 tickets and still
loses the race. It does not hoard (1.7 cards left; H6 6.3). Ticket completion *fell* during
training, from 0.21 a game at 3M steps to 0.01: early on the lesson was that tickets cost
points, and nothing in the pool ever made them pay.

### Stage 2: the self-play league

From the stage-1 champion; §7.1's mix: 50% current policy (both seats learner seats, GAE
per seat), 35% past snapshots by PFSP (one every 10M steps, 4 drawable at a time), 15%
scripted by `p(1-p)`. `runs/20261019-223831-league-6f7660d596`.

| steps | minutes | rating | vs H6 | vs its start (head to head) | entropy |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | 2040 | 0.699 | 0.500 | 0.93 |
| 15M | 4.0 | 1987 | 0.637 | 0.820 | 0.65 |
| 30M | 8.1 | 1949 | 0.562 | 0.785 | 0.50 |
| 45M | 12.3 | 1965 | 0.592 | 0.824 | 0.44 |
| 60M | 16.5 | 2000 | 0.637 | 0.748 | 0.46 |
| 75M | 20.6 | 1961 | 0.596 | 0.810 | 0.36 |
| 89M | 24.3 | 1971 | 0.592 | 0.758 | 0.38 |

**§11's pool-overfit alarm, both halves.** Against its own starting point it wins ~80%
from 15M steps on (fresh decks, 2000 games: **0.799 [0.782, 0.815]**), while its panel
rating falls ~50 to **1973 [1958, 1987]** and never recovers; its `best.pt` stayed the
step-0 weights. Entropy fell from 1.3 (end of stage 1, same coefficient) to 0.36-0.46,
fastest at the second card draw (0.88 -> 0.19). What it learned: against its predecessor it
takes the longest route in 94% of games (trail 31.7 cars vs 19.4). Still no tickets
(0.05 completed). The rush has a cheap counter and the pool is all rushers, so the best
reply is a sharp, specialized one.

### Exploitability probes (§11)

A fresh PPO trained only against a frozen, greedy target for 30M steps; its score against
the target is measured on the panel's decks, both seatings.

| target | 10M | 20M | 30M | the probe's own panel rating |
| --- | --- | --- | --- | --- |
| stage-1 champion, fresh probe | 0.128 | 0.725 | **0.812 [0.776, 0.848]** | 874 |
| league champion, fresh probe | 0.000 | 0.000 | **0.000** | 580 |
| league champion, probe warm-started from the stage-1 champion (starts at 0.242) | 0.516 | 0.588 | **0.604 [0.570, 0.639]** | 1719 (from 2040) |

**The stage-1 champion is badly exploitable** (> 70%), and the exploit is cheap: the probe
claims 7.7 double-route halves a game to the champion's 3.8 -- at 2P one claim closes both
tracks -- holds its trail to 15 cars, and stretches the game to 77 turns. Its 2025 against
the heuristics is mostly an exploit of opponents that never contest a route or hurry the
end. **The league champion is far more robust**: a fresh probe never won a game (no signal
to learn from), and one started from a competent player reached 60% while its own rating
fell 320 -- §11's "reasonably robust" zone, with the probe still rising.

### Net size

The 2x512 MLP (2.45M parameters) against 2x1664 (9.88M, 4.0x), same depth, scripted pool
from scratch, the same 41 minutes.

| | steps/s | env | network | update (µs/step) | 10 min | 20 min | 30 min | 41 min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2x512 | 78.2k | 3.7 | 2.6 | 6.0 | 1889 | 1945 | 2035 | 2040 |
| 2x1664 | 37.5k | 4.1 | 4.3 | 17.7 | 1725 | 1805 | 1841 | 1862 |

Per sample the big net led until ~30M steps (1797 vs 1739), then stalled at ~1840-1860
from 45M on, at the same learning rate; it plays the same rush (0.04 tickets). **The 2x512
stays**, and nothing here says the MLP stalls for capacity -- §6.2's entity encoder waits.

### Steps/s and the loop split, at the chosen net

2x512, 1024 envs, MPS, against the scripted pool: **78k learner steps/s** -- env 3.7 µs a
step (observe, mask, step, and the heuristics' replies inside Rust), network 2.6 (the
rollout's forward and sampling), bookkeeping 0.5 (outcomes, statistics, new opponents),
update 6.0 (two epochs). Self-play: 60k (env 1.6, network 6.3 -- frozen opponents run on
their rows -- update 6.7). Probes: 45-59k. Evaluation costs ~1 s of play per 1536 games.
Before `VecEnv.assign` stopped scanning the whole batch, bookkeeping was 1.7 µs a step.

### Tickets: shaping and a bonus do not move it

- **Potential-based ticket shaping** (`rl/shaping.py`, §6.3 scheme B), coefficient 0.01 per
  point of estimated settlement, from scratch: the same rush (0.09 completed, -21.6 ticket
  points at 45M) and slower (1749 vs 1889 at 45M). Shaping of this kind leaves the optimal
  policy unchanged by construction; it can only help exploration.
- **A ticket bonus** (`ticket_bonus`: the return counts 0.02 x ticket points): completions
  rose to 0.42 a game at 5-8M steps, then fell to 0.15 as winning took over -- a rush again.

So the rush is close to the best reply to this pool, not only an exploration failure, and
the agent had also learned never to draw tickets. Hence the next section's forced late
ticket draws, and opponents that punish the rush.

### The remedies, and an exploiter league

Asked for after the findings above: exploiters in the population, regularization against
collapse, and something for tickets. All three are in `rl/` and kept:

- **Exploiters as permanent members** (`rl/exploiters.py`, `ttr league`). `TrainConfig
  .population` holds permanent league members, never evicted, drawn with the past snapshots
  by PFSP and logged per member (`games/vs_<member>`, `league/p_<member>`). The loop
  alternates: the main agent trains `main_steps` against the population, itself and the
  tiers; then an exploiter, warm-started from the frozen main agent (so it starts at exactly
  0.5), trains `exploiter_steps` against it alone and joins the population. Its final score is
  the iteration's **approximate exploitability** (AlphaStar's main exploiters; PSRO's
  best-response oracle; Timbers et al.'s ABR). Held-out agents, never trained against, are
  played every iteration. The main agent is one run resumed each iteration; `league.json`
  holds the loop's state.
- **Regularization.** `kl_coef`: `KL(pi || magnet)` in the loss, the magnet a frozen copy of
  the learner refreshed every `magnet_every` steps (magnetic mirror descent; R-NaD's reference
  policy). `entropy_target`: the entropy coefficient adapts in log space to hold a floor.
- **Tickets.** `forced_ticket_draws` -- §11's own fix for "never draws tickets": now and then,
  late in the game, the environment draws tickets for the learner; that draw is not trained on
  as its choice, the keep that follows is. And `ticket_bonus` for ticket-playing style
  specialists (above: the 0.02 specialist still rushed).

**The run** (`runs/league1`, main run `runs/20261020-003836-main-83a5c5aaa4`): the main agent
starts from the league racer; population at the start: the rusher, the racer and the probe that
beat the rusher (a blocker); held out: the warm probe of the racer, the 2x1664 rusher and the
ticket-bonus specialist. Main: 35% self, 50% frozen members (PFSP, 6 drawable), 15% tiers; KL
0.1 to a magnet refreshed every 20M steps; entropy floor 0.8 nats; forced draws on 3% of
main-turn decisions with at most 20 trains left. Each iteration: 40M main steps, then a 30M-step
exploiter. About 25 minutes an iteration.

| iteration | main steps | panel | vs H6 | exploiter vs `main_k` | held out: warm probe | 2x1664 rusher | bonus specialist |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 40M | 1985 [1956, 2012] | 0.619 | 0.559 [0.519, 0.600] | 0.416 | 0.884 | 0.976 |
| 1 | 80M | 1984 [1959, 2011] | 0.621 | 0.543 [0.500, 0.582] | 0.424 | 0.892 | 0.979 |
| 2 | 120M | 1998 [1972, 2029] | 0.629 | 0.553 [0.516, 0.590] | 0.430 | 0.882 | 0.973 |
| 3 | 160M | 1985 [1961, 2014] | 0.643 | 0.577 [0.541, 0.616] | 0.457 [0.430, 0.482] | 0.882 | 0.980 |

(Panel and vs H6: the main run's training evaluation, 256 blocks. Exploiters: 512 blocks on the
panel's decks. Held out: 512 fresh blocks.)

How each agent plays, against H6 on the same 128 blocks:

| agent | vs H6 | tickets made | route points | claims | doubles | longest route | turns | H6's trains left |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rusher (stage-1 champion) | 0.703 | 0.00 | 89.4 | 10.8 | 1.6 | 0.86 | 64.2 | 11.9 |
| league racer | 0.598 | 0.02 | 89.7 | 10.8 | 1.6 | 0.85 | 64.8 | 10.6 |
| probe of the rusher (blocker) | 0.004 | 0.03 | 58.7 | 16.6 | 8.5 | 0.01 | 80.4 | 1.0 |
| probe of the racer (warm) | 0.297 | 0.01 | 96.6 | 9.4 | 1.3 | 0.14 | 67.4 | 8.8 |
| ticket-bonus specialist | 0.168 | 0.13 | 76.2 | 12.7 | 3.4 | 0.44 | 68.4 | 7.1 |
| exploiters 0-3 | 0.48-0.54 | 0.05-0.14 | 86.6-88.0 | 11.2-11.5 | 1.9-2.2 | 0.80-0.88 | 65.0-66.8 | 9.9-10.3 |
| `main_0`-`main_3` | 0.57-0.63 | 0.02-0.05 | 89.6-90.8 | 10.5-10.8 | 1.4-1.8 | 0.84-0.91 | 64.1-64.6 | 10.5-11.1 |

What it showed:

- **The remedies fixed what they target.** Entropy held at ~0.8 (the adaptive coefficient
  settled at 0.010-0.024); no pool overfit -- the main agent scores 0.55-0.60 against its start,
  not self-play's 0.80, and its panel rating did not fall; and every loop checkpoint is far
  harder to exploit than the rusher (0.81) and a little harder than the racer it started from
  (0.60).
- **Progress that is not exploitation, but slow.** Against agents it never trains on, the main
  agent improved monotonically: the warm probe 0.416 -> 0.457, H6 0.619 -> 0.643. The panel
  rating stayed flat at ~1990 and exploitability flat at 0.54-0.58 -- no trend inside four
  iterations, and §14.3's 0.55 bar is met only by `main_1`, within noise.
- **The population is not diverse.** Every competitive learned agent -- the racer, all four
  exploiters, all four main checkpoints -- plays the same rush against H6. The only other
  styles are weak (the blocker, the bonus specialist). An exploiter warm-started from the main
  agent inherits its style and learns a counter within it; the population is a monoculture of
  rush variants, so the main agent polishes the rush instead of finding new play.
- **Tickets are still unsolved.** Forced late draws lifted completions to ~0.14 a game in
  training (0.02-0.05 greedy, against H6); the policy never draws tickets on its own.

The next step is diversity in style, not more iterations of the same population: members that
play tickets -- behaviour-cloned H5/H6, which complete about two tickets a game, kept near their
prior by a KL term as AlphaStar kept its league near its supervised policy -- and exploiters
initialized away from the main agent. PLAN.md §14.3 sets the bar Phase 6 now aims at.

### §11's failure modes, as they showed

| failure | seen | evidence |
| --- | --- | --- |
| never draws extra tickets | **yes, in its extreme form** | 0.00 draws a game; 0.01 of 2 kept tickets completed; -23 ticket points |
| ticket gluttony | no | keeps the minimum, 2.0 |
| card hoarding | no | 1.7 cards left at the end (H6: 6.3) |
| ignores blocking | **yes** | the probe beat it 81% mostly by claiming double routes -- §11's own prediction, "the BR probe finds and crushes a non-blocker" |
| self-play pool overfit | **yes, both halves** | 80% against its start while the panel fell 2025 -> 1973; entropy 1.3 -> 0.36 |
| longest path ignored | no | 89% of games (stage 1), 94% against its predecessor (league) |
| double-route bugs | no sign | doubles claimed 1.8-3.1 a game; the probe used them heavily |
| value head learns turn count | not measured | |
| seat leakage, N > 2 | n/a | 2P only |

### Decided here, open to objection

- Training evaluations use 256 paired blocks on fixed decks (~1 s of play); champions are
  re-rated on 1000 fresh blocks (`ttr panel`), since `best.pt` is a maximum of noisy
  evaluations.
- A learned agent's identity is its weights plus a behaviour hash over 8 probe games against
  H3, and `checkpoint` is left empty: the same weights at two paths are one player, and an
  overwritten `best.pt` is a new one.
- Exploitability probes play the target greedily, as it is deployed; league opponents
  sample.

---

## 2026-10-18 — The ladder stops at H6: two rounds with nothing to promote

Rounds 8 and 9 started from H6 and produced nothing promotable, which is the stopping
rule. The ladder as it stands:

| tier | adds | vs tier below (usa 2P / mini 2P / usa 4P) | vs H3 | µs/decision (usa 2P / 4P / mini) |
| --- | --- | --- | --- | --- |
| H4 | off-plan claims pay for the trains and cards they take from the plan | +81 / +43 / +77 | +81 / +43 / +77 | 25.7 / 27.3 / 3.0 |
| H5 | tickets priced against its own network (drawn late); folded in: the longest-route race, free trains once done, a late plan the hand can pay for | +86 / +22 / +53 | +178 / +58 / +132 | 26.7 / 27.3 / 4.2 |
| H6 | a network chosen for the points its routes score, scaled by the spare trains | +212 / +44 / +188 | +353 / +110 / +297 | 25.2 / 27.8 / 4.3 |

Each figure comes from the promotion that set it: 10,000-game fixed-size estimates on fresh
seed roots, every rotation, and at 4P one challenger against three incumbents. H5's and H6's
gains over the tier below include their folds.

### Round 8: nothing (from H6)

H6 beats H5 77% of the time. It keeps 3.3-3.6 tickets a game (H5 keeps 5.6-6.3), and in its
losses H5 out-scores it on tickets by 43 points while trailing by 24 on routes.

- **Pricing H6's ticket draws against the fewest-car cost** rather than the cars of the
  network it plans makes every new ticket look cheaper. It took on too many: −28 [−34, −21].
  So H6's ticket appetite is right where it is.
- **Pricing a keep by the route points its network would score**, at weights 0.25, 0.5 and
  1: +7, −6, −43.
- **Valuing cards by the long routes they pay for**, a bonus per point a car beyond par for
  the colour of a long planned route: −2 to −7.
- **Claiming long planned routes first**, since an opponent who also plans for points wants
  them: +1.5 to +2.4.
- Budget weight (2, 3), completion target (0.65, 0.9) and sharpness (2, 4.5) were all
  within ±4, except a target of 0.9 at −25.

### Round 9: nothing

- **H4's opponent modelling no longer earns its keep at 2P.** Without it, H6 measured −0.3
  at USA 2P, but −3 on mini and −9.5 at 4P, and saved only 1.3 µs a decision. It stays.
- Re-tuning the inherited contest, double-lockout and gray-cannibalization weights: all
  inside ±8.
- **Not ending the game while behind.** H6 ends 92% of its games and wins 82% of those. In
  the losses it ended itself it was behind on true ticket status 63% of the time, by 7
  points on average, against an opponent holding 6.5 tickets. Exploiting that would mean
  estimating hidden tickets for a few percent of games, so it was not built.
- **Growing the plan's tree from every terminal.** Grown from the first terminal, the tree
  could be cheaper in 14% of decisions, by 1.3 rebated cars and 5.9 route points. Choosing
  the cheapest over all starts measured +1.7 [−2, +6].

### What the ladder taught

Four insights carried almost all the gain, and each was a mismatch between what the bot
optimized and what scores:

1. **H4**: trains are a budget the plan shares, so an off-plan claim costs the plan.
2. **H5**: a ticket's cost is its distance from the network, so tickets should be drawn
   late.
3. **H5, late plan**: cards a plan waits on may not come late in the game, so the network
   must be one the hand can pay for.
4. **H6**: route points grow faster than length, so the network should be built from long
   routes.

What failed fell into two groups. Most were cleverer pricing of things already priced well
enough: every all-game card-aware plan, blocking even with perfect sight of the opponent's
tickets, denying trail extensions, and banking tickets. The others were small refinements
of a term that had already captured the effect.

---

## 2026-10-18 — H6's route value, scaled by the spare trains

Round 7 started from the new H6. Re-tuning its other weights (train cost, late cards,
race, completion target, budget) found nothing: each was neutral or worse. A larger route
value did help at USA 2P, though: 0.9 read +22 against 0.6. The surface is bumpy (0.8 +14,
1.0 +3), and the gain came at a price on mini, where 0.9 read −20 and the optimum stays at
0.6 (0.2-0.5 all lose 10-23). Trading cars for points is cheap only while there are trains
to spare, and mini's 20-train supply leaves less.

### Kept: the route value at 0.9, scaled by the spare trains

`plan_route_value` 0.6 → 0.9, and `route_slack_share` (0.4). The discount applies in full
while the trains the fewest-car plan leaves spare are at least 40% of the board's supply,
and shrinks in proportion below that. Early in a USA game, with 45 trains and a 20-car plan,
it applies in full. It fades as the spare trains run out, and it fades sooner on mini.

New H6 vs the previous one: SPRT at `--elo1 10` accepted. Fixed-size: **+28 [+21, +34] at
USA 2P**, +0.4 [−3, +4] on mini 2P, +20 [+15, +25] at USA 4P. H6 now leads H5 by +212 /
+44 / +188 and H3 by +353 / +110 / +297, at 25.2 µs a decision.

### Dropped: scaling by the spare trains relative to the plan

The first form scaled by spare trains relative to the plan's own cost, `min(1, (trains −
cost) / cost)`. At USA it was better: +33, confirmed three times, and +27 at 4P. On mini
it cost 8-11 at every base value tried (0.75, 0.8, 0.9), so it fails the "no worse on mini"
bar every fold here has had to meet. Softer forms of it (`k × cost` with k = 1.5 or 2)
were worse on both maps. The spare trains as a share of the board's supply are a quantity
the board defines, and they read +27 / +0 / +20: clean on all three.

---

## 2026-10-18 — H6: a network is worth the points its routes score

**H6 is a new tier**: H5, plus a plan that chooses its network by the points its routes
score. SPRT at `--elo1 30` accepted it over H5 at USA 2P (observed score 0.725), and
`--elo1 10` accepted it on mini 2P and at USA 4P. Fixed-size estimates over 10,000 games
(seed root 101,000,000):

| | usa 2P | mini 2P | usa 4P |
| --- | --- | --- | --- |
| H6 vs H5 | **+177 [+170, +184]** | +45 [+38, +51] | +160 [+155, +166] |
| H6 vs H4 | +269 [+260, +278] | +76 [+70, +83] | +210 [+204, +216] |
| H6 vs H3 | +332 [+323, +343] | +108 [+101, +115] | +279 [+272, +286] |

It costs 25.4 µs a decision at USA 2P, no more than H5.

### Round 6, before it

Round 6 started from the H5 with the late plan. Late-plan stalls fell from 227 to 87 losses
in 2,000 games against H4, and in about 80% of H5's remaining losses H4 ends the game while
H5's tickets are open. At that moment H5's plan is usually one segment short (278 of 444
cases), with 11.8 cards and 8 trains in hand but not the colour it needs. Three ideas did
nothing:

- Banking tickets near the end, a bonus for a claim that completes one once the opponent is
  low on trains, measured +0.5 to +2.8. The convex plan value already favours nearly-done
  tickets.
- Steeper or later late-card schedules lost: −7 to −21 against weight 0.5 from 70% of the
  game.
- Re-tuning H5's own weights (race, budget, card spend, locomotive value) did nothing,
  within ±5. Opponents raise H5's ticket costs only 0.73 times a game, by about 3 cars, so
  there is little to gain from ordering claims around them.

Then one idea H5 does not have: plan for points.

### What changed (H6 only)

`plan_route_value` (0.6; raised to 0.9 and scaled by the spare trains in the next entry).
When the plan chooses its network, each free segment costs its
cars less 0.6 cars for every point it scores beyond par. Par is the points a car the board's
shortest routes pay, 1 on both maps, computed from the board. A 6-car route (15 points)
plans at 0.6 cars, a 5-car route at 2, a 4-car route at 2.2 and a 3-car route at 2.4;
routes of 1 and 2 cars cost their length.
Until now every tier chose the network with the fewest cars, so a ticket was connected
through whatever short routes made the shortest path. Route points grow much faster than
length, though, and the train supply is spent by the end either way, so the network worth
building is the one whose routes score. `steiner_cost` stays the fewest cars the tickets
could need. H6 prices its train budget by the cars of the network it actually plans
(`Plan::edge_cars`), which averaged 2.9 cars more than the minimum (13.0) in 75% of
decisions. Pricing the budget that way was worth +7 [+1, +13] on top.

Against H5, H6 scores 22 more route points a game (79 vs 56) and holds the longest route
twice as often (7.6 vs 3.8 bonus points). It gives back 11 ticket points, claims fewer and
longer routes (13.7 vs 15.9), and uses its trains (0.7 left vs 4.3), so it ends games H5
has not finished.

### Measured and dropped

- **The discount's shape.** Measured from H3's `min_points_per_train` (1.4) as the
  baseline, weights 0.1, 0.2, 0.4 and 0.8 read +44, +58, +81 and +163 against H5, with the
  peak at 0.8. Beyond that, 1.2 read +125, 1.6 +69, 2.5 −90, and 4.0 −68. Measured from par
  (1.0) instead, 0.6 was best twice (+172, +168), against +121 to +139 for 0.4-0.8. The
  surface is bumpy, because how cheap a 6-car route becomes matters a great deal.
  Measured from the board's own par it needs one constant, not two.

---

## 2026-10-18 — Late in the game H5 plans by its hand; blocking is not worth it even with perfect sight

Round 5 started from the H5 that spends its trains once its tickets are done. One smaller
gain is folded into H5. An oracle shows blocking cannot pay for the inference it would
need. Two more ideas measured nothing.

### What H5's losses said

Stalls still lose a quarter of H5's games against H4, and they account for most of its
blowouts: 169 of 1,500 games lost by 40 or more, typically with 13-24 cards in hand, trains
to spare, and one route short. During a stall H5 draws blind about 18 times in its last 24
decisions. A colour it needs shows face up 0.9 times per stall and a locomotive 0.3 times,
and it takes 90% of them, so better drawing cannot fix a stall. The plan has to change.
Inside one reviewed stall (seed 9,500,119), the plan waited on Helena-Seattle, six yellows
with one in hand, while two gray routes through Calgary cost two cars more and the four
whites in hand paid for one of them. A card weight of 0.3 finds that network; H3's 0.01
never will.

### Kept: late in the game, the network the hand can pay for

`late_card_progress` (0.7) and `late_card_weight` (0.5). Once the fastest seat has spent
70% of its trains, H5 chooses its plan's network with each draw priced at 0.5 cars instead
of 0.01. Every earlier attempt at card-aware planning priced cards the same way all game,
whether as H3's heavier weight, a big-hand trigger or a dry-colour price, and every one lost
or did nothing. Applied from halfway through, this one loses too (−5). Early in the game
the cards will come; late in the game they will not.

New H5 vs the previous one: SPRT at `--elo1 10` accepted. Fixed-size: **+25 [+20, +29] at
USA 2P**, +4 [+2, +6] on mini 2P, +5 [+2, +8] at USA 4P. H5 now leads H4 by +86 / +22 /
+53 and H3 by +178 / +58 / +132, at 26.7 µs a decision.

- The grid is a plateau. Threshold 0.6-0.8 with weight 0.1-1.0 read +5 to +27 at 1,500
  to 2,000 blocks, and the best cell's +27 was a winner's curse. Three settings confirmed at
  +19 at 5,000 blocks on a fresh root; 0.7 / 0.5 is the middle of them.

### Dropped

- **Blocking the opponent's tickets, bounded by an oracle.** Before building ticket
  inference, an experiment-only H5 was given the opponent's actual tickets. It priced
  taking a segment of their plan at what the detour costs their expected settlement.
  Priced on every claim it loses (−7, −34, −66 at weights 0.5, 1, 2). Gated as H4 gates its
  threat term, to track that is on its own plan or touches its own network, it reads +13 and
  +7. Perfect sight of the opponent's tickets is worth about +10, and inference would
  recover only part of that, so blocking is not worth building.
- **No new tickets while old ones are open and the opponent is close to the end.** It
  changed nothing (+0.6 to +2.4 across thresholds of 6 to 18 opponent trains), because the
  network model already declines those draws.
- **H5's inherited constants.** Nudging `min_points_per_train`, `contest_weight` and
  `endgame_train_fraction` moved nothing; the endgame fraction barely matters to H5 at all.
  Removing H4's opponent modelling from H5 costs −10, so it stays.
- **Not ending the game while behind.** When H5 ends the game it wins 87% of the time (672
  of 772). Of its 100 losses after ending the game, half were within 10 points, and it was
  behind in only half of those at the moment it ended the game, even judged on true
  ticket status, which H5 cannot see. At most about 2.5% of games are at stake, so this was
  not built.

---

## 2026-10-18 — H5 spends its trains once its tickets are done; three ideas that did nothing

Round 4 started from the H5 that races for the longest route. One smaller gain is folded
into H5. Three more ideas were tried and dropped, and a fourth was dropped after measuring
it.

### What H5's losses said

Against H4, two thirds of H5's losses end with H4 closing the game while H5's plan is
unfinished. That covers stalls, plans out of time, and plans "short of trains". The last
group looked like over-commitment, but tracing what first pushed a plan past the trains
shows 203 of 347 cases are H5's own final-round claims, points taken once the game is
already over. Before the final round it is keeps (74), opponents' claims (44) and H5's own
claims (26). The losing H5 seat ends with 5.1 trains unplaced, where H4's losing seat ends
with 1.8. Once every ticket is done H5 is usually far ahead: its settled lead is 60 points
on average, counting the opponent's open tickets as misses. Yet it went on to lose 28% of
those games (274 of 972), drawing 2.3 more ticket offers a game after its plan was done.

### Kept: free trains once the tickets are done

`finished_train_cost` (0 for H5). Once every held ticket is done, a claim is charged
nothing for its trains in place of H3's `min_points_per_train`. That charge exists to keep
trains for the plan. With no plan left, a train's only use is points, and a train still
unplaced when the game ends is worth nothing. Previously, at H3's rate, H5 would draw
tickets at 10 trains rather than claim a 6-car route for 15 points (the reviewed position
`with_its_tickets_done_h5_spends_its_trains_on_points`).

New H5 vs the previous one: SPRT at `--elo1 10` accepted. Fixed-size: **+23 [+20, +27] at
USA 2P**, +11 [+8, +14] on mini 2P, +21 [+19, +23] at USA 4P. H5 now leads H4 by +62 /
+10 / +52 and H3 by +150 / +48 / +136.

- Also refusing ticket draws once done hurts: −26 when applied at any train count, −22
  under 25 trains, neutral under 15. The free trains are the gain (+24 under 15 trains with
  tickets refused, +21 with them allowed). A threshold on trains turned out to be
  meaningless (18, 25, 32 and 45 played identically), because a plan only empties late.

### Dropped

- **Exact Steiner edge sets.** The plan's edge set comes from a shortest-path heuristic
  and its cost from the exact DP. Over 25,745 decisions the edge set needed more cars than
  the exact cost in 3.2% of them, by 0.04 cars on average. There is nothing to gain, so it
  was not built.
- **A time-aware filter on late keeps.** H5's tickets kept late net +10, +8 and +6 points
  each as the opponent's trains fall through 20, 12 and 8, and +1.5 still with the opponent
  on 7 or fewer. A filter could only prune that last band, so it was not built.
- **Pricing dry colours in the plan.** H3's card price, but with a steep extra charge for
  each draw past a threshold, so a segment whose colour has all but run out gives way to a
  payable alternative. Screening at 1,500 blocks read +16 at best (threshold 4 draws,
  weight 0.1). At 4,000 blocks it was −0.3, −2.1 and +1.7, and heavier weights lost up to
  −114. Every form of card-aware planning tried so far ends the same way. A heavier price
  also makes the plan flip between networks a little more often (0.08 to 0.15 times a
  decision at weights 0.01 to 0.3), but not enough to explain the losses.
- **Denying the rival's best trail extension.** This is a one-step lookahead on the longest
  rival trail: claiming the free segment that would lengthen it most leaves the rival its
  second best. It measured +0.1 to +1.6, because it almost never changes a decision, and it
  doubled the cost per decision.

---

## 2026-10-18 — H5 races for the longest route; re-planning a stall still loses

Round 3 looked at H5's losses. The longest-route race is folded into H5 as a smaller gain;
re-planning a stalled hand was tried and dropped.

### What H5's losses said

From 2,000 games against H4, 31% of H5's losses were clean, decided by route points (−8.6)
and the longest route (−7.2). The bonus matters more than that suggests: H4 held it in 59%
of games to H5's 45%. In 31% of H5's losses H4 held it alone and the margin was under its
20-point swing, and in another 170 games the bonus won the game for H5. H3's tiebreak for
it, 0.35 points a car for any claim touching an existing network, is worth +27 Elo to H5
by itself (setting it to 0 costs that much), so the bonus is worth pricing properly.

### Kept: the longest-route race

`longest_race_weight` (1.0) and `longest_race_spread` (0.4). Each decision computes this
seat's exact longest trail and the longest rival trail, and for each candidate claim the
trail it would leave, cached per segment. The claim is worth the bonus, plus the rival's
loss of it divided among the rivals, times the change in a logistic of the lead, at a
scale of `1 + spread × (my trains + the rival's)` cars. Early in the game the odds barely
move; with both seats down to their last few trains, a lead of a car or two nearly
settles it. The race replaces H3's tiebreak for H5: with both terms, play measured the
same as with the race alone (+14 vs +15).

New H5 vs old H5: SPRT at `--elo1 10` accepted after 1,200 blocks. Fixed-size: **+16 [+12,
+21] at USA 2P**, +7 [+4, +10] on mini 2P, +5 [+1, +9] at USA 4P. The new H5 against H4
reads +44 / +8 / +47, and against H3 +133 / +43 / +125. On mini, H5 is now ahead of H4 (it
was −2.5).

- The grid over weight (0.75-1.5) and spread (0.25-0.7) is a plateau, +17 to +29 against
  H5 at 1,500 blocks each. Its best cell, +28.6, read +15 on a fresh root: a winner's curse
  from picking the best of nine noisy cells. Weight 2 loses (−13), and a sharper spread
  (0.06) gains little (+6).
- **Cost**: +8 µs a decision, mostly the trail recomputed per candidate segment. H5 is now
  27.5 µs at USA 2P, beside H4's 25.5.

### Dropped: re-planning a big hand

Stalls are still a quarter of losses: a seat holding 10+ cards whose plan waits on a colour
that never comes. The idea was to plan with a heavier card weight once the hand reaches N
cards, so a network the hand can pay for beats a shorter one it cannot. Against H5, over
1,500 blocks each: card weight 0.1 gave +4 to +8 at N = 8, 10 or 12; weight 0.3 gave −16 to
+6; weight 1.0 gave −26 to −65. As for H3's card weight, a plan that buys payability with
route length loses the long routes' points and the contested highways. A big hand alone is
the wrong signal, and the card prices are summed per segment, which double-counts the
draws two segments of one colour share. Whatever fixes stalls has to know which segment is
stuck.

---

## 2026-10-18 — H5: a ticket costs its distance from the network

**H5 is a new tier**: H4, plus a ticket draw priced against its own network. SPRT at
`--elo1 30` accepted it over H4 at USA 2P twice: once for the toggle on H4, after 300
blocks, and once for the H5 tier, after 400 blocks, both on fresh seed roots. Fixed-size
estimates over 10,000 games (seed root 51,000,000):

| | usa 2P | mini 2P | usa 4P |
| --- | --- | --- | --- |
| H5 vs H4 | +27 [+20, +33] | −2.5 [−6.9, +1.8] | +41 [+36, +46] |
| H5 vs H3 | +130 [+123, +137] | +32 [+26, +38] | +111 [+106, +116] |

Across five USA 2P runs on different roots, H5 vs H4 read +26 to +31. On mini it is level
with H4: the network is rarely big enough there to make a late ticket cheap.

### What H4's losses said

From 2,000 H4-vs-H3 games, 65% of H4's losses were clean, with every ticket completed. Those
came down to ticket points (the winner had +10.9), the longest route (+5.5) and route points
(+2.3). Stalls were 25% of losses: H4 holding 11.6 cards and trains to spare, missing a
ticket because the game ended. H3's ticket-draw model is behind the first: it prices a draw
by the deck's mean ticket and refuses outright below 55% of the trains. It never knows
that a ticket whose cities its network already reaches costs nothing.

### What changed (H5 only)

`ticket_draw_network` (on for H5): every ticket the seat might be dealt (any it does not
hold, since it cannot know which its opponent holds) is priced at the cars from its network
and plan to the ticket's two cities, using one Dijkstra from the network. It is then settled
under the completion model, including what it does to the tickets already held. A ticket
the network already connects is worth its face value. The offer is worth its exact expected
best keep: the minimum whatever it costs, plus any further ticket worth keeping, over the
offer's order statistics. There is no train gate.

### Measured, kept and dropped

- **The gain is drawing late, and the whole model is needed for it.** Network pricing with
  H3's gate kept was −30 against H4. H3's model above the gate with network pricing below it
  was +13 (−20 head-to-head against the full model). Priced against its network, H5 draws
  fewer tickets early (1.4 a game above 25 trains, against H4's 2.2), when the network is
  small and tickets are dear, and more late. Per draw, the tickets it keeps net +15 points
  above 30 trains, +14 at 20-30, +11 at 12-20 and +8 below 12, where it draws 1.15 times a
  game and a third of what it keeps is already complete.
- Charging the draw for the second card the turn forgoes changed nothing (−0.1
  head-to-head). Dropped.
- **A higher completion target is not a gain.** At `plan_utilization_target` 0.85, H4 gains
  +24 against H4, and the network bot reads +36 against H4 rather than +28. Head-to-head
  against the network bot at the default it is +1 at USA 2P, −3 on mini and +10 at 4P: it
  exploits H4 rather than playing better. Dropped. It would also have needed a second field,
  because the shared one is H3's.
- A heavier static card weight still loses with H4's budget in place (0.03: −3, 0.1: −17,
  0.3: −91 against H4), so stalls need something targeted.
- Per game at USA 2P, against H4: it keeps 6.4 tickets rather than 4.8 and completes 5.9
  rather than 4.6, for +13 ticket points; it gives back 2 route points and 1 point of
  longest route, and ends with 3.1 trains rather than 1.6.
- **Cost: H5 is cheaper than H4**, at 19.6 µs a decision at USA 2P against 25.5 (20.1 and
  26.7 at 4P; 3.6 and 2.9 on mini). It holds 2.0 open tickets a decision against H4's 3.1,
  and four or more in 7% of decisions against 44%. The exact Steiner solve is exponential in
  open terminals, and tickets taken when they are nearly done keep that set small.

### Consequences

- `Tier::H5`. Rust's `Tier::ALL` is now the only tier list: `ttr_rust.tier_names()` feeds
  the registry's `TIERS`, which the bench, `ttr arena`'s default round robin, `ttr serve`'s
  opponents and the every-tier tests read. A tier from here on is a Rust change plus a
  description.
- H5 is behaviour `ce10c9e1…`, params `d0365309…`. `ticket_draw_network` reaches only H5's
  params_hash, and H0-H4 keep theirs.
- README ratings are refreshed with six tiers, H5 at 1634 / 1522 / 1611. On mini, H5 sits
  10 points under H4, inside both intervals.
- Tests: `h5_beats_h4`; `h5_draws_tickets_late_when_its_network_reaches_them`, a reviewed
  position at 10 trains where H4's gate is long shut; unit tests for the offer's order
  statistics and the plan's card shortfall.
- **Next**: stalls are still a quarter of losses, and H5's losses add tickets it ran out of
  trains for.

---

## 2026-10-18 — H4: off-plan claims pay for what they take

**H4 now beats H3**: +81 Elo [+75, +87] at USA 2P, +43 [+37, +49] on mini 2P and +77
[+73, +81] at USA 4P, over 10,000 games each (seed root 21,000,000, every rotation; at 4P one
H4 against three H3s). The old H4 scored +4, +14 and +1 in the same games. `ttr arena
--sprt h4,h3 --elo1 30` accepted after 100 blocks at USA 2P, and `--elo1 10` accepted on
mini 2P and at USA 4P. This is the first step of a ladder of stronger scripted bots for
Phases 5 and 6.

### What the losses said

From 1,000 H3 self-play games at USA 2P, tickets decide games. Losing seats keep as many
tickets as winners (4.8) and miss 1.2 of them, 16.6 points or a 33-point swing; 64% of
losing seats miss one, against 20% of winners. Blocked (unreachable) tickets are rare, at
1%. The misses are close, a median of 5 cars short. 68% of losses go to the seat that did
not end the game, which finishes with 3.4 trains and 9.9 cards.

Stepping through losses with `explain` turned up two habits. Counting them:

- **Off-plan claims that eat the plan's trains.** H3 charges every car a flat 1.4 points.
  Over 600 games, 25% of seats made an off-plan claim that left fewer trains than their
  plan still needed. They won 30% of games against 57% for the rest, and 99% of the losers
  among them missed a ticket. In seed 7,000,000, two tickets worth 39 needed 12 more cars
  with 24 trains left. H3 spent 17 of those trains on routes no ticket used, each of which
  out-scored a blind draw on route points alone, and lost 39-137.
- **Off-plan claims that spend the plan's cards.** Gray cannibalization covered only gray
  routes. In seed 7,000,009, H3 held five blacks, one short of the 6-black El Paso-Los
  Angeles that would finish two tickets worth 37, and spent all five on Montreal-Sault
  St. Marie.

### What changed (H4 only)

- `plan_budget_weight` (1.0): an off-plan claim is charged the expected ticket settlement
  its trains cost the plan, under `completion_odds`, the model the ticket decisions already
  use: `2 × live points × (odds(plan cost, trains) − odds(plan cost, trains − cars))`. That
  is nearly nothing with trains to spare and dominant once they run short.
- `plan_card_spend_weight` (1.0): it is also charged the cards it spends that the plan
  would have used, meaning the increase in the plan's card shortfall with locomotives and
  gray demand included, at one car of plan progress each.

### Measured, kept and dropped

- **The weight hardly matters.** Budget weights 0.5, 1, 2 and 3 were all within noise (+84
  to +90 in one round robin). The term's job is to stop off-plan claims while the plan is
  tight, not to rank them finely. It is kept at 1.0, the completion model's own rate.
- **The card term alone is +50.** On top of the train term it adds +4.3 [+2.7, +5.9] at
  USA 2P and is neutral on mini 2P (−0.5) and at USA 4P. It is kept: it is the same idea,
  and USA 2P is where the web game is played.
- **H4's opponent modelling still pays a little.** On top of the budget it adds +4 at USA
  2P (50.6% head-to-head over 10,000 games), +10 on mini 2P, and nothing at USA 4P. It is
  kept.
- **Cost**: 23.6 µs a decision at USA 2P (old H4 22.6, H3 16.6), 25.2 at 4P, 2.7 on mini.

### Consequences

- **`params_hash` is tier-aware.** It is part of an agent's key in both stores, and adding a
  field moved every tier's hash, H3's included. That would have orphaned every game and
  rating recorded against the anchor; `ttr serve` refuses to replay such a game. Under
  `PARAMS_VERSION` 3, a tier's canonical text carries version 2's fields plus only the later
  fields it reads. H0-H3 keep `17df54a5…`, H4 becomes `0d41ae8d…`, and `ttr_rust.params_hash`
  now takes the tier.
- H4's behaviour hash moves from `c8846dd9` to `3099a56f`. The probe set cannot tell a
  card weight of 0 from 1 while the train term is on, because its 20 games never reach a
  position where the card term decides. The two still differ by `params_hash`, and in 10% of
  arena games.
- **`ttr arena --sprt` works above two seats.** The challenger takes one seat and the
  incumbent the rest, and a game scores the challenger's pairwise results against the
  incumbent seats. At 2P that is the same score as a head-to-head.
- The README ratings are refreshed (default arena, seed root 0): H4 reads 1593 / 1531 /
  1568, with a cost column added.
- Tests: `h4_beats_h3` replaces `h4_is_not_worse_than_h3`; the two reviewed positions are
  regression tests; and `fields_added_for_one_tier_leave_the_others_hashes_alone` covers the
  hash rule.

---

## 2026-10-18 — CI cut to one end-to-end job

At the user's request, so keeping CI green does not slow agents down this early. CI had
been red on `main` since the Modal merge, all because of one test that matched help
text Rich colours under GitHub Actions. Seven jobs (lint, rust, typecheck, test-fast,
web, test-rl, nightly) became one, `e2e`, on pushes to `main` and on PRs, with no
schedule. It builds `ttr_rust` and the web client, then runs
`test_a_full_game_through_the_api` (USA vs H3 and H4, mini vs H3; about 12 s locally),
which covers the engine, the heuristics, the server, the play store and replay together.
Everything else still exists and runs locally: pre-commit (ruff, clippy, the generators'
`--check`), `make test`, `make rust-test`, `make type`, `make rust-sweep`, `npm test`.

---

## 2026-10-18 — H3 reads 1500, not 0

**Departs from PLAN.md §11** ("anchor H3 = 0"). H3 is still the anchor, pinned by its
behaviour hash; what changed is the number it reads. A competent heuristic sitting at 0,
with everything below it negative, reads strangely to anyone who knows chess ratings,
so the scale is now offset to look like one.

**Why 1500.** It is the Glicko/Lichess starting rating, the conventional "unknown,
average club player". With H3 there, the measured ladder lands where chess intuition puts
it: random play at 140 (USA 2P) to 637 (Mini 2P), near USCF's floor of 100; H1 around
700-900, a rank beginner; H2 around 1350. §11's predicted ISMCTS (+350) and R2 target
(+700 to +900) become roughly 1850 and 2200-2400, which reads as "master". 1200 would
put random play below zero on USA (−160); 2000 would call an agent a person beat 123-4 an
expert.

**What it is not.** The numbers feel like chess numbers but are not chess strength. TTR
has far more luck than chess, so its spreads are compressed (Mini's most of all), and a
rating means something only within a configuration's pool. The 400-points-is-10:1 scale
was already chess's and is unchanged.

**How.** One constant, `eval.stats.ANCHOR_ELO = 1500`, added after the fit's existing
shift. The `N(0, 400²)` prior acts on the unshifted parameters, so it pulls exactly as
before; every difference, interval width and SPRT bound is unchanged. Absolute ratings
lose their plus sign (CLI and web); differences keep theirs. The leaderboard protocol
carries `anchor_elo` so the client never hardcodes the number.

**Stored ratings.** `results.db` schema 1 → 2. Opening a v1 store shifts every
`rating` row's `elo`/`lo`/`hi` by +1500 in one transaction (`store.MIGRATIONS`). That is
exact, since v1 rows were anchored at 0, and it runs once. A build still on schema 1 then
refuses the migrated store, which is the version guard working as intended. Changing
`ANCHOR_ELO` again is a schema change too, with a migration that shifts by the difference.

---

## 2026-10-18 — H3 moves: the plan follows the cards

**The anchor moved, on purpose.** PLAN.md §11 meant H3 to be the Elo zero for the
project's lifetime, with tuning done as new agents rated against it. H3 was not strong
enough to be that bar, so H3 itself changed instead. Every rating recorded before this
entry is on the old scale.

### Why

A person beat H3 4-123 on USA 2P (seed 1120284448765548802). From mid-game, four of its
five tickets hinged on joining two halves of its network, and two ways of doing it cost
the same 11 cars. The plan's tie went by city order to Duluth-Helena (6 orange) and
El Paso-Oklahoma City (5 yellow). That needed nine more orange, yellow or locomotive
cards, while the 33-card draw pile held eight; the rest sat in the discard pile, which never
came back because the pile never ran dry. The other network (Oklahoma City-Santa Fe,
Santa Fe-El Paso, Denver-Santa Fe, Denver-Helena) was payable from its hand plus two blues
that sat face up for the whole second half. H3 drew blind on 8 of its last 10 turns and
ended holding 12 cards and 12 trains. Not a fluke: in 1,000 H3 self-play games, 44% of
seats ended missing a ticket while holding 10+ cards.

### What changed (H3 and H4; H2 untouched)

- **The plan prices cards** (`plan_card_weight`, 0.01 cars per draw). The edge set is
  chosen with each free segment costing its cars plus the draws until this seat could pay
  for it: face-up cards first at one draw each, then blind at the ratio of unseen cards to
  unseen cards of that colour or locomotives, locomotives in hand counting toward
  everything, a gray route at its cheapest colour. At this weight a car outweighs dozens
  of draws, so in practice cards break ties between equally short networks. `steiner_cost`
  stays the exact car count, so the train budget and every ticket decision are unchanged.
  The edge set follows the cards (`Plan::follow_cards`); it is recomputed only when the
  prices or the board moved.
- **The last turn is the last turn.** Once the final round starts, a draw scores 0,
  tickets are ruled out (`final_turn`), and a claim scores its route points plus twice
  the value of each held ticket it completes, plus the longest-chain tiebreak. The old H3
  valued that turn like any other and drew whenever a blind card out-scored its best route.

### What was measured and dropped

Head-to-head, new vs old H3 in one build: with both changes off, H2-H4 reproduced their
recorded behaviour hashes exactly, so "off" *was* the old anchor.

- **A heavier card weight loses.** At 0.3-0.5 it costs 8-70 Elo: the plan strings short,
  cheap-to-pay routes together (route points 61 to 54 per game, since route points are
  convex in length) and stops contesting the highways its opponent needs. That
  opponent's ticket points rose from 26 to 33.
- **Guessing when the game will end loses.** I tried estimating turns left from the
  fastest opponent's trains at an assumed pace, calling a plan unfinishable when it
  needed more turns than that, then cashing in (cards devalued, trains free). Against old
  H3 at USA 2P, 4,000 games each, each piece was neutral or negative: −1 to −4 for the
  trigger and the turn test, −5 more for devaluing cards, −5 more for free trains. Final-turn
  scoring alone was +18. The asymmetry explains it: abandoning a finishable ticket costs
  twice its points, while failing to spend leftover cards costs a few route points, and any
  estimate of turns left errs on the costly side somewhere.
- **Card-aware planning is a two-player gain.** Alone it is +26 at USA 2P but −12/−21 at
  USA 4P/5P. At more seats H3 gains about a point while each opponent gains 1.5, from the
  face-up row it refreshes for them and the highways it no longer takes. 0.01 is the
  compromise: positive against old H3 everywhere, largest where the web game is played.

New H3 vs old H3, fresh seeds (seed root 5,000,000), every rotation played; the last
column is the share of the new H3's seats that ended missing a ticket while holding 10+
cards (old H3 self-play: 45% at USA 2P):

| configuration | games | Elo vs old H3 [95% CI] | stalled seats |
| --- | --- | --- | --- |
| usa 2P | 10,000 | **+36** [+30, +43] | 21% |
| usa 3P | 9,000 | +20 [+13, +27] | 25% |
| usa 4P | 10,000 | +12 [+6, +19] | 17% |
| usa 5P | 10,000 | +7 [−1, +15] | 17% |
| mini 2P | 10,000 | +12 [+6, +18] | 8% |
| mini 3P | 9,000 | +11 [+5, +17] | 7% |
| mini 4P | 10,000 | +20 [+13, +26] | 5% |

The reviewed game, replayed from the stall with the new H3 against the person's recorded
claims: H3 builds the other network, completes all five tickets and loses 119-123, not
4-123.

### Consequences

- **Every heuristic is a new identity.** H3 `5b906156` → `1e84ef3c`, H4 `1fa8740e` →
  `c8846dd9`, H0-H2 play unchanged. A new field means `PARAMS_VERSION` 1 → 2, which moves
  every agent's `params_hash`, so stored arena results and stored games against any bot
  no longer match the bots this build plays. `ttr serve` refuses to rebuild such a game
  (`replay_mismatch`); re-run the arena rather than mixing scales.
- **Cost.** H3 goes from 10.5 to 17.5 µs per decision at USA 2P (11.8 → 19.3 at 4P, 1.4 →
  2.1 on mini), single-threaded: the price of re-choosing the network as the cards move.
  That is still under the 26 µs once accepted, but the Phase 5 rollout budget is now
  proportionally tighter.
- **Ratings refreshed** (README): H2 is now −156 at USA 2P (was −100), −132 on mini 2P,
  −142 at USA 4P; H4 is level with H3 at 2P and −20 at USA 4P.
- **Tests:** the reviewed position as a regression test (`h3_plans_the_network_its_cards_can_pay_for`);
  `on_its_last_turn_h3_claims_whenever_it_can` over every map and seat count, which the old
  H3 fails on its first game; card-price unit tests; the glossary gained
  `tickets_finished` and `final_turn`.

---

## 2026-10-18 — Phase 4.3 follow-up: train pieces are not cards

Playing H3 on USA (game `48deeca390e6ddff`), the user claimed Helena-Seattle with their last
6 pieces while holding 6 cards, read the cards as "6 trains", and took the final round that
followed -- and a last turn with no claim -- for bugs. A review found the engine and the
final-round rule right: the client let a supply of plastic trains and a hand of cards with
railcars on them share one word. Now:

- **Pieces are labelled as pieces** wherever the supply shows: "6 of 45 train pieces left"
  beside "6 cards in hand" over your hand, "Train pieces" in each seat panel (red at the
  trigger or below, with a tooltip saying they are not cards), "pieces to go" on tickets, and
  the glossary's `trains`.
- **The claim picker says what a claim takes**: "Takes 2 of your 6 train pieces, leaving 4."
  When it leaves 2 or fewer before the final round: "This starts the final round. Uses your
  last 6 train pieces: everyone, you included, gets one more turn, and you will have none
  left to claim with."
- **The prompt names only the moves the server allows**, and when train pieces rule out
  every open route it says why: "No route can be claimed: you have no train pieces left."
- **The log**: "Edwin has no train pieces left: everyone gets one more turn." -- "no", not
  "0", which the body font draws as a small o (see GOTCHAS).
- **The threshold is the engine's**: `board_data` and `Board` carry `end_trigger_trains` (2),
  so the client warns by the engine's constant, not one of its own; a test plays games and
  checks that the final round starts exactly there.
- The status bar no longer clips the speed control when the prompt is long.

Checked in the browser on a copy of the play store with that game cut back to just before
the claim: the warning, the last turn's prompt, the log line and the review read as above,
and the game replays to the same 123-4.

---

## 2026-10-18 — Phase 4.3: the web client

Complete, and merged with 4.1-4.2. `make web` builds a Svelte + TypeScript client that
`ttr serve` serves: a board in the physical game's style with original art, a lobby, play
against any bot, spectating with each decision's reasoning, a review scrubber, a profile and
a leaderboard. The user signed off on the board's look before any screen was built. What is
left of Phase 4 is the user's own games against H3 and H4.

### The board

- **Layout data:** `data/layout/{usa,mini}.toml` -- each city's real latitude and longitude
  (mini's taken from usa.toml), cosmetic nudges, plaque placement, per-route bends and the
  decorations -- and `tools/gen_layout.py` (`make layout`, `--check` in pre-commit and the
  tests), which writes everything the client draws: the frame and score track, city
  positions, **every car space of every track**, and a basemap. The client only draws.
- **Geography:** Natural Earth 5.1.2 (public domain) -- land, lakes, rivers, borders and
  mountain ranges, the last drawn as peak glyphs -- downloaded into a cache outside the repo,
  pinned by SHA-256, clipped, projected and simplified. One Lambert conformal conic per map
  (USA: centre 39 N 96 W, parallels 33 and 45; mini: 41 N 110 W, 35 and 47). The basemap is
  keyed by its inputs, so `--check` is offline and editing a nudge never needs the network.
- **Car spaces flex in length** (34-56 board units): at real geography USA's routes have
  128-363 km per car, so uniform spaces either do not fit the tight routes or leave the long
  ones as dashes. Where a city's routes leave it close together, each starts far enough out
  to clear its neighbours (from the angle between them), rather than overlapping at the hub.
- **The generator checks the drawing** and fails on crowding: car spaces on each other or on
  a city, plaques on a car, a city, each other or off the map, tracks without room. Both
  maps are clean. The bends, nudges and plaque positions were found by a throwaway search
  over that same check (fewest problems, then the smallest offsets and bends), finished by
  hand and reviewed by eye; the search is not kept, the TOML is the data.
- **The look** (original throughout; photos of the published board were a style reference
  only, never saved): an oxblood frame with the 100-square score track, parchment land with
  water-lining along the coasts, routes as rounded car spaces in the card colours with a
  symbol per colour for colour-blind players, doubles as parallel chains, closed halves
  ghosted, cities as ringed dots with plaques. A claimed route is a raised train in the
  owner's colour -- glossy, ribbed, coupled and shadowed -- because a flat drawing has no 3D
  plastic to tell it from unclaimed spaces of that colour. Train cards (a railcar per
  colour, the locomotive on all eight) and tickets (a small map of the board) are original
  art too. Fonts are OFL (Alegreya, Alegreya SC, Alegreya Sans, Rye), bundled.

### The client

- `web/src/api/protocol.ts` is generated from the server's schema (`npm run types`); CI
  regenerates it and fails on a difference. Boards come only from `/api/boards/{map}`, joined
  to the layout by city pair, colour and length, the server's siblings checked -- tested on
  both maps' real payloads, mini's engine order included.
- **`GameSession`** shows a game at the viewer's pace: moves arrive as fast as the bots make
  them and are queued, so the legal actions offered are always for the position on screen.
  A move unanswered for 5 s reconnects for a fresh snapshot (`act` is idempotent on its
  ply). Pacing, acting once per ply, reconnection and the end are unit-tested with fake
  timers.
- **Screens:** the lobby (a name, a game against any bot -- rated with a random seat, or
  unrated with a chosen one -- two bots to watch, games to resume and review); the game
  (the board fitted to the window, the opponent's public seat, the face-up cards and piles,
  your hand and tickets with their remaining cost, the bot-parity panel; claim by clicking
  a route and choosing a payment; draws, ticket draws and keeps offered only as the server's
  legal actions; bot moves animated at a chosen speed; a plain-English log; the score
  breakdown at the end); spectating (both hands and tickets, each decision's reasoning, play,
  pause, step); the review (a scrubber with everything revealed, stepping by move or by bot
  decision, the candidates' terms drawn as bars on one scale, the glossary on hover,
  `?at=N` in the address); the profile and the leaderboard.
- 4,700 lines of Svelte and TypeScript, 35 vitest tests; the production bundle is 135 kB of
  JavaScript (46 kB gzipped) and 39 kB of CSS, plus fonts.

### Integration

Built against a throwaway export of the 4.2 branch (`git archive` into scratch space, its
own environment and play store) until the user said the server was ready; then merged. After
the merge the types regenerated byte for byte and the board payloads matched the fixtures.

| 4.3 exit criterion | result |
| --- | --- |
| a full game on both maps against the real server | USA vs H3 (141 plies) and mini vs H4 (62 plies), rated, through the client's own session |
| review shows every bot decision's breakdown | 68 of 68 decisions (USA), 31 of 31 (mini); one an endgame tie at 0, now labelled a tie |
| spectating runs live | H2 vs H4 on mini, H3 vs H4 on USA, paced, paused and stepped |
| `svelte-check`, `vitest` and the build green in CI | green locally; the CI job is in place but has not run (nothing pushed) |
| the user's sign-off on the look | given 2026-10-17, before the screens |

The full games were played by a script driving the page's session -- the path every button
takes -- not by hand; playing for real is the user's half of the Phase 4 exit.

### Open

- City plaques are about 9 px on a laptop-sized board: legible, small. Enlarging them means
  re-placing them.
- A few long northern routes (Duluth-Helena, Helena-Winnipeg) read as dashed: real geography
  gives them more room than the physical board's distortion would.
- The dev machine's nvm default is Node 22.3, too old to build the client: `nvm install 24`.

### Next

The user plays H3 and H4 on both maps: the Phase 4 exit (lose to H3 at least once), and the
first look at where the heuristics are weak.

---

## 2026-10-17 — Phases 4.1 and 4.2: the engine bindings and the game server

Complete. The heuristics explain their decisions through the scorer that makes them, and
`ttr serve` hosts play, spectating and post-game review over a play store every game
rebuilds from. The Svelte client (4.3) is a parallel session; its integration waits on
this branch being merged.

### 4.1 -- engine additions

- **`explain` is a trace sink, not a second scorer.** `heuristic/trace.rs` defines a
  `Sink` the scorer reports to: each candidate, its additive terms (in points), the facts
  behind them, a rule where one decided, and the total -- the very number the decision
  compared. `act` passes `Silent`, whose empty methods compile away; `explain` passes a
  `Recorder`. Both run one `decide`, so `explain` returns `act`'s action and leaves the
  plan cache and H0's stream exactly as `act` would.
- **H1's cascade is written as a priority** (`rule * 100 + value`, highest wins, ties to the
  lowest id), so its explanation is what it compared rather than a story about it. Same
  rules, same order; its behaviour hash did not move.
- **Bindings:** `Heuristic`, `Explanation`, `Candidate`, `DecodedAction`;
  `Game.decode_action` (from a new `ActionSpace::decode`, which `to_string` now uses);
  `State.offer`, `discard`, `ticket_progress` (the encoder's own per-ticket remaining cost,
  `obs::ticket_costs`), and `board_data(map)`. Two more than the plan listed, so Python
  re-derives no rule: `State.claim_payment` (the canonical payment, for "3 blue + 1
  locomotive") and `State.ranks` (`scoring::competition_ranks`, which the arena now uses
  too). The stub types six existing accessors as the `bytes` they return (GOTCHAS).

| exit criterion | result |
| --- | --- |
| explain's argmax = act, 10k positions, both maps, H1-H4 | 10,000 per (map, tier), 80,000 in all, an `act` agent and an `explain` agent in lockstep: same action at every one, the explanation's first candidate is it, candidates are exactly the legal actions in decision order, terms sum to the total (`tests/explain.rs`, 3.4 s). Reversing the tiebreak or dropping one term fails it |
| every behaviour hash unchanged | H0 `5c62d98f`, H1 `2cd42911`, H2 `f7411bec`, H3 `5b906156` (the anchor), H4 `1fa8740e` -- recorded before the change and now pinned (`no_tier_plays_differently_by_accident`) |
| stub test green | yes, with the four new classes in it |
| no rules, hash or corpus change | `state_hash`, the rules and `OBS_VERSION` untouched; the golden-corpus prefix reproduces |

### 4.2 -- the server

- **`agents/registry.py`** is now the one place a spec becomes a player: `h0`-`h4`,
  `h3@file.toml`, and `ppo:path` parsed with a seam behind it (building one says Phase 6;
  nothing imports torch). `eval/arena.py`'s copy of the parser is gone.
- **`ui/web/`:** `protocol.py` (Pydantic, the source of truth; `protocol.schema.json` checked
  in with `make protocol` / `--check` in pre-commit and the suite), `views.py` (seat,
  spectator and review views; decoded actions; the plain-English log), `store.py`
  (`runs/play.db`, SQLite WAL, versioned, SQL kept to what Postgres also runs),
  `games.py` (the `GameService`), `ratings.py`, `glossary.py`, `app.py` (REST, the game
  socket, the built client or a placeholder). docs/WEB_PROTOCOL.md describes it.
- **The store first, memory second.** A move is checked on a copy, appended to the store,
  and only then made. A game not in memory is rebuilt from seed and moves, each bot asked
  for each of its past decisions and required to give the recorded answer; a bot whose
  identity or answer changed is `replay_mismatch`. A new game is loaded through the same
  rebuild, so there is one way a live game comes to exist.
- **Ratings:** `eval/leaderboard.py`'s fit is split into `tabulate` + `rate`, and
  `fit_with` adds external games -- rated human games, each its own block, a person by
  player id, a bot by its identity -- to a configuration's arena games on the H3 = 0 scale.
  `fit` is bit-identical to before (ratings, intervals and seat scores compared on a
  720-game store against the previous code).
- `ttr serve` (uvicorn; `websockets` joins the `web` extra), `make serve`, CI's fast job
  installs the `web` extra. `ui/terminal/` and `ui/render/` are deleted.

| exit criterion | result |
| --- | --- |
| full games through the API on both maps | USA vs H3 and H4, mini vs H3, with a scripted person; each replays from its revealed seed to the same scores. Also against a real uvicorn server over WebSocket |
| a restart mid-game rebuilds and continues | two restarts mid-game end exactly as the uninterrupted game (actions, scores, final view); a game the store left on a bot's move carries on; a tampered bot move is reported as `replay_mismatch` |
| duplicate and illegal `act` handled | duplicate -> `ack` with `duplicate: true`; `stale_ply`, `future_ply`, `illegal_action` (the engine's reason), `bad_message`, `not_your_turn`, `spectating`, `game_over` |
| masking test, >= 1k positions x seats x maps | 1,000 positions per map from H3-vs-H3 and H3-vs-H0 games, both seats: view and decoded legal moves identical on a resampled infoset; most resamples change the omniscient view, so the comparison is not vacuous. An opponent's hand or the deck's composition in a seat view fails it. Tickets and offers, which the sampler does not resample, are asserted directly, and the log for an opponent's blind draw or keep names no card or ticket |
| no seed before the end | every REST response and socket message of a game is searched for the seed in decimal and hex; it appears first in `over` |
| human games rated on the H3 = 0 scale | rated games put the person on the leaderboard and profile with an interval; unrated ones do not count; with an arena store, H2 is one competitor across arena and human games |

### Decided here, open to objection

- **Protocol departures from the §14.2 sketch** (docs/WEB_PROTOCOL.md lists them): `POST
  /api/games` names its `mode` and needs a `player_id` (`POST /api/players` first); rated
  games refuse a chosen seat; the socket adds `ack` and `error`; seeds are decimal strings;
  a spectated game starts on its first spectator; the board's `layout` is the client's
  file passed through, not re-keyed onto engine segment ids. Extra endpoints: meta,
  glossary, players and profiles, leaderboard, game lists.
- **Opponents are an allowlist** (`ttr serve --agents`, default h0-h4): a spec can name a
  parameter file, and a public server must not read files on request.
- **No interval below two seed blocks.** One block resampled is the same game each time,
  so a one-game rating would show a zero-width interval (GOTCHAS).
- **Not built:** accounts and seat tokens -- anyone holding a play game's id can open its
  socket and play the person's seat. Harmless on a local server, and the first thing the
  public deployment needs.
- `obs_version` is stored with each game but not required on rebuild: the heuristics do
  not read observations. Contract, rules and data hashes are required.

### Next

Merge, then 4.3 integrates its screens against this protocol (a hand-over note is in the
session group's shared notes). Phase 4's exit is the user's: full games against H3 and H4
on both maps, a rating with an interval, and a loss to H3.

---

## 2026-10-17 — Plan revision 2: Phase 4 becomes the web client

At the user's direction, Phase 4 is a web client instead of a terminal one: a terminal is a poor
way to play a game whose state is a map. The user wants to measure the heuristics against
themselves (an average-to-above-average player) and catch degenerate decisions before H3/H4 become
the RL initialization and benchmark, and later to open the client to the public to rate the bots
against people and collect human games as supervision data. PLAN.md §14.2 has the design; the
superseded Phase 4, §12 and Phase 8 text is marked in place.

Decided with the user:

- **Svelte + TypeScript, built by Vite**, served as static files by FastAPI; Node at build time
  only. Replaces §12's "one static HTML file, no npm".
- **Scope:** USA and mini, 2 players, plus spectating bot-vs-bot games with everything visible.
  Not now: 3-5 players, phone layouts.
- **Assistance is bot parity** in every rated game: the UI shows the public information the bots'
  observation holds (known opponent cards, discard and unseen counts, ticket progress and
  remaining cost), so a rating measures strategy rather than memory.
- **Review:** a post-game scrubber with all hidden information revealed and each bot decision's
  candidates broken down by term. Not now: move flagging, same-deal comparisons, live reasoning.
- **The look follows the physical board.** The user asked for it to look like the board game
  itself. It will, in style -- vintage map, coloured car spaces, score track around the edge --
  with original art: the published artwork is copyrighted, so photos of it are a style reference
  only, never committed, embedded or traced, and the public site needs its own name and logo.

Decided here, open to objection: server-authoritative play with no hidden information in the
browser, tested by comparing a seat's view of a state with its view of a resampled infoset; the
play store (`runs/play.db`) as the source of truth, every game rebuilt from seed and actions with
each bot re-asserting its recorded moves; one scorer with an optional trace sink for the
heuristics' explanations, never a second scorer; human games rated in the same Bradley-Terry fit
as the arena's, H3 = 0; a random human seat in rated games, because first-player advantage is real.

Checked while planning: `usa.toml` lists segments in engine order and `mini.toml` does not (the
generator canonicalizes mini), so the client reads the engine's `board_data`, never the TOML.

### Next

Phase 4.1 (engine additions) and 4.2 (server) in one session, 4.3 (client) alongside it in another,
starting with the board's look for the user's sign-off.

---

## 2026-10-17 — Cleanup: `oracle-v1` retired, the Python-migration scaffolding removed

For faster iteration, as asked: less code, one implementation of everything, shorter
checks. Net −4,170 lines (4,780 deleted, 610 added) and two binary fixtures; the full
`#[ignore]` sweep set runs in under 2 minutes (113 s with the build), from 7-10.

### Removed

- **The `oracle-v1` differential** -- the frozen-build git dependency, `tests/oracle.rs`,
  the `Engine` trait and macro that abstracted over two builds, `diff.rs`. It served its
  purpose through the 3.2 rewrite; it already skipped the features `OBS_VERSION` 2 changed
  and would diverge further with every observation change; and its sweep, mostly the old
  build's slow encoder, was most of the verification time.
- **The replay module** (`replay.rs`, a byte-compatible port of Python's replay format),
  its 84 frozen replays, their tests and generator. Nothing used it; the corpus already
  replays 14,000 recorded games from seed + actions, and `VecEnv.finished_games()` is the
  game record when one is needed.
- **The contract vectors** (written by Python as the cross-language contract), their test
  and their byte-for-byte generator. The golden corpus depends on every value they pinned;
  the one independent reference, upstream PCG32's demo vector, was already in
  `tests/rng.rs`.
- **The Python board** (`ticket_to_ride/data/board.py`, `board_gen.py`, `rawmap.py`), a
  second copy of the board data with its own distance tables, its tests, and the Python
  half of `tools/gen_board.py`. `ttr map` reads `ttr_rust.board_summary()` now;
  configuration lists come from `ticket_to_ride.engine.configurations()`. `msgspec` is no
  longer a dependency.
- Python-history comments in module headers, and every reference to the above in CI,
  pre-commit, the Makefile and the docs.

### Simplified

- **The corpus tooling** (`crates/ttr-tools/src/corpus.rs`, 913 → ~560 lines) uses
  `ttr_core` directly, and keeps **one observation digest per game** (format 2) instead of
  discrete and continuous halves, a split that existed only for the cross-implementation
  1e-6 tolerance. Re-signed only after checking every header, chain, score, winner and
  recorded action against the format-1 files: identical in all seven.
- The PPO spike's rollout is its own class (lint, and readability).

### Kept

The golden corpus, the naive in-crate references (`naive_graph`, `naive_legal`,
`naive_obs`), mutation testing, the encoder cache and its check -- the self-checks that do
not depend on a second build.

---

## 2026-10-17 — Phase 3.4: the RL additions to `VecEnv`, and a PPO spike that learns

Complete. A throwaway PPO on TTR-mini 2P beats uniform random 99.2% and H1 99.6% after 2M
learner steps (1,000 evaluation games each, both seatings), with `mask_violations == 0`,
in **21.5 s on MPS** (93.8k learner steps/s; CPU: 25.8 s, 78.2k). It had already passed
both bars at 300k steps.

### Kept: the `VecEnv` additions

- **`assign(env, seats)`**: each seat `"learner"` or `"h0"`..`"h4"`. Scripted seats move
  inside Rust (in parallel across envs) after every `step` and `auto_reset`, so every env
  is finished or waiting on the learner -- Python never loops over opponents. Heuristics
  are re-seeded from each new game's seed; an assignment outlives resets.
- **`returns(out)`**: finished games' returns (`scoring::returns`), zero otherwise; read
  before `auto_reset`. **`final_scores()`** likewise.
- **`ticket_status(out)`**: every seat's tickets as not held / open / complete -- the
  auxiliary targets (my completions at the end; opponents' true tickets at any time; the
  margin comes from `final_scores`).
- **`finished_games()`**: `(env, seed, actions)` per finished game, enough to replay it
  (§9), with `track_history=True`.

### Throwaway: `ticket_to_ride/rl/ppo_spike.py`

MLP 1169 → 256 → 256, masked categorical policy and value head, PPO (2 epochs, 4
minibatches, clip 0.2, entropy 0.01, lr 3e-4), GAE λ 0.95 with γ 1 and the terminal return
as the only reward. 256 envs × 64-step rollouts; learner in seat `i % 2`, opponents H0 and
H1 by env. Evaluation is greedy.

| | run | learner steps/s | vs H0 | vs H1 | mask violations |
| --- | --- | --- | --- | --- | --- |
| MPS | 2M steps, 21.5 s | 93.8k | 0.992 | 0.996 | 0 |
| CPU | 2M steps, 25.8 s | 78.2k | 0.998 | 0.988 | 0 |

At this network size MPS is only 1.2x the CPU: the loop is bound by per-step overheads
(small batches through Python and torch), not by the environment, which runs at ~1M
env-steps/s. Phase 6's bigger nets and batches are where MPS should earn its keep.

### Two bugs the spike found

- **`terminal_flags()` returns `bytes`**, not a list: PyO3 hands `Vec<u8>` back as
  `bytes`, and `np.array(b"...", dtype=bool)` is one scalar `True` -- every env looked
  finished on every step, so the first runs "trained" on nothing and evaluated to exactly
  0.5. The stub claimed `list[int]`; it says `bytes` now (also `current_players`). (GOTCHAS.)
- **`Categorical.sample()` on MPS returned a masked action** -- an illegal move the engine
  refused (`IllegalAction`). Sampling is Gumbel-max over the masked logits now, which cannot
  pick a -1e9 logit on any device; `mask_violations` is counted and 0.

### Exit criteria

| criterion | result |
| --- | --- |
| beats random ≥95% within 2M steps | 99.2% at 2M (MPS); both bars passed by 300k |
| beats H1 on mini | 99.6% |
| `mask_violations == 0` | 0 over every run |
| steps/s measured | MPS 93.8k, CPU 78.2k learner steps/s; Modal GPU not measured (it waits on the spend-limit question, 3.3) |

What it does not show: anything about H3/H4, or about USA. H1 is a weak bar (−545 Elo on
mini), and mini is small; Phase 6 is where strength gets measured.

### Next

Phase 6 is re-planned from these numbers (PLAN.md §14.1): the environment is not the
constraint, PPO learns on this observation quickly at mini scale, and MPS needs larger
batches than the spike's to beat the CPU by much.

---

## 2026-10-17 — Phase 3.4 re-plan note (before starting)

PLAN.md asks for this first. What 3.1–3.3 changed for 3.4, and whether it changes 3.4:

- **The environment is no longer the cost.** ~1M env-steps/s (USA 2P, 1024 envs), 1.9M on
  mini; a small MLP's forward and backward on MPS will bound the spike's steps/s, so what it
  measures is the training loop, which is what Phase 6 needs to know.
- **Scripted opponents are nearly free**: H1 0.17 µs and H3 1.4 µs per decision on mini, so
  stepping them inside Rust until the learner's turn costs nothing next to a network call.
- **The features are fixed** (`OBS_VERSION` 2), so the spike trains on plan features that
  mean what they say.
- **Modal works for CPU; the GPU measurement waits** on the spend-limit question, so steps/s
  is measured on MPS (and CPU) here, and the Modal GPU figure is left for the user to unlock.

None of this changes what 3.4 is, so it proceeds as planned: the four `VecEnv` additions
(kept), then a throwaway PPO on TTR-mini 2P, run locally. Exit: beats H0 (uniform random)
≥95% within 2M steps, beats H1 on mini, `mask_violations == 0`, steps/s measured. 3.4
touches neither the engine nor the encoder, so `oracle-v1` sweeps do not apply; its tests
are its own.

---

## 2026-10-17 — `OBS_VERSION` 2: the plan walk and two quirks, fixed

The named bump agreed at the end of 3.1: after the bit-exact 3.2, before 3.4, so the PPO
spike trains on features that mean what their docs say. The layout is unchanged (same
slots, same layout digest); three features' values changed.

- **The plan walk** (`on_my_steiner_tree`, `fragility`). Version 1 recovered a ticket's
  route greedily from the far end with my own track at weight 0; at a city whose neighbour
  across my track had the same distance it could step back across it, ping-pong until its
  guard ran out, and return a truncated route -- 43-44% of open-ticket plans in H3 games
  on the USA map, 23% on mini (found in 3.1, `tests/obs_plan.rs`). Version 2 searches
  breadth-first back from the far end over *tight* segments (`dist[near] + cost ==
  dist[far]`): a cheapest route with the fewest segments, ties to search order. It cannot
  loop, and it reads the same cost table the distances came from (version 1 re-derived
  weights from owners and ignored the double-route rule).
- **`extends_my_chain`**. Version 1 read `dsu_root[c] != c`, which is true only for the
  cities of my components other than each component's root (its smallest city), so a
  segment at a root city never counted. Version 2: a city any of my segments reaches. That
  is a function of the board, so it moved into the cached `Derived`, and the encoder no
  longer reads the union-find at all -- **`encode` takes `&State` now**.
- **Own-hand counts**. Version 1 divided every card type by the colour count (12),
  locomotives (14 printed) included; version 2 divides each by its own printed count.
  *Not in the original agreement*: it is the third version-1 quirk `naive_obs` had been
  reproducing, folded in because the bump was happening anyway. Recorded here so it can be
  objected to.

### How it was checked

- **`naive_obs` covers every feature now.** The chain and hand features from scratch, as
  before. For the plan and fragility it takes the encoder's routes
  (`obs::ticket_route`) and checks everything promised of them: a path between the
  ticket's cities, costing exactly the Bellman-Ford distance, with the fewest segments of
  any cheapest route (Bellman-Ford over (cost, segments) pairs); the plan is the union of
  their free segments; fragility is recomputed by Bellman-Ford with each free segment
  removed. Version 1 could not be checked this way -- its routes were not cheapest routes.
  Its sweep (60 seeds, every configuration, random and H3, every third step, every seat)
  passes.
- **`tests/obs_plan.rs`**: the test that stated the right behaviour, ignored since 3.1,
  passes; `plans_survive_a_real_game` asserts the converse it could not before (an open
  ticket always has a plan).
- **`oracle-v1`**: live and frozen builds compared at every step as before, every slot
  except `CHANGED_SINCE_ORACLE` (ttr-tools). A guard test fails if a skipped feature never
  differs from the oracle (the list would be stale) or an unskipped slot ever does: all
  four changes are observable, and nothing else moved. Full sweep green (380 s).
- **The corpus**, re-signed in two steps, now the documented procedure (CONTRACT.md §4.1):
  `gen-corpus --check --play-only` (new) first -- all 71,400 games' play, scores and hash
  chains reproduce under version 2 -- then `--write`. About 11,150 bytes changed per
  file: the version field and the 700 games' observation digests (700 x 16 bytes, less
  the bytes that coincide), nothing else. `oracle-v1`'s corpus check covers play only now.
- **Mutation testing** over the changed functions: 144 mutants, 126 caught, 11 timeouts,
  4 unviable, 3 missed -- the pinned `segment_dynamic` equivalent, and two pieces of
  redundant code (a bound check a blocked segment could never pass, `|` on disjoint bits),
  simplified away; their re-run, 50 mutants, missed none. A version-1 pin became a real gap
  (`obs_version() -> 1` survives once the version is 2) and is now a test.

### Cost

Single-threaded µs per observation, version 1 (end of 3.2) → version 2, cold / cached:
usa 2P random 8.9 → 9.5 / 4.6 → 5.1; usa 4P random 9.5 → 10.0 / 5.9 → 6.4; usa 2P H3
6.5 → 6.5 / 3.3 → 3.3; usa 4P H3 7.9 → 7.8 / 4.8 → 5.8; mini 2P H3 1.5 → 2.1 / 0.8 →
1.2. Most of the increase is honest work version 1 skipped: a truncated route has fewer
free segments for fragility to re-price. Still well inside 3.2's exit criteria.

### Next

Phase 3.4, starting with its re-plan note.

---

## 2026-10-17 — Phase 3.3: Modal, proven with smoke tests

Complete, within the brief's scope: cheap smoke tests only, experiments stay local. The
image builds the engine; `ttr bench` and three arenas ran on Modal; **12,800 arena games
on Linux x86 reproduced the macOS ARM runs game for game**; results land in the local
store. **Everything cost $0.0053** by Modal's own billing report. The optional GPU check
was not run (it needs the spend-limit question first; below).

### What landed

- **`infra/modal_app.py`.** Debian slim with Modal's Python 3.14 (its 2025.06 image
  builder supports 3.14, so uv-managed Python was not needed), Rust 1.97.1 and uv 0.11.17,
  both pinned. The project goes in as two layers -- the Cargo workspace and crates, then
  `uv sync --no-install-project` (which builds `ttr_rust` in the release profile, 19.5 s on
  Modal's builder); then the Python package and `uv sync`, which finds the extension
  current -- so a Python edit does not rebuild Rust. A whole image builds in about a
  minute. The project lives in its own venv: `uv sync` is exact, and syncing into the
  interpreter Modal runs the function on would uninstall Modal's client.
- **One job function**, `run(argv, job)`: `ttr <argv>` in `/runs/<job>/` on the
  `ttr-runs` Volume, saving stdout, stderr and a `job.json` of where it ran (CPUs visible,
  CPU quota, the engine's thread count, platform). PLAN.md listed functions for `bench`,
  `arena` and a generic `run`; the first two are `ttr cloud` subcommands over the third,
  one implementation.
- **`ttr cloud bench|arena|run|pull`** (`ticket_to_ride/cli/cmd_cloud.py`), running the
  app ephemerally: nothing is deployed and nothing is left running. Each command pulls its
  own job when it finishes; `pull` fetches the rest. **Every job writes its own files**;
  an arena's `results.db` is merged into the local store by `Store.merge`, which re-keys
  configurations and agents by their natural keys (an agent by its content address), so
  cloud games count towards the same players as local ones. Markers make pulls resumable
  and merges happen once. `modal` is imported only inside the commands -- `ttr --help`
  stays instant, and nothing else needs the `cloud` group.
- **`--check-local`**, the exit check made a command: replay the arena locally into a
  scratch database (no game counted twice) and require `Store.outcomes()` -- every seat of
  every game, final state hash, scores and ranks, free of ids and timings -- to be equal.
- **`device`** (`ticket_to_ride/config/device.py`): `auto|cuda|mps|cpu`; `auto` takes the
  best accelerator present, and naming an absent one is an error, not a fallback. `auto`
  resolves to `mps` here. 3.4's training config carries the setting.
- **`TTR_THREADS`**: a positive integer overrides `performance_threads()`. Cloud jobs set
  it to the CPUs their container shows.

### The container check PLAN.md asked for

`performance_threads()` off macOS is `available_parallelism() - 2`. On Modal:

| function config | CPUs the container shows | cgroup quota visible | engine threads |
| --- | --- | --- | --- |
| `cpu=8.0` (request only) | 24 | none | 22 |
| `cpu=(8.0, 8.0)` (request and limit) | **8** | none | 6, then 8 with `TTR_THREADS` |

So `available_parallelism` does follow a container's CPU limit -- gVisor presents the limit
as the CPU count rather than as a cgroup quota -- but Modal's bare `cpu=` is a reservation
with no limit, under which the container shows the host slice. `ttr cloud` therefore
always sets request = limit (cost and thread count no longer depend on the neighbours),
and the job sets `TTR_THREADS` to the visible count, since the desktop default's two
spare CPUs are a quarter of a dedicated 8-core container. (GOTCHAS.)

### Smoke tests

| job | what | container time |
| --- | --- | --- |
| first bench | image build + `ttr bench --suite engine --games 2000` (uncapped, 22 threads) | 0.8 s |
| capped bench | the same at `cpu=(8, 8)` | 1.0 s |
| arena 1 | h0-h4 round robin, USA 2P, 100 blocks: **2,000 games identical** to local | 1.4 s |
| arena 2 | h0-h4, USA 2P, 500 blocks: **10,000 games identical** (PLAN.md's 10k) | 3.3 s |
| arena 3 | h0-h4, USA 4P, 40 blocks: **800 games identical** | 0.9 s |
| final bench | `--games 4000 --repeat 3`, 8 threads | 2.4 s |

Throughput in a capped 8-CPU container (x86, gVisor): USA 2P one thread 34k games/s
(0.19 µs/step; the M2 Max does ~45k), eight threads 169k games/s; mini 2P 102k and 464k.
The merged store refits to the same ladder as the README's (h4 −5, h2 −96, h1 −699, h0
−1181 over the 12,800 games).

**Cost.** Modal's billing report (`modal.Workspace().billing.report(...)`, hourly):

| app runs | cost |
| --- | --- |
| the first bench and the first arena, each of which built image layers | $0.0020, $0.0019 |
| the other four (a bench or an arena each, 1-3 s of container time) | $0.0002-0.0005 each |
| **all six** | **$0.0053** |

So a smoke test is a fraction of a cent, and an image rebuild a fifth of one; the $30
monthly Starter credit would cover this whole set of six about 5,700 times.

### Not done, and why

- **The GPU throughput check** (optional in the brief). Before any GPU run the brief asks
  whether a workspace spend limit is set in the Modal dashboard; that is the user's setting
  and I have not asked yet. `ttr cloud run --gpu T4 -- …` is wired; the image has no CUDA
  torch yet (3.4's PPO runs locally, on MPS).
- **The spend limit** itself is a user-only step (PLAN.md §14.1); not verified from here.

### Decisions

- **Ephemeral apps, not a deployment**: one command, one app run, nothing idle to bill.
- **Request = limit** for every job (above).
- **Merge by natural keys, not by copying the file**: two stores are never the same
  database, and `record_match` already gives a match-per-transaction write.

### Next

The `OBS_VERSION` 2 bump (the plan walk and `extends_my_chain`), then Phase 3.4, which
starts with its re-plan note.

---

## 2026-10-16 — Phase 3.2: the observation encoder, fourteen times cheaper and bit for bit

Complete. One observation costs **8.9 µs cold and 4.6 µs with the encoder cache** (USA 2P,
random-play positions, one thread), from 126.9; the training loop's environment side
(observe + mask + step + reset) runs **981k env-steps/s at 1024 environments**, from 52k.
Exit criteria were ≤15 µs and ≥250k. Nothing moved: every observation is bit-identical to
`oracle-v1`'s at every step -- continuous fields included, so the 1e-6 allowance was never
used -- state hashes and every heuristic's choices agree, and H3's behaviour hash is still
`5b906156d4b1204b`. 410 Rust tests (13 behind `#[ignore]`); ttr-core line coverage 96.4%,
the naive references aside, as in 3.1.

### Measured first

The brief's loop -- `observe_current -> legal_masks -> random masked pick in numpy -> step
-> auto_reset` for 2 s -- became `ttr bench --suite vecenv` (616af7d) before anything
changed, with phases timed separately and a `make bench-check` 20% gate. Its first reading
matched the brief's diagnosis exactly: at 1024 USA 2P environments observe was 19.1 µs of
a 19.3 µs env-step, mask 0.13, step 0.04.

`bench-obs` (ttr-tools) records positions from whole games -- uniformly random, or H3
self-play -- and encodes each for the seat to act, single-threaded. samply on it, with the
encoder's internals un-inlined for attribution:

| | share of an observation |
| --- | --- |
| `steiner_cost_exact` | 75% -- of which the DP's per-mask multi-source Dijkstra 53% |
| `fragility` (a Dijkstra per free route segment) | 10% |
| `longest_trail` | 6% |
| allocation (`HashMap<u8, Vec<u16>>` per call, `Vec`s) | ~10%, spread across the above |

Why the DP dominated: random play holds a lot of tickets. Of USA 2P random positions, 42%
have nine or more Steiner roots (the MST fallback), and 12%, 10% and 11% have eight, seven
and six -- the subset DP at its widest. H3 positions mostly have two to six.

### What changed, in the order the profile asked for it

All in `graph.rs` and `obs.rs`; µs/obs on USA 2P random positions (the first four steps in
the original harness, which also timed a checksum -- see below):

| step | µs/obs |
| --- | --- |
| baseline | 125.0 |
| one all-pairs table per observation; the DP's relaxation a min-plus pass over it | 47.2 |
| a fixed-size view: no `HashMap`, no `Vec`, the plan a `u128` | 30.5 |
| Dial's bucket-queue Dijkstra; `longest_trail` over arrays and bitmasks | 16.4 |
| the Steiner DP in `u16`, each split visited once, no relaxation of the last row | 14.3 |
| fragility by A*, guided by the table | 11.5 |

- **`all_pairs`**: Floyd–Warshall over the seat's crossing costs, a fixed-width `u16`
  min-plus that compiles to SIMD (rows padded to `DIST_STRIDE` = 40). Ticket costs, the
  DP's terminal rows, contraction, the MST bound, the planned routes and fragility's guide
  all read it. The DP relaxation `min over u of row[u] + d(u, v)` is equivalent to the
  multi-source Dijkstra it replaces because every DP cell stays at or below the sentinel
  and the table holds exact distances (the argument is in `steiner_cost_with`'s doc).
- **Dijkstra** is a bucket queue over a ring of `max_len + 1` city bitmasks -- crossing
  costs are integers 0..=6 -- with zero-cost own track re-draining the current bucket.
- **Fragility** re-prices the ticket's route with each free segment priced out, as before,
  but by A* toward the far end with the unpriced table as the heuristic: distances over a
  table that one closure only raises are a consistent lower bound, so the first time the
  target settles its distance is exact. The ring is `2 * max_len + 1` wide, since a step
  raises `g + h` by up to twice a segment's cost.
- **`longest_trail`**: adjacency in arrays, components by bitmask flood fill, per-component
  edge bits, and the DFS memo a thread-local map with a Fibonacci hash instead of SipHash
  (SipHash alone had been a tenth of an observation).
- **The Steiner DP** in `u16` (every cell is at most the sentinel, so a sum of two fits),
  enumerating each split once (the half holding the lowest terminal), and skipping the
  last row's relaxation, which cannot lower its minimum. That last one is most of the win
  for the 2-4-root plans H3 positions have.

Every one of these computes an exact, unique value -- a shortest distance, the minimum
Steiner cost, an MST weight, a longest trail -- so none depends on search order.

### The encoder cache

Nearly all of an observation is a function of the board and the observing seat's tickets
alone: the table, the Steiner DP, the plan, fragility, the opponents' trails. That work is
now `Derived`, and `EncoderCache` keeps it per seat; `VecEnv` holds one cache per
environment. **The key is the inputs themselves** -- the board's identity, seat count,
double-route rule, every segment's owner (a 128-byte compare) and the seat's ticket mask --
not `board_version`. A counter-keyed cache is correct only while every path that changes
its inputs remembers to bump the counter; a content key cannot go stale, so resets,
replaced states and reused caches need no invalidation at all, and a hit is equal to
recomputing by construction.

Hit rates, by measurement: 55% (USA 2P random), 45% (USA 4P random), 62% (USA 2P H3),
48% (USA 4P H3), 62-64% (mini). Card draws are about half of all steps, as the plan said.
Debug builds recompute on every hit and assert equality; `tests/encoder_cache.rs` compares
cached and recomputed buffers bit for bit over 10k games -- every configuration, one game
in five H3 self-play, every seat encoded every third position, one cache reused across 25
consecutive games of different configurations -- in 51 s under the test profile.

### Results

`bench-obs`, single-threaded µs per observation; all three columns agree on the checksum:

| positions | before | cold | cached (hit rate) |
| --- | --- | --- | --- |
| usa 2P random | 126.9 | **8.9** | **4.6** (55%) |
| usa 4P random | 149.2 | 9.5 | 5.9 (45%) |
| mini 2P random | 37.3 | 3.4 | 1.6 (62%) |
| usa 2P H3 | 93.8 | 6.5 | 3.3 (62%) |
| usa 4P H3 | 128.0 | 7.9 | 4.8 (48%) |
| mini 2P H3 | 7.0 | 1.5 | 0.8 (64%) |

`ttr bench --suite vecenv`, µs of wall time per env-step, both builds measured back to back:

| map | envs | observe | mask | step | env-steps/s before | after |
| --- | --- | --- | --- | --- | --- | --- |
| usa 2P | 1 | 135.4 → 5.3 | 0.5 | 0.2 | 7,300 | 168,000 |
| usa 2P | 64 | 26.5 → 2.7 | 0.8 | 0.1 | 36,000 | 277,000 |
| usa 2P | 1024 | 19.1 → **0.85** | 0.12 | 0.04 | 52,000 | **981,000** |
| mini 2P | 1024 | 6.6 → 0.37 | 0.09 | 0.04 | 147,000 | 1,910,000 |

The loop including the numpy pick is now 264k steps/s at 1024 USA environments, and the
pick (2.8 µs) is most of it -- the environment is no longer the expensive side of a step.

After, a cold observation splits: Steiner DP 30%, fragility 26% (A* 18, the route walk 8),
`all_pairs` 15%, the planned routes 7%, the segment block 7%, trails 6%.

### By-product: every heuristic is cheaper

The heuristics share `graph.rs`. `ttr bench --suite agents`, µs per decision, single-
threaded, the pre-3.2 build and this one back to back:

| map | seats | h0 | h1 | h2 | h3 | h4 |
| --- | --- | --- | --- | --- | --- | --- |
| usa | 2 | 1.03 → 0.40 | 1.02 → 0.35 | 104.3 → 11.1 | **83.7 → 10.6** | 86.9 → 14.5 |
| usa | 4 | 0.58 → 0.22 | 0.62 → 0.19 | 107.1 → 12.2 | 93.1 → 12.0 | 101.5 → 17.1 |
| mini | 2 | 0.28 → 0.15 | 0.34 → 0.17 | 3.54 → 1.21 | 3.83 → 1.37 | 4.02 → 1.66 |

This moves the Phase 3 finding that **H3 is too slow to be the ISMCTS rollout policy**:
1000 simulations of ~100 decisions were ~7.6 s per move, and are now ~1.1 s. §7.2's S2 tier
(800-2000 iterations) is back within reach of H3 rollouts. Phase 5 should re-measure
rather than inherit either number.

### How "nothing moved" was checked

- **`oracle-v1`, full sweep**: 70k random games and 3,500 heuristic games, every step
  compared -- state, position hash, legal actions, the observation (every seat every 7
  steps), terminal settlement, every tier's choice. Zero divergences, 356 s (714 s before:
  the live side's encoder is most of a step). `diff::CONTINUOUS_TOLERANCE` stays 0.0.
- **The golden corpus** reproduces in full on both builds (26 s, from 44).
- **H3's anchor**, `the_h3_anchor_has_not_moved`, unchanged.
- **Naive references**: `naive_graph` now also checks `all_pairs` row by row and
  `guided_distance` between every pair of cities with each seventh crossable segment priced
  out, against Floyd–Warshall without that segment, on random and real-game layouts; the
  sweep passes (71 s).
- **The cache**: as above.
- **Mutation testing**, below.

### Mutation testing

`cargo mutants` over `graph.rs` and `obs.rs`, the two files this phase rewrote, against
ttr-core's own tests: 554 mutants in 34 min -- 473 caught, 33 timeouts, 12 unviable,
**36 missed**. Triaged:

- **One real gap.** No ttr-core test noticed fragility re-pricing *my own* track on the
  route (only the oracle differential, in ttr-tools, would have). An enemy cannot claim my
  track; `fragility_never_prices_out_my_own_track` (`tests/obs_plan.rs`) now searches for
  positions where counting it would move the feature.
- **21 pointed at dead code, deleted rather than excluded**: both searches' `settled`
  masks (8 mutants) -- the stale-distance check already rejects everything they did, since
  only a strict improvement re-queues a city; the hand-rolled memo hasher (8, all
  speed-only), replaced by `rustc-hash`'s `FxHashMap`; fragility's early return and
  capacity guard (4), which its only caller and the walk's own bound make unreachable; and
  an unread bound on the seat-order loop (2). With `settled` gone, the two `<` → `<=`
  mutants in the searches loop forever on zero-cost own track instead of surviving.
- **11 equivalent, pinned** in `.cargo/mutants.toml` with the reason for each: speed-only
  shortcuts (the Eulerian one, `dsu_union`'s unreachable tie), `|` versus `^` on bits
  known disjoint, ties in `mst_bound`, overlapping DP splits that can only add upper
  bounds, a priced-out edge that can never improve a distance, and `obs_version` while it
  is 1. The 3.1 pins were all stale (their lines moved) and came back as missed, as
  intended.

A re-run over every edited function: 129 mutants, 104 caught, 17 timeouts, 3 unviable,
5 missed -- exactly the pinned equivalents among them.

### Decisions

- **Content keys, not `board_version`**, for the cache (above). The key compare is ~150
  bytes per lookup, nothing next to what a hit saves.
- **`f64` arithmetic stays.** PLAN.md listed "f32 where f64 only existed to match Python";
  the profile shows narrowing is not where the time goes, and the corpus and `oracle-v1`
  were signed under f64-then-narrow. Changing it would spend the continuous tolerance for
  no measured gain.
- **No incremental all-pairs.** A claim by me only lowers costs (an O(n²) update), but an
  opponent's raises them, which needs a recompute; the cache already skips every position
  where nothing changed, and Floyd–Warshall is 15% of a cold observation.
- **The rayon pool stays global.** A pool sized to the 8 performance cores measured the
  same as the global 12 threads at 1024 environments (0.94 vs 0.86 µs observe) and slightly
  better at 64 (2.26 vs 2.72): within noise for what training needs. PLAN §8.3's caveat (macOS
  cannot pin threads) is unchanged.
- **The 15 µs criterion is read on the cold figure**, which is the conservative one: the
  cached figure depends on the policy's draw rate.
- **`bench-obs` timed its own checksum.** Summing an observation's 3,355 floats in `f64` is
  a serial chain of additions -- about 3 µs, a third of what it was timing once the encoder
  got fast. It now times only the encoder calls; the before/after table above was measured
  with the corrected harness on both builds. (GOTCHAS.)
- Removed, being unused: `distance_between` (A* replaced it) and Dijkstra's early-exit
  target. One search per purpose.
- **`rustc-hash` is a new dependency of ttr-core**, for the trail memo. A ten-line hasher
  of our own was the alternative, and every mutant of it survived -- hash quality is not
  observable, only speed.

### Deviations from PLAN.md

- "Cache the Steiner tree and `remaining_cost` per seat": done, and wider -- every piece of
  board-derived encoder work is cached, keyed by content rather than invalidated on claims.
- "f32 where f64 only existed to match Python": not done, deliberately (above).
- "Incremental connectivity, union-find updated on claim": already the case since Phase 2;
  the encoder reads roots, it never rebuilt them.

### Next

Phase 3.3 (Modal), which does not touch the encoder; then the `OBS_VERSION` 2 bump agreed
at the end of 3.1 -- the plan walk and `extends_my_chain` -- as its own commit, so that 3.4
trains on the fixed features.

---

## 2026-10-16 — Phase 3.1: the Rust engine becomes its own oracle

Complete. The Python engine, encoder and differential harness are deleted (about 8,200
lines of Python and tests); the Rust engine is checked against a golden corpus the Python
engine signed, a frozen build of itself, naive in-crate references and mutation testing.
406 Rust tests (12 behind `#[ignore]`), 129 Python tests, `cargo test --workspace` in 26 s.
ttr-core line coverage 96.4% (from 90.3%), and no surviving mutant in the rules or scoring.

### The order, kept

1. **The freeze point was checked first.** The full Python/Rust differential -- 100k seeds
   x every (map, seat count) compared at every step, the 84 golden replays, the encoder
   bitwise -- went green on 7923e28: 904 tests, 8m17s on 12 cores.
2. **The golden corpus, Python's last word** (`tests/golden/corpus/`, one file per
   configuration, 1.8 MB). Per configuration: 10k random-drive games with final scores,
   winners and a blake2b-64 hash chain over `state_hash`, `position_hash` and the sorted
   legal actions at every position plus the terminal settlement; observation digests for
   500 of them; and 200 H3 self-play games with their actions. 71,400 games, 13.5M random
   steps, 240k H3 steps, 504k observation vectors. Generated by the frozen build and
   **recomputed by the Python engine and encoder**: all 71,400 agree (210 s on 12 workers).
   The H3 games were the first time the encoder had been checked against Python on
   positions a competent player reaches.
3. **`oracle-v1` = 7923e28**, tagged locally, a git dev-dependency of `crates/ttr-tools`
   pinned by `rev`. The new-versus-frozen differential compares state hash, position hash,
   legal actions, the acting seat's observation at every step (every seat every 7 steps),
   the terminal settlement, and -- in heuristic drives -- every tier's choice at every
   decision. Full sweep: 70k random games and 3,500 heuristic games, zero divergences;
   the whole corpus reproduces on both builds (44 s).
4. **The tests ported**, one to one (table below), by six agents working in parallel
   worktrees on disjoint files over a shared rig (`crates/ttr-core/tests/common/`). None
   failed when ported.
5. **Naive references inside the crate**, `#[cfg(test)]`: `naive_graph` (Floyd–Warshall,
   brute-force Steiner on mini, exhaustive longest trail), `naive_legal` (a 6300-candidate
   claim scan from the rules, every action id stepped, every cached field recomputed:
   14k positions by default, 288k in the sweep), and `naive_obs` (each feature one line from
   the state; written during mutation triage, below).
6. **Mutation testing**, then the deletion, then packaging and docs.

### Mutation testing

`cargo mutants` over `state.rs`, `scoring.rs`, `graph.rs` and `obs.rs`, against
**ttr-core's own tests** -- deliberately not the oracle differential or the corpus, which
catch nearly anything by comparison and stop applying the day `OBS_VERSION` moves.

| pass | mutants | caught | timeout | unviable | missed |
| --- | --- | --- | --- | --- | --- |
| 1 | 949 (70 min) | 796 | 25 | 17 | 111: state 9, scoring 15, graph 12, obs 75 |
| 2, after round-one tests | 136 | 91 | 24 | -- | 21 |
| 3, after round-two tests | 45 | 3 | 24 | -- | 18, then 16 |
| final, the code as committed | 929 (57 min) | 887 | 26 | 16 | **0** |

Timeouts are mutants that make a step do nothing, so a game never ends: caught. The 16
left are equivalent -- unreachable branches, speed-only changes, ties -- and are recorded
in `.cargo/mutants.toml` with the reason for each, pinned to file:line:col so they come
back for re-triage when the code moves. The final run, on the code as committed (after the
deletion and the spec move), misses nothing. **Nothing survives in `state.rs` or
`scoring.rs`, or anywhere else.**

What the survivors said, and what closed them:

- **3-5P returns had no test of their values.** The ports checked constant sum and that the
  winner gets most, which a win share multiplied instead of divided keeps. `returns.rs`
  pins them to hand-computed values.
- **`validate()` could always return `Ok`.** Every test called it on good positions.
  `validate.rs` breaks each invariant on purpose.
- **Nothing stated what `position_hash` is.** `hashing.rs` rebuilds the CONTRACT.md §3
  image field by field, sharing no code with `serialize`.
- **Most of the encoder was checked only by comparison with a frozen copy** -- replacing
  `own_hand` with nothing survived. `naive_obs` compares every feature bit for bit with a
  one-line recomputation, for every seat through random and H3 games on every
  configuration; `obs_plan.rs` pins the plan features, fragility and the terminal set.
- Two rule edges: the flush guard with locomotives in the *discard*, and the forced
  opening keep (unreachable with real boards, so rigged).

### What the new checks found

- **An `OBS_VERSION` 1 encoder defect, large.** The walk that recovers a planned route gives
  my own track weight 0, so it can step back and forth across one of my segments until its
  guard expires and return a truncated route: **43-44% of open-ticket plans in H3 games on
  the USA map, 23% on mini.** `on_my_steiner_tree` and `fragility` both read it. The
  retired Python encoder had it too, so it is part of v1 as signed, and fixing it is a
  named `OBS_VERSION` bump -- not something 3.1 or 3.2 may change. The test stating the
  right behaviour is `#[ignore]`d with the defect as its reason.
- **A second, smaller one:** `extends_my_chain` reads "touches my network" as "is not its
  component's union-find root", so a free segment at the smallest-index city of my network
  reads as not extending it. Also inherited; reproduced and labelled in `naive_obs`.
- **`longest_trail` numbered its mask bits across the whole network**, so a seat owning
  more than 32 segments overflowed the shift even when every component fit. Found by the
  exhaustive reference; unreachable in play (at most 27 USA segments); fixed.
- **Two Python tests could not fail for the reason they were written:** the flush-guard
  test passed with the guard deleted, and the sweep's flush detector compared face-up
  slots with `FREE` instead of `EMPTY_SLOT`. The Rust ports check what was meant.
- **`ttr_rust.CONTRACT_VERSION` was declared in the stub and never defined**, since Phase 2.
  It type checked and failed at import the first time anything used it.

### Decisions

- **`rev`, not `tag`.** The plan says `tag = "oracle-v1"`. A SHA cannot be moved by a
  force-push, and it resolves from the public repository whether or not the tag has been
  pushed -- so CI and Modal need nothing from the user. The tag exists locally as the
  human-readable name.
- **`crates/ttr-tools`**, a crate that is never shipped, holds the corpus format and drives,
  the oracle differential and the generator bins (`gen-corpus`, `gen-vectors`,
  `gen-replays`), so the engine crate stays an engine and only the tooling crate
  dev-depends on the oracle.
- **The corpus goes beyond the plan in two ways:** H3 games, because random play leaves the
  features 3.2 rewrites nearly inert; and observation digests in two halves, flags and
  ratios, so 3.2's "flags bit-exact, ratios within 1e-6" contract has no gap.
- **The observation spec is hand-maintained Rust** (`obs_spec.rs`): the declarative table,
  symbolic widths, a kind and a doc string per field. Its layout is pinned to the v1
  digest, so the move is proven layout-preserving, and Python reads it through
  `ttr_rust.obs_spec()`.
- **`ttr_rust` is a uv workspace member built by `uv sync`.** The trap, verified: uv
  rebuilds a local package only when its cache keys change, and those default to Python
  metadata -- a Rust edit left the old extension installed. The keys now list every Rust
  input.
- **The test profile builds at opt-level 1**: `cargo test -p ttr-core` went from ~145 s to
  ~20 s, which is what made mutation testing a matter of hours.
- **`data/board.py` stays**, as the plan says, with its derived tables -- now a second
  derivation of what `board.rs` computes, used only by `ttr map`. Flagged in its docstring
  as a candidate for deletion once the UI decides what it reads.

### Deviations from PLAN.md

- **"Both chance modes"** is sampled only: explicit mode was never specified by the
  contract (CONTRACT.md §6), the same amendment Phase 2 recorded.
- **The oracle is pinned by `rev`**, and the `oracle-v1` tag is local; pushing it is the
  user's call.
- The corpus extensions and `ttr-tools` above.
- **Coverage is measured with rustup's 1.87 toolchain** (Homebrew's Rust lacks
  `llvm-tools`), within the workspace's 1.85 floor.

### Every Python test, and where it went

The rule for "ported": the Rust test has the Python name minus `test_`, in the file named,
and asserts the same thing (often more). Exceptions are listed per file. 284 Python test
functions in the files the deletion touches: **225 ported, 22 covered by an existing Rust
test, 13 stay in Python, 24 dropped** -- and every drop is a Python-only API or code that
was deleted with the engine.

| Python file | Rust home | ported | covered | stays | dropped |
| --- | --- | --- | --- | --- | --- |
| `unit/engine/test_rules.py` (67) | `tests/rules.rs` | 64 | 3 | | |
| `property/test_engine_properties.py` (27) | `tests/properties.rs` | 27 | | | |
| `unit/engine/test_graph.py` (21) | `tests/graph.rs` | 21 | | | |
| `unit/engine/test_api.py` (25) | `tests/api.rs` | 19 | 5 | | 1 |
| `unit/engine/test_rng.py` (23) | `tests/rng.rs` | 16 | 7 | | |
| `unit/engine/test_board.py` (22) | `tests/board.rs` | 18 | 2 | 2 | |
| `unit/engine/test_rules_md_invariants.py` (8) | stays with `tools/gen_board.py` | | | 8 | |
| `unit/engine/test_import_boundary.py` (3) | -- | | | | 3 |
| `unit/engine/test_replay.py` (17) | `tests/replay.rs` | 17 | | | |
| `integration/test_golden_replays.py` (6) | `tests/golden_replays.rs`, `gen-replays` | 6 | | | |
| `unit/rl/test_observation.py` (33) | `tests/observation.rs` | 29 | | | 4 |
| `integration/test_differential.py` (4) | `ttr-tools/tests/oracle.rs`, `golden_replays.rs` | 4 | | | |
| `integration/test_obs_differential.py` (4) | `ttr-tools/tests/oracle.rs`, `golden_corpus.rs` | 4 | | | |
| `unit/agents/test_throwaway.py` (17) | -- | | 5 | | 12 |
| `unit/rust/test_extension.py` (4) | | | | 1 | 3 |
| `integration/test_bench.py` (3) | | | | 2 | 1 |

Exceptions, file by file:

- **test_rules.py.** Covered: `a_player_with_no_track_never_ties_for_the_bonus`
  (`scoring::tests::a_seat_with_no_track_never_ties_for_the_bonus`), `mini_plays_a_full_game`
  (`random_games::random_games_finish_and_conserve_everything` +
  `actions::tests::mini_is_two_hundred_and_twenty_five`), `mini_locomotive_is_not_card_type_eight`
  (`board::tests::the_locomotive_is_not_hard_coded_to_eight`). The two flush tests reach the
  check through a ticket turn rather than a private `_flush_check()`.
- **test_api.py.** Covered: `rules_hash_moves_with_the_rules_but_not_with_bookkeeping`,
  `doubles_lock_by_seat_count` (`config::tests`), `action_space_layout_matches_the_documented_ranges`,
  `claim_ids_are_bijective_with_segment_and_pay`, `mini_action_space_is_smaller_and_still_consistent`
  (`actions::tests`). Dropped: `action_space_is_cached_per_board` -- a Python memo cache; the
  Rust `ActionSpace` is a `Copy` value.
- **test_rng.py.** Covered: the upstream pcg32-demo vector, rot-zero, bounded uniformity and
  int-vs-str parts (`rng::tests`), the golden PRNG and hashing vectors
  (`tests/contract_vectors.rs`), and `the_whole_vector_file_reproduces` (`gen-vectors`, byte
  for byte).
- **test_board.py.** The file itself is kept (moved to `tests/unit/data/`): it tests
  `ticket_to_ride/data/board.py`, which stays. 18 of its tests also gained Rust
  counterparts for the engine's own tables; `generated_files_are_not_stale` and
  `rust_and_python_agree_on_every_constant` are about the generator and have none;
  `action_space_is_915` and `mini_ticket_points_are_shortest_path_costs` were already
  covered in Rust.
- **test_import_boundary.py.** All three dropped: the boundary they guarded (the Python
  engine importing torch, numpy or `ttr_rust`) disappears with the engine.
- **test_golden_replays.py.** `the_corpus_is_not_stale` became `gen-replays`'s
  `the_corpus_is_not_stale` + `a_rewrite_after_a_version_bump_reproduces_the_file`; the two
  slow sweeps are `#[ignore]`d.
- **test_observation.py.** Dropped: `generated_rust_spec_is_not_stale` (the spec is Rust
  source now; its layout is pinned by digest instead), `unknown_field_names_are_rejected`
  (a Python by-name lookup), `the_encoder_imports_without_numpy_or_torch` (Python-only),
  `spec_describe_is_printable` (a Python printing helper).
- **test_differential.py / test_obs_differential.py.** `engines_agree_at_every_step` →
  `oracle::the_live_engine_matches_oracle_v1_at_every_step`; `the_harness_can_actually_fail`
  and `the_comparison_can_actually_fail` → `oracle::the_comparison_can_actually_fail`;
  `golden_replays_reproduce_in_rust` → `golden_replays::every_golden_replay_still_reproduces`;
  `engines_agree_over_the_full_sweep` → `oracle::full_sweep_random`;
  `rust_encoder_matches_the_python_oracle` and `the_two_encoders_agree_on_size` → the
  observation comparison inside every oracle game, plus the corpus's Python-signed digests;
  `obs_version_is_recorded_alongside_the_layout` → `oracle::the_oracle_is_the_build_it_claims_to_be`
  and the corpus header check.
- **test_throwaway.py.** The throwaway agents are deleted. Covered by `tests/heuristics.rs`:
  legal actions only, reproducible from a seed, reseated per game, beats random on both
  maps (the 2P ladder), every action type on every map
  (`every_heuristic_exercises_every_action_type_on_both_maps`). Dropped: the Python greedy
  agent's internals, flat Monte Carlo, the registry and match helpers, the multiplayer
  beats-random check (the arena measures the Rust 4P ladder), and the fraction-not-absolute
  threshold check (Rust's constants are fractions in `HeuristicParams`, and the coverage
  test is what catches one that fails to transfer).
- **test_extension.py.** Stays: `extension_imports`. Dropped: `contract_versions_agree` (one
  implementation; the corpus header pins `CONTRACT_VERSION`) and the two `TTR_REQUIRE_RUST`
  tests (retired with optional Rust).
- **test_bench.py.** Dropped: `rust_is_far_faster_than_the_oracle` -- there is no oracle to be
  faster than.

### Next

**Phase 3.2 -- performance**, held to exact behaviour preservation against `oracle-v1` and
the corpus. The plan-walk defect above is for the user to schedule as a named
`OBS_VERSION` 2; it matters to 3.4, whose PPO reads these features.

---

## 2026-10-15 — Plan revision 1: retire the Python engine

A planning session, no code changed. PLAN.md gains Phases 3.1–3.4 (§14, §14.1) ahead of
Phase 4. Superseded text is marked in place.

### What prompted it

A measurement. Batched `VecEnv` at 1024 envs, USA 2P, random actions, M2 Max:

| per env-step | µs |
| --- | --- |
| observe | 23.8 (wall, 8 cores; ~120–190 µs of CPU per observation) |
| legal mask | 0.19 |
| step | 0.04 |
| an empty FFI call | 0.04 |

The loop caps at ~35k env-steps/s, about 30× under §9's target, and the cost is all in the
encoder (exact Steiner, `remaining_cost`, `fragility`), not the FFI boundary. The Python
encoder runs at 3,166 µs/obs, so Rust is ~26× faster single-threaded. The port worked; the
encoder just isn't fast enough for Phase 6 or 7.

### Decisions

**The Python engine is retired, not frozen.** The user's call. The case for it: the oracle's
value was in catching Rust bugs by disagreement, and that value is mostly banked (700k
games byte-identical, rules that never change). Both implementations came from one author
and one plan, so their bugs are correlated, and every further feature is paid for twice.
Matching Python *structurally* (f64, the same algorithm shapes) is also part of why the
encoder is slow. The alternative considered was freezing it at zero maintenance cost. It was
rejected in favour of one implementation and a validation stack built for it.

**Oracle before deletion, deletion before speed.** Python signs off on a golden corpus,
the verified Rust build is frozen as `oracle-v1` for per-step differential tests, and only
then is Python deleted and the encoder rewritten. A performance rewrite is exactly the
change that most needs a check, so its check has to exist first.

**Modal for cloud experiments.** The workload needs many CPU cores (the encoder) plus a
modest GPU. Modal's per-second billing, CPU-count choice and $30/month free credit fit
that. Colab and Kaggle (2–4 vCPUs, session limits) and TPU programs do not. Academic grant
programs (Nebius, NSF ACCESS) require an institutional affiliation.

**Phase 3.4 and onward are tentative.** A PPO spike on TTR-mini is pulled forward from Phase 6
to retire the biggest unknowns early. Phase 4 is trimmed. Phase 6 gains history features and
a history-probe experiment. All of it is re-planned once Phase 3.3 lands.

### Next

Phase 3.1 — the golden corpus, then `oracle-v1`.

---

## 2026-07-27 — Phase 3: the agent ladder and the evaluation harness

Complete. `make lint type test` green, `cargo test` green (97 Rust tests), 10k paired games
across five agents in 12.6 s on the USA map.

### Three decisions taken before writing much code

**1. The Elo anchor is pinned by *behaviour*, not by its constants.** §11 makes H3 the
permanent zero of the rating scale, which only works if H3 is the same player months apart.
Putting its constants in a struct is necessary and not sufficient: it pins the numbers and
leaves the code around them free. A reordered tiebreak, a changed
`MAX_STEINER_TERMINALS`, a fixed bug in path reconstruction — each moves H3's play with the
params hash unmoved, and every rating ever recorded silently re-bases.

So an agent's identity is a **behaviour hash**: its action sequence over ten frozen
`(map, seats, seed)` probes, played to the end, in self-play *and* against random — the
second because it lands the agent in ragged positions it would never reach on its own,
where the branches that never otherwise run live. `params_hash` survives as provenance.
The property this buys was exercised for real: every H4 change in this phase left H3's hash
at `5b906156d4b1204b`, because H3 cannot read those code paths. A params hash would have
demanded an anchor re-base for a change H3 never sees.

The corollary is the tuning workflow. A retuned H3 is a **new agent** (`h3@config.toml`),
rated *against* the anchor; it never becomes the anchor. That is the entire mechanism by
which ratings accumulate.

**One correction to §11 while implementing it: `git_sha` must not be part of agent
identity.** §11 suggests content-addressing on `(checkpoint_path, config_hash, git_sha)`.
A hundred commits that never touch the heuristics would leave a hundred "different" H3s,
each holding a slice of the games and none with a usable rating — shattering exactly the
accumulation the scheme exists for. It is recorded on the *match*.

**2. Building all four statistics, not three.** Paired blocks, BT-MLE and the block
bootstrap are load-bearing for the exit criteria. SPRT was the one worth arguing about,
since its headline consumer is Phase 5's promotion gate. It is built, because its stopping
rule is validatable by simulation *without* a promotion loop — which is a stronger test than
any Phase 5 usage would give it — and because `ttr arena --sprt` makes heuristic tuning the
interactive loop §8.1 promised. Over 3000 simulated experiments at nominal α = β = 0.05:
**0.045 under H0, 0.072 under H1**, median 405 blocks to decide at Δ = 0 and 115 at +60 Elo.
β above nominal is expected — Wald's bounds ignore overshoot and the variance is estimated —
and is recorded rather than rounded away. It stops on **block boundaries only**: half a
block is one seating, which is the mirrored fiction the whole design exists to avoid.

Deferred, with consumers named: the parquet per-turn store and msgpack replay sampling
(nothing reads them until Phase 6; the SQLite summary rows are the ACID part that matters),
the BR-probe (needs PPO), and the training-side diagnostics — entropy, `mask_violations`,
value calibration. The action/ticket/route diagnostics *are* collected, because they are the
evidence for the coverage criterion rather than a separate feature.

**3. Recompute ratings; never accumulate them.** Bradley-Terry is an exponential family
whose sufficient statistic is the pairwise win-count matrix, so however many games pile up
they reduce to an `A×A` table and the fit is `O(A²)` per Newton step. Measured on synthetic
rows, so this is the store and the fit rather than the engine:

| games | read | reduce + fit | bootstrap | total | db |
| --- | --- | --- | --- | --- | --- |
| 10,000 | 0.02 s | 0.04 s | 0.35 s | 0.39 s | 2 MB |
| 100,000 | 0.23 s | 0.38 s | 2.67 s | 3.05 s | 21 MB |
| 1,000,000 | 2.44 s | 4.03 s | 27.34 s | 31.37 s | 213 MB |

Linear, and **the fit is not what grows — the bootstrap is**, because it scales with blocks
rather than with agents. So no maintained `pair_stat` table: it would be a cache in front of
a grouped sum. `--resamples` is the knob if a million games ever needs one. Incremental Elo
would have been strictly worse — order-dependent, drifting against the batch fit, and buying
nothing, because the expensive object was already small.

### The ladder, measured

10k paired games per configuration, every rotation played, 1000-resample block bootstraps.
§11's predicted ladder is in the last column.

| agent | usa 2P | mini 2P | usa 4P | predicted |
| --- | --- | --- | --- | --- |
| **h4** | −4 [−20, +14] | **+21 [+8, +33]** | −21 [−28, −14] | +130 |
| **h3** | 0 (anchor) | 0 (anchor) | 0 (anchor) | 0 |
| **h2** | −100 [−119, −82] | −117 [−137, −99] | −120 [−129, −111] | −120 |
| **h1** | −726 [−778, −684] | −545 [−582, −510] | −724 [−744, −706] | −400 |
| **h0** | −1276 [−1348, −1217] | −816 [−858, −782] | −1252 [−1279, −1223] | −900 |

**The ordering holds everywhere; the spacings do not.** H2 lands on its prediction on all
three boards, which is a good sign the scale is calibrated. H1 and H0 are far weaker than
predicted and H4 far weaker — H4 is the one that matters, because §14's Phase 6 target is
"beats H4 ≥65%", and an H4 that is level with H3 makes that target easier than intended.
Reported rather than reconciled.

`cycle_fraction` is 0.00 on all three: the scripted ladder is transitive, as it should be.

### Throughput

| configuration | games | wall | engine |
| --- | --- | --- | --- |
| usa 2P | 10,000 | 12.6 s | 11.9 s |
| mini 2P | 10,000 | 0.5 s | 0.3 s |
| usa 4P | 10,000 | 23.8 s | 23.6 s |

§14 asks for "10k paired games across 5 agents in **seconds**". Met. Python never loops per
decision: one FFI call plays a whole lineup across the rayon pool and returns two columnar
tables that go straight into SQLite.

### What the exit criteria caught, and it was not the tests

Three bugs, and every one of them was the published prior art's failure wearing new clothes.
None produced an error; each looked like a strategy.

**The ticket-keep filter §7 specifies is blind to the train budget.** `marginal_steiner_cost
≤ points` accepts everything on TTR-mini, where ticket points *are* shortest-path costs by
construction so marginal always equals points. Measured: 3 opening tickets costing **22 train
cars against a 20-train supply**, in 59 of 60 games — after which the agent correctly refused
to draw another all game, because the plan it had just accepted was already unaffordable.
`draw_tickets` fired **zero times across 30 mini games** while the USA board drew freely.
That is the paper's symptom reached from the opposite direction: not a gate that can never
fire, but one that always does. Replaced by expected settlement against the train budget —
`points × (2·odds − 1)` — one model shared by keeping *and* drawing, since they are the same
question asked twice. It costs one parameter fewer than the rule it replaces.

**The ticket-draw model priced the mean of the deck, not the best of the three offered.**
With `draw_ticket_keep_min = 1` you keep the cheapest of the offer, so the expected marginal
cost is the expected *minimum* of `deal` draws, not the mean. Using `2/(deal+1)` — derived
from the board's own deal size, not fitted — is what finally made mini 2P draw tickets at
all. It is rare there (3 draws per 40 games) and that is correct: forcing eagerness measured
catastrophically, at −0.66 and −1.00 mean return.

**The threatened-edge primitive priced the sum of the two components instead of the
bottleneck.** Merging a 2-car stub into a 20-car trunk gains an opponent two cars of trail,
not twenty-two. Summing made denial worth ~12 points against a 15-point route, and **H4 lost
to H3 at 92.5%** while claiming 30% more routes and drawing a third as many tickets. §1's
four pricing rules were absent as well; they are in now.

### Blocking is a two-player idea, and the seat count is what proves it

The most interesting measurement of the phase. At 10k games H4 was **+21 Elo on mini 2P and
−50 [−58, −42] on USA 4P** — same code, same constants, opposite signs. Ablating at 4P and
5P localised it: threat alone −12.9 at 4P, hoarding alone −12.3 at 5P, and with both off
exactly **+0.0** (it plays as H3, which is its own consistency check).

Both mechanisms assume two players. Cars spent denying one opponent help every *other* rival
as much as they help me, so the share I capture is about `1/(P−1)`; and "waiting costs
nothing" fails for the same reason, since more rivals means the parallel route is likelier
gone when I come back. Dividing both by the rival count took USA 4P from −50 to −6 and 5P
from −19.5 to −15.6, with 2P unchanged because the divisor is 1 there.

It is still mildly negative above two seats, and that is where it is being left. The residual
is a real design gap rather than a tuning one: **the free-rider structure says to block the
leader, and H4 blocks whoever is most blockable.** A 3–5P opponent model needs to know who
is winning, which is a different primitive. §13 targets 2P first and §14's H4 gate is a 2P
gate, so this is aligned with the plan rather than a deviation from it — but it is a real
limitation and is not going to fix itself.

Two earlier readings were noise and are worth naming so nobody trusts the method that
produced them: at 80 seed blocks the standard error on a mean return is ~0.08, which is
±30 Elo, and every H4 ablation "difference" at that size was inside it. The seat-count
result only became visible at 10k games.

### H3's per-decision cost is a Phase 5 constraint, measured now rather than discovered later

`ttr bench --suite agents`, single-threaded because the number is read as a latency:

| map | seats | h0 | h1 | h2 | h3 | h4 |
| --- | --- | --- | --- | --- | --- | --- |
| usa | 2 | 1.07 | 1.00 | 95.48 | **76.34** | 79.60 |
| usa | 4 | 0.46 | 0.48 | 97.96 | **85.12** | 92.67 |
| mini | 2 | 0.26 | 0.30 | 3.21 | **3.46** | 3.67 |

microseconds per decision. **H3 doubles as the ISMCTS rollout policy** (§7, §8.3), and a
rollout from mid-game is ~100 decisions — so 1000 sims is **~7.6 s per move** on the USA
board. §7.2's S2 tier (SO-ISMCTS, 800–2000 iters, "strong with zero NNs") is not reachable
with this rollout policy. That is a Phase 5 design constraint discovered in Phase 3, which
is the cheap place to discover it. When it is addressed, the cheaper policy gets **its own
name and its own rating** — never a silent substitution for the agent the anchor is defined
by. Two optimizations already took H3 from 76 to 26 µs at the smaller plan sizes it had
before retuning: pricing a detour by re-routing the segment's own endpoints instead of
re-solving the plan, and keeping a plan across any claim that misses it (claims only remove
options, so a surviving plan is still optimal).

### The seat-flatness criterion is half right, and the half matters

§14 asks for "seat win rate flat within CI" and §11 calls it the canary that mirroring
works. With cyclic rotation each *agent* occupies each seat equally often, so agent ratings
carry no seat bias **by construction** — that is the harness property, and the arena asserts
it directly. The raw per-seat win rate is a different thing, and at 10k games it is **not**
flat:

| configuration | seat 0 | expected if flat |
| --- | --- | --- |
| usa 2P | 0.5070 [0.5003, 0.5137] | 0.5 |
| mini 2P | 0.5197 [0.5110, 0.5290] | 0.5 |
| usa 4P | 0.2640 [0.2532, 0.2737] | 0.25 |

The intervals exclude the flat value. That is **first-player advantage — a real property of
Ticket to Ride, not a harness bug** — and at 10k games it is finally resolvable: about +0.7
points of win rate on USA 2P and +2.0 on mini, where the shorter game gives the tempo less
time to wash out. So the harness reports it with an interval instead of asserting it away.
Conflating the two would have made a genuine finding look like a broken arena.

### Deviations from PLAN.md, all deliberate

- **The H3 ticket-keep filter is expected settlement, not `marginal_steiner_cost ≤ points`**
  (§7), for the measurement above. Strictly the same idea with the missing budget constraint
  put back, and one parameter fewer.
- **`ticket_keep_ratio` was removed** rather than kept as a knob the better model makes
  redundant. `plan_utilization_target` now governs keeping *and* drawing, because a board
  where those two disagree is one where the agent takes on commitments it then refuses to
  extend.
- **H4's threat and hoard terms are divided by the rival count** — §1's pricing rules do not
  mention the seat count, and the measurement says they must.
- **§14's "H3 > H2 > H1 > random by predicted margins" is met as an ordering and missed as
  spacings**, as tabulated above.
- **`keep_extra` and `claim_wild` are reported but not required** by the coverage test.
  Requiring them would assert a strategy rather than detect a dead branch: H2 minimizes added
  track, so keeping the minimum *is* its rule, and declining to pay a route entirely in
  locomotives is defensible play. `draw_tickets` **is** required, on every map — that is the
  one the prior art never reached.

### Also found

`cargo test --workspace` has been aborting on macOS since Phase 2 and nobody noticed. The
ttr-py cdylib's test harness links — thanks to the `-undefined dynamic_lookup` already in
`.cargo/config.toml` — and then dies at load with `symbol not found in flat namespace
'_PyBaseObject_Type'`, because `extension-module` deliberately does not link libpython. The
four ttr-core suites pass and print first, so the command reads as green until you scroll
past a page of passes to the `SIGABRT`. Nothing was lost — that crate converts types and
holds no logic by design — but `test = false` makes the failure impossible rather than
merely harmless.

And a smaller one: **SQLite's `INTEGER` is signed 64-bit**, so a `u64` `state_hash` above
2⁶³ raises `OverflowError` on insert. Stored as hex text; the two's-complement view would
work and would print as a negative number matching nothing the engine ever reports.

### Next

**Phase 4 — the terminal client.** The ladder it will be played against is measured and
anchored, so "you lose to H3 at least once" is a criterion with a known opponent behind it.
Phase 5 should read the per-decision table above before choosing a sim count.

---

## 2026-07-27 — Phase 2: the Rust core

Complete. `make lint type test` green, `cargo test` green (70 Rust tests), and the Rust
engine is **byte-identical to the Python oracle** across every map and seat count.

### Three decisions taken before writing much code

**1. Layout.** `crates/ttr-core` (pure Rust, no PyO3, standalone `cargo test`) +
`crates/ttr-py` (thin PyO3 shim) under a workspace at the repo root, per §8. The one thing
§8 does not decide is how the extension reaches `.venv`, and it matters: the shim is **its
own distribution**, `ttr_rust`, not a submodule of `ticket_to_ride`. The Python engine is
the permanent differential-testing oracle, and an oracle that imports the implementation it
validates is not an oracle — a shared bug would agree with itself and the harness would
report green. `test_import_boundary.py` now bans `ttr_rust` from `engine/` alongside torch
and numpy. Consequence: `uv sync --dev` stays Rust-free, `make rust` builds, and
Rust-dependent tests skip when it is absent — *except* under `TTR_REQUIRE_RUST=1`, which CI
sets, because a differential harness that silently skips reports green having compared
nothing.

**2. `chance_mode="explicit"` is deferred to Phase 5, and §14's "both chance modes" is
amended.** Not because it is unwritten — because the frozen contract does not specify it and
partly contradicts it. CONTRACT.md §2.1 says the `deck_counts()` view "is never the source
of a draw", which is exactly what an explicit chance node makes it; and §3.1's serialization
has no field for a pending chance event. Implementing it means adding serialized state,
i.e. a `CONTRACT_VERSION` bump that invalidates all 84 golden replays and every vector —
during the phase whose entire job is to be checked against them. There is also no oracle:
Python raises `NotImplementedError`, so building it in Rust first would mean writing the
reference implementation in the language being checked. **When it lands it lands Python
first, then Rust, then the harness sweeps both.** `ChanceMode::Explicit` exists as a
declared variant that construction refuses with that reason in the error.

**3. Search hooks.** `clone_into` and `position_hash` ported directly.
`resample_from_infoset` **built for real**, because it is the one hook that constrains the
*state layout* — it has to close arithmetically against `certain`/`unknown`/`discard`/
`faceup`, and discovering it does not in Phase 5 is the expensive version (§8.1 mitigation
2). It closed. `collect_leaves`/`backup` **neither built nor stubbed**: they are search-tree
operations, not state operations, and writing them now would mean designing an MCTS before
one exists — the exact thing mitigation 3 budgets a revision for. A stub with a signature
nobody validated is worse than an absent one. What *was* built is the substrate they would
be expensive to retrofit onto: batched `VecEnv::step`, `observe` into caller buffers, and
arena reuse.

### Throughput — measured, not quoted

On an M2 Max, both engines back to back in one process, median of repeated runs:

| config | python | rust ×1 | rust ×8 |
| --- | --- | --- | --- |
| usa 2P | 6.62 µs/step, 979 g/s | 0.143 µs, 45.1k g/s (**46×**) | 0.021 µs, 303k g/s (**311×**) |
| usa 4P | 6.67 µs/step, 504 g/s | 0.156 µs, 21.7k g/s (**43×**) | 0.023 µs, 149k g/s (**295×**) |
| mini 2P | 5.24 µs/step, 2.7k g/s | 0.101 µs, 136k g/s (**52×**) | 0.016 µs, 863k g/s (**330×**) |

§14 asks for ≥50× with a batched target of 85–170k games/s. **Batched clears it by ~2×.
Single-threaded is 46× on USA 2P and 43× on 4P — under the 50× line**; only mini clears it
on one core. Reported rather than rounded up.

An earlier reading of 50.4× was an artifact: that run's Python baseline came in at 7.47
µs/step against a stable median of 6.6. The Python engine has been observed at 5.9, 6.5 and
7.5 µs/step for identical code across sessions, so **a ratio taken against a number recorded
on another day measures the weather**. `ttr bench` now takes a median of `--repeat` runs and
interleaves engines per configuration so both see the same thermal state.

One optimization tried and **reverted**. Profiling put the per-length pay-slot table at ~27%
of a claim scan (48 iterations regardless of the hand), so it was rewritten as bitmasks
costing `sum(min(reach[c], max_len))`. End to end: 0.145 vs 0.143 µs/step — no change.
Reverted on the same reasoning Phase 1 used for its sorted-prefix pay table: identical
measurement, unearned complexity. Recorded so nobody tries it a third time. Legality is
**81% of a step**, so any real win has to come from there.

### What the differential harness found, and what it taught

Byte-identical over **100k seeds x 7 (map, seat-count) configurations -- 700,000 games,
compared at every step, zero divergences.** That is wider than §14 asks for: the criterion
is 100k seeds x {2,3,4,5}P on one map, and this covers USA 2-5P *and* mini 2-4P. All 84
golden replays reproduce their recorded final hash *and* scores.

Compared at **every** step: `state_hash`,
`position_hash`, sorted `legal_actions`, `is_terminal`, `current_player`, and at the
terminal the longest trails, itemized breakdown, final scores, winners and `returns`.

Two findings worth more than the port itself:

- **CPython's `sum()` is Neumaier-compensated; Rust's `Iterator::sum` is not.** They
  disagree in the last ULP on `[0.0, 1.0, 2/3, 1/3]`, which propagated into every seat's
  `returns()`. Caught **only** because returns are compared exactly — a tolerance would have
  hidden it, and would equally hide a real difference in the formula. Fixed by transcribing
  Neumaier into `numeric.rs`; Python is the oracle and compensated summation is also strictly
  more accurate, so this is not a fidelity-for-parity trade. Two plausible culprits were
  ruled out first: FMA contraction on aarch64, and Rust parsing `if c {1.0} else {0.0} / n`
  as `if c {1.0} else {0.0/n}` (it does not, but the expression is now parenthesized).
- **A fast tier that only drives USA 2P is worthless.** Deleting the end-of-turn refill from
  Rust survives 60 seeds of USA 2P/3P/4P undetected, because reaching it needs deck *and*
  discard to run dry. It is caught at mini seed 0 and USA 5P seed 8. `FAST_CONFIGS` is
  shaped by that measurement, which is recorded next to it. **Pick the fast tier's shape by
  mutating the engine and seeing what catches, not by taking the biggest map.**

The harness reports *where*, not just *that*: a hash mismatch prints the first differing
serialized **field** and a one-line reproduction. Field-wise using each side's own
`deck_len`, because a reshuffle at a different moment changes the image length and a
byte-offset diff then blames the layout for what is a value difference several fields
earlier.

### Observation encoder

3355 dims on USA, 1169 on mini, driven entirely by the generated feature table. Verified
over 4463 observations — every seat, every map, every seat count, sampled every 7 steps
through full games plus the terminal — with **zero differing slots**, compared exactly on
f32. Sampling through the game is the point: on an opening position `remaining_cost`,
`fragility`, `on_my_steiner_tree`, `extends_my_chain` and `is_dead` are all identically
zero.

The **thermometer bucket edges are now generated into Rust** alongside the layout. Before
this the table guaranteed both encoders agreed on a thermometer's *width* while its step
positions were re-typed by hand on each side — a divergence that shows up as a wrong value
under a perfectly correct layout, which is the hardest kind to find.

One documented claim was withdrawn rather than left standing. The encoder header first
asserted that computing in f32 instead of narrowing from f64 "would disagree in the last
bits on values as ordinary as 1/45". It does not: over every divisor this encoder uses,
across the full numerator range, the two are bit-identical, and a mutation to direct-f32
division was not caught by 20 seeds. The real reason to compute in f64 is that it matches
Python's arithmetic *structurally*, so agreement does not depend on the ranges being benign.
That is now a Rust test instead of a sentence.

### Deviations from PLAN.md, all deliberate

- **`State` is `Clone`, not `Copy`** (§5.1 says `Copy`). It carries the action history
  exactly as Python's does. Everything `Copy` was for still holds: the POD arrays clone as a
  memcpy, `clone_into` reuses the destination's allocation, and search runs with
  `track_history` off.
- **rayon is pool-*sized* to the performance cores, not pinned to them** (§8.3 says pin).
  macOS exposes no thread-affinity API — no `sched_setaffinity`, only a QoS hint the
  scheduler may ignore. Sizing from `hw.perflevel0.logicalcpu` is what is achievable, and
  the difference is recorded in `vecenv.rs` rather than left as an unmet claim.
- **§14's "both chance modes" is amended to sampled only**, for the reasons above.
- **§14's ≥50× is met batched and missed single-threaded on the USA map**, as measured
  above.

### Also shipped

The extension carries a hand-written `.pyi` plus `py.typed`, because a compiled module is
untyped and every consumer from here to Phase 8 imports it. A test compares the stub against
the real module in **both** directions — stubbed-but-absent being the dangerous one, since
it type checks and fails at runtime — and was verified to catch a deliberately bogus entry.

Three PyO3 traps are in GOTCHAS: `extension-module` breaking a bare `cargo build` on macOS,
`panic = "abort"` being incompatible with unwinding into CPython (and not overridable
per-package), and a `Clone` pyclass's automatic `FromPyObject` silently copying an RNG
handle at the call boundary — which would leave the caller's stream unadvanced and make
every determinization identical.

### Two operational notes

`make bench-check` needs an idle machine. Run alongside the nightly sweep under `-n auto`,
pytest-benchmark reports a 40–80% "regression" that is pure core contention, with a
`PerformanceRegression` traceback that names your code. Measured, not hypothesised — the
same gate passes cleanly on a quiet box. That is also why CI asserts a *ratio* and leaves
the absolute figures to local runs.

The nightly sweep takes ~20 minutes wall-clock under `-n auto` on 12 cores. Redirecting it
through `nohup` can lose pytest's final summary line; the per-test progress characters are
the reliable signal, since a failure prints `F` inline as it happens.

### Next

**Phase 3 — H0–H4 in Rust with config-driven constants, plus `eval/`.** The engine they run
on is now ~46× faster single-threaded and ~300× batched, which is what makes a 10k-game
arena a few seconds rather than a few minutes. Watch the §14 Phase 3 traps: every heuristic
must exercise every action type on **both** maps (the published prior art's fatal bug), and
win-rate matrices must measure both seatings rather than mirroring one.

---

## 2026-07-26 — Phase 1: the Python reference engine

Complete. `make lint type test` green, 450 tests (434 in the fast suite), engine
coverage 98%.

### The gate: docs/CONTRACT.md

Written first, because everything downstream depends on it and PLAN.md §5.8 makes it the
Phase 1 → Phase 2 gate. It pins the PRNG, the draw procedure and `state_hash()` bit for
bit, with machine-checked vectors in `tests/golden/contract_vectors.json`.

The PCG-XSH-RR 64/32 implementation reproduces **O'Neill's own `pcg32-demo` output** for
seed (42, 54). That matters more than matching our own vectors: a Rust port can be checked
against upstream, so both sides being wrong in the same way is caught. Two things a port
gets wrong quietly are called out and tested — the output permutes the *old* LCG state, and
the rotation is `(-rot) mod 32` rather than `32 - rot`, which differ only at `rot == 0`.

Fisher–Yates direction and the bounded-draw method are contract, not style: ascending
Fisher–Yates and Lemire's bounded generator are both equally correct and both produce
different values from the same stream.

**Three deviations from PLAN.md, all deliberate and all in the contract doc:**

- `state_hash()` is **blake2b-64, not FNV-1a-64**. FNV-1a is a per-byte Python loop costing
  ~40 µs over a ~450-byte state — about 25× everything else `state_hash()` does — and the
  differential harness calls it after *every* step of 100k games. blake2b is stdlib, ~1 µs,
  has a mature Rust crate, and is already the project's hash for `DATA_HASH` and seed
  derivation, so there is one primitive instead of two.
- The **locomotive is card type `n_colors`, not a hard-coded 8.** TTR-mini has six colours,
  so its locomotive is card type 6. Hard-coding 8 works on the USA map and silently
  corrupts mini.
- Initial ticket offers are dealt **one seat at a time** rather than all up front. Identical
  cards either way (the deck is long enough that a return never wraps into a later seat's
  deal, which a test enforces per map), and it keeps the pending offer a single field.

### Board data

One generator parses RULES.md and emits three checked-in artifacts: `usa.toml`,
`board_gen.py`, and `crates/ttr-core/src/board_gen.rs`. Emitting both languages from one
canonicalized spec is what makes the two engines structurally incapable of disagreeing about
the board — a data file parsed independently on each side would reintroduce exactly that
risk at the root of differential testing.

Index order is **derived, never taken from file order**: cities and colours sorted, segments
and tickets sorted by normalized endpoints. A re-transcription of the map in a different row
order therefore produces byte-identical output.

**TTR-mini ships as a data file, not a code path**: 14 cities / 24 pairs / 30 segments / 101
spaces / 14 tickets / 54 cards, 20 trains, max 4 seats. Against the prior art's mini map it
keeps 6 colours, max route length 5 and 6 double routes — dropping those removes colour
scarcity, the high-commitment end of the scoring curve, and blocking, i.e. most of what
makes TTR interesting. Ticket points are shortest-path costs in train cars, which a test
asserts rather than trusts.

### Engine

Every §5.2 rules edge case implemented next to a comment saying what it guards against, and
each with a named test. The ones worth repeating:

- The **3-locomotive flush has both locks**: it only fires when the available pool still
  holds three non-locomotives (an all-locomotive pool would cascade forever), and a hard
  cascade cap backs that up. `validate()` asserts the converse — 3+ locomotives face-up is
  only legitimate when the guard was the reason. That is the assertion most engines lack.
- **Double routes differ by seat count.** 2–3P marks the sibling `CLOSED`, a distinct
  sentinel from "owned" because blocked and enemy-held are very different to a blocking
  heuristic; 4–5P leaves it open to others and denies it only to the owner.
- The `hand[c] >= 1` guard on claim payments, without which a hand of pure locomotives makes
  all eight gray pay slots legal *and identical*.
- Reshuffle is **lazy at draw time**, so "deck empty, discards available" stays
  distinguishable from "both empty" — they have different legal actions.

Two things fell out of implementing it that the plan did not anticipate. The display is now
**refilled at end of turn** as well: without it, once every pool empties the display stays
empty forever, since only *taking* a face-up card would trigger a refill. And `step()`
records the action in history **after** validating, because a rejected action was leaving a
phantom entry that would make the replay of that game diverge.

### Throughput — the one exit criterion missed

**5.9 µs/step: ~1100 full USA 2P random games/s, ~2900 on TTR-mini.** PLAN.md §14 asks for
≥2000 playouts/s/core. Mini clears it; USA does not.

Profiling says there is nothing left to remove: claim legality is about a third of the time
and the rest is spread across a dozen small functions. Two rounds of optimization (a
discard fast-count, `list.count` in the flush check, an early-out refill, a sorted-prefix
pay-slot table) moved it from 965 to ~1100 and no further; the sorted-prefix version
measured identically and was reverted rather than kept as unearned complexity.

This is worth stating plainly rather than hiding: the plan's own §5.3 measured 4–8 µs for a
realistic claim mask, which at ~155 steps a game is 800–1600 games/s. The 2000 figure and
the 4–8 µs figure were never consistent with each other. **Closing that gap is what Phase 2
exists for**, and the number is now recorded by `ttr bench` so the ≥50× target has a real
baseline.

### Tests

450 tests. `tests/unit/engine/test_rules.py` walks the §5.2 checklist one named test per
item, with positions rigged directly by `tests/rig.py` (which keeps card conservation exact,
so `validate()` still applies to a rigged state). `tests/property` sweeps 25 seeds across
every (map, seat count) asserting `validate()` after every single step.

Three properties are worth naming:

- **An illegal action can never get through `step()`**, probed action-by-action, and a
  rejected action leaves the state byte-identical including its history.
- **Environment randomness does not depend on agent behaviour** — two games on one seed
  whose agents diverge still hold the same shuffle. That is the property paired evaluation
  rests on, and lazy count-based dealing would break it with no error anywhere.
- **Two guards on the guards**: a seed in the sweep really does reach a reshuffle, and one
  really does trigger a flush. An untested branch that never runs proves nothing.

The longest trail is checked against an **independent oracle** — every permutation of the
owned segments, longest valid prefix — over hand-built shapes and 300 subgraphs from real
games. It shares no code with the optimized version, which matters because that has four
layers and a bug in any of them would otherwise be invisible. The Steiner DP is checked
against the three-terminal closed form, exhaustively on mini.

`tests/golden/replays.bin` holds **84 finished games** across every map and seat count. A
rules, draw-order, PRNG or scoring regression shows up there as a concrete failing game with
a seed you can step through, rather than as a drifting win rate noticed three weeks later.

### Agents (throwaway) and the observation spec

The throwaway H0/H1 and flat-MC stub are **API exercise, not deliverables** (§8.1
mitigation 1): they put `clone()`, `clone_into()`, `legal_actions()` and `step()` under
search-like load while the interface is still free to change. Measured: H1 beats random ~95%
on USA and ~87% on mini, and flat MC with random rollouts beats random — which is the
de-risking signal from §13 that the rollout plumbing works.

Every H1 constant is a **fraction of the map's own train supply**, never an absolute, and a
test asserts H1 exercises every action type on both boards. That is the prior art's fatal
bug reproduced as a regression test.

The observation layout is a **declarative table** generated into both languages
(§8.2): 3355 dims on USA, 1169 on mini, with opponent slots pinned at four so one network
plays any seat count. The reference encoder is pure Python with no numpy — a test asserts it
imports with both torch and numpy banned — because it is the oracle Phase 2's Rust encoder
gets checked against.

Two more deviations recorded: the observation is 3355 dims rather than the ~2000–2800 the
plan estimated (the 100×9 required-colour block is the difference and §6.2 needs it as an
input for the colour-symmetry regularizer), and the claim-mask buckets number 45, not the 33
§5.3 guessed.

### Next

**Phase 2 — the Rust core.** The gate is passed: the PRNG, draw procedure and `state_hash`
are frozen with test vectors, the board data is generated into both languages, the
observation spec is a table in both languages, and the golden corpus gives the differential
harness something to fail against on day one. Compare at **every step**, not just the
terminal — terminal-only comparison tells you *that* you diverged, never *where*.

---

## 2026-07-26 — Planning, Step 0, and Phase 0

### Planning

Researched and wrote the full implementation plan ([PLAN.md](PLAN.md)). Four decisions were
put to the user and confirmed:

- Pure-Python reference engine first, then a Rust core via PyO3/maturin, with the Python
  engine kept permanently as a differential-testing oracle.
- Engine supports 2–5 players; training and evaluation target 2P first.
- Algorithm ladder runs through search + learning (heuristics → PPO self-play → ISMCTS with
  learned policy/value priors), not model-free only.
- Rich terminal client now, browser SVG map later.

**Phase order was changed after the plan was first written.** The Rust core moved from
Phase 4 to **Phase 2, ahead of all agent work**, at the user's request — a fast engine makes
agent iteration cheap, and abandoning an unproductive approach costs minutes instead of
hours. A second benefit surfaced while reworking it: H3 doubles as the ISMCTS rollout
policy and must live inside Rust anyway (a rollout crossing the FFI boundary per step
defeats the batching design), so building agents *after* the port means writing the
heuristics once rather than twice. The cost — freezing the engine API before agents and
search have exercised it — is mitigated by throwaway H0/H1 agents in Phase 1, designing the
search hooks in from day one, and explicitly budgeting one API revision at the start of
Phase 5.

### Prior art

Reviewed the one published attempt: Yang et al., *"Reinforcement Learning Agents Playing
Ticket to Ride"*, IEEE Access 11:60737–60757, 2023 (doi 10.1109/ACCESS.2023.3287100). Six
ideas were folded into the plan (§1) — most usefully the **ticket reward redistribution**
(−points on keeping a ticket, +2× on completion) and the **"threatened edge" primitive**
(an unclaimed edge that would merge two disconnected components of an opponent's network,
which is a much sharper notion of blocking than "a route they might want").

Their results should not be treated as evidence of agent strength: their map is 8 cities /
4 colors / max route length 3 / no double routes, and their heuristic baselines are lifted
unmodified from a public repo whose ticket-drawing thresholds are hard-coded at 15 trains —
on their 10-train map those conditions can never fire, so every baseline plays its opening
tickets and never draws more. Their round-robin matrix is also mirrored rather than
measured, so first-player advantage is confounded into every cell. Two process lessons were
adopted as a result: heuristic constants must be config-driven and re-tuned per map (with a
test asserting each heuristic exercises every action type), and win-rate matrices must
always measure both seatings.

Their strongest finding *does* validate a choice already made: their self-play agent had the
lowest average score yet beat every heuristic-trained agent head-to-head, because their
reward was pure score. **Optimize win probability, not score.**

### Step 0 — RULES.md normalization

At the user's request, made RULES.md internally consistent:

- `pink` → `purple` (7 occurrences, all in the map table). The rules prose already called
  this color "Purple"; only the map table disagreed. `PURPLE` is now the canonical name.
- `Montréal` → `Montreal` (5 occurrences: 2 in prose examples, 3 in the Tickets table). The
  map table already spelled it without the accent.

Verified after the change: 36 cities / 78 pairs / 100 segments / 309 spaces / 30 tickets,
44 gray + exactly 7 segments of each of the 8 colors, 22 double routes, graph connected,
and — the point of the exercise — **every ticket endpoint now matches the map spelling
exactly, with zero normalization**. Before this, three of the thirty tickets would have been
silently dropped or raised `KeyError` in a naive parser.

### Phase 0 — scaffolding

Complete. `make lint type test` green, `ttr version` works, nothing installed that isn't
needed.

- `pyproject.toml`: `requires-python = ">=3.14,<3.15"`; base deps numpy/msgspec/typer/rich;
  `rl` and `web` optional extras; dev dependency group; `[tool.uv] environments`;
  pytorch-cpu index for Linux; ruff, ty, pytest, and coverage config.
- Package tree under `ticket_to_ride/` per PLAN.md §2, plus `tools/`, `tests/`, `configs/`,
  `docs/`, `benchmarks/`. `main.py` deleted.
- `cli/app.py` with the `ttr` entry point.
- `Makefile`, `.pre-commit-config.yaml`, `.github/workflows/ci.yml`, `.gitignore` additions.
- Tests: import-boundary guard and RULES.md structural invariants (10 tests).

**Verified rather than assumed** — the Python 3.14 risk flagged during planning is real but
resolved: `uv lock` produces `torch-2.13.0-cp314-cp314-macosx_14_0_arm64.whl`. The
`torch>=2.13` pin is load-bearing, not cosmetic; see [GOTCHAS.md](GOTCHAS.md).

### Phase 0 addendum — mypy replaced with ty

At the user's request, swapped mypy for Astral's `ty` (0.0.63). Roughly **35× faster**
(0.04 s vs ~1.5 s), which matters for the edit loop.

The swap is not one-for-one. ty is inference-based and has **no `disallow_untyped_defs`
equivalent**, so an unannotated function would type check clean — exactly what
`mypy --strict` existed to prevent. Ruff's `ANN` ruleset now covers that half, with `ANN401`
ignored (`Any` is occasionally correct for `**kwargs`). The division is: **ty answers "are
these types consistent?", `ANN` answers "are these functions annotated at all?"** Removing
either leaves a hole.

Both were verified to actually fire, not assumed: a probe assigning `int` to `str` produced
`error[invalid-assignment]`, and an unannotated `def f(x)` produced `ANN001` + `ANN202`. The
`[tool.ty]` config keys were confirmed genuinely recognized (a bogus key is rejected), since
a config that looks applied but is silently ignored is the failure mode here.

This forced one CI restructure: ty must see torch to resolve imports under `rl/`, so
`typecheck` (syncs `--all-extras`) is now a separate job from `lint` (ruff only, no torch).
`test-fast` remains completely torch-free.

### Next at the time

Phase 1 — the Python reference engine. See the entry above for what actually happened.
