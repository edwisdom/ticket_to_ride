# Lab notebook

Raw material for the write-up we want to do once a bot is superhuman at two-player Ticket to
Ride on the US map. This is not the write-up. It keeps the parts that are hard to recover
later: why we chose something, what surprised us, what went wrong, what we gave up.

[WORKLOG.md](WORKLOG.md) has the full detail. Dates here point to its entries.

**Add to this file when** a decision could have gone another way, a result changes our mind,
or something breaks in a way worth telling. A few lines are enough:

> **What we decided or saw** (date). Why. What it cost. How it turned out, filled in later.

## The claim we want to make

A bot, trained on modest hardware, that beats the best human players at two-player Ticket to
Ride (US map) over enough games to be sure.

| | Today, 2026-12-30 |
|---|---|
| **We can say** | A correct, fast engine for the full game. A learned agent that beats every scripted bot we have after about 11 minutes of training on one laptop. A clear case of a rating that misled us. |
| **We can't say yet** | Anything about strong human players: Edwin is the only person who has played. That a learned agent can play tickets. Anything about 3–5 players or other maps, where no agent has been trained past a quick test. |

## Timeline

| When (2026) | What | Headline |
|---|---|---|
| Jul 26 | Plan, project setup | Optimise winning, not score |
| Jul 26 | Phase 1: Python engine, written to be obviously correct | About 1,100 games/s; the target was 2,000 |
| Jul 27 | Phase 2: Rust engine | Identical to Python at every step of 700,000 games; about 45,000 games/s on one thread |
| Jul 27 | Phase 3: scripted bots H0–H4, rating system | H3 becomes the fixed reference point |
| Oct 15–17 | Python engine retired, input encoder rewritten | 14x faster encoder; a planning bug found |
| Oct 17 | First learning test, on a small map | Beats H1 99.6% after 21.5 s of training |
| Oct 17–18 | Phase 4: web client | Edwin starts playing the bots |
| Oct 18 | Scripted bots H4–H6 improved | H6 rated 1876, 212 above H5 |
| Oct 19–20 | Phase 6.0: learned agents | About 2020, by rushing and ignoring tickets |
| Dec 29 | Fresh look at the project | The network was never shown the tickets it was choosing between |
| Dec 30 | First agent trained with the offer visible | It chooses sensibly, still rushes, and is no stronger |

## Decisions, and why

**Optimise winning, not score** (Jul 26). A bot that maximises points plays differently from
one that maximises wins. *How it turned out:* right in principle. It also meant that when
rushing won games, nothing in the objective pushed back.

**Write the engine twice** (Jul 26–27). A plain Python version first, then Rust, required to
match at every step. Rules bugs in this game are easy to make and hard to see, and a bot
trained on wrong rules is worthless. *Cost:* two engines to maintain. *How it turned out:*
the match was exact, and Python was retired in October because Edwin saw it as duplicate
code. A frozen set of 71,400 recorded games and small brute-force checks do its job now.

**Rust before bots** (Jul 26). Edwin moved the fast engine ahead of the agents. *How it
turned out:* October's experiments took 10 to 40 minutes each because of it.

**Hand the network the hard geometry** (Jul 26). The engine works out how many trains a
ticket still needs, which routes are on the plan, and so on. Networks learn connectivity
slowly. *How it turned out:* a plain network was enough to pass every scripted bot. *The
price:* the network knows only what we thought to include. See "The offer nobody showed".

**A ladder of scripted bots before any learning** (Jul 27). We needed a yardstick that
doesn't move. H3's rating is fixed and its behaviour is fingerprinted, so a change to it
can't go unnoticed. *How it turned out:* very good for comparing scripted bots, misleading
for learned ones, which can win by exploiting the ladder's habits.

**Play every deal from both seats, and count deals rather than games** (Jul 27). It removes
luck of the draw and first-player advantage from comparisons.

**A web client instead of a terminal one** (Oct 17). Edwin wanted to play and watch. *How it
turned out:* a person playing found weaknesses that bot-against-bot games hadn't shown.
Edwin beat H3 by 123–4, which led to a stronger H3 (+36).

**Improve H3 in place** (Oct 18). No frozen copy of the old one was kept. *Cost:* every
earlier rating is on an older scale.

**Keep experiments on the laptop** (Oct 17). Cloud runs were proven to work and to give
identical games (12,800 of them, for half a cent), then set aside. *Still open:* when a
bigger machine is worth paying for.

**Start learning against scripted bots, then self-play from there** (Oct 19). It was the
quickest route to a competent agent. *How it turned out:* quick, but every self-play and
league agent inherited the first one's rush. Self-play from scratch has not been tried.

**Put the style league (Phase 6.1) on hold** (Dec 29). *Proposed, not decided.* The argument
was that blind ticket choices explained the rush, so a league would be treating the wrong
problem. *How it turned out:* the next day's test removed that argument. It stays on hold for
a weaker reason: its key ingredient, an agent that starts out playing tickets, can be tried
alone first. See [NEXT_STEPS.md](NEXT_STEPS.md).

**Test the explanation before building on it** (Dec 30). We trained one agent on a scratch
copy of the input fix instead of first putting the fix into the main code. *How it turned
out:* 28 minutes of training showed that the explanation was only part of the story, before any
plan rested on it.

## What we observed

### About the game

- **Going first is a small edge:** 50.7% between scripted bots on the US map (95% interval
  50.0 to 51.4).
- **Blocking gained the scripted bots little with two players and cost them with four.** Even
  a bot that could see its opponent's tickets gained only about 10 Elo from it. With more
  players, a block helps every rival as much as it helps you.
- **But blocking beat the rusher.** The agent trained to beat it won mostly by claiming double
  routes, where one claim closes both tracks.
- **Routes matter more than we assumed.** H6's 212-point jump came from choosing a network by
  the points its routes score, instead of by tickets alone.
- **Treating trains as a budget helped** (H4, +81). Planning the whole game around the cards
  in hand did not.

### About learning

- **It passed the scripted bots fast.** From random play to H6's level took 50M decisions,
  about 11 minutes. It levelled off near 2020 by about 120M.
- **It got there by rushing.** Per game: 2.0 tickets kept, 0.01 completed, none drawn, about
  −23 points from tickets. It took the longest-route bonus in 89% of games and ended them
  before the scripted bots could finish. Tickets completed *fell* as it trained, from 0.21 a
  game early on.
- **It gives up on drawing tickets in 40 seconds.** The chance of drawing on any one turn
  falls from 1 in 12 to 1 in 60,000 by 3M steps and to about one in a million by 5M. It never
  really recovers, so the agent doesn't find out whether drawing pays once it plays well.
  October's run and the December 30 run both did this. PLAN.md had named it the most likely
  failure. The speed depends on the bonus we pay for varied play. In short self-play trials,
  October's size left 1 draw in 1.8 million turns by 3M steps; 20 times that left 1 in 170.
- **A high rating hid a weak player.** That agent beat every scripted bot, then lost 81% of
  its games to a new agent trained for ten minutes to beat it.
- **Self-play from the rusher became narrow.** It beat its own starting point 80% of the time
  while its rating against the scripted bots fell to 1973. Its play lost most of its variety
  (entropy 1.3 to 0.36).
- **A beginner can't learn from a master.** A new agent trained only against the self-play
  champion won 0 games in 30M decisions, because it never saw a win to learn from. Started
  from a competent agent instead, it reached 60%.
- **The league made agents harder to beat but not different.** Purpose-trained challengers
  scored 54–58% against it, where one had scored 81% against the rusher. (They started from
  different places, so the two figures aren't strictly comparable.) The loss of variety
  stopped too. Every competitive member still rushed.
- **A 4x larger network was about 170 Elo worse** in the same training time.

### About people

- **Edwin beat H6 in 8 of 9 recorded games** (128 points to 87 on average). Nine games are
  consistent with a true win rate anywhere from 52% to 99.7%.
- **Edwin scores like the rusher on routes and finishes tickets too:** 86 route points to the
  agent's 89, and +34 ticket points to its −23.
- **Edwin draws tickets late and keeps what fits.** Five draws in the nine games, all from
  turn 50 on, in games of about 72 turns. Each time Edwin's own tickets were already done and
  7 to 19 trains were left. The ticket kept was the one needing the fewest trains (3 to 6; one
  tie), worth 10 to 20 points. All five were completed.
- **Edwin's track is better placed for this than the agents' is.** With 12 or 13 trains left,
  drawing three tickets would turn up one within 6 trains 82% of the time for Edwin and 76%
  for H6. For October's agent it's 59%. For the agent that sees the offer it was 72% halfway
  through training and 56% at the end: as its rush improved, tickets fitted it less.
- Nobody has played a learned agent yet.

## The offer nobody showed (found Dec 29)

*Probably the most useful story here so far, because the fault was real and still wasn't the
main cause.*

**What was wrong.** When an agent chooses which tickets to keep, its input doesn't say which
tickets are on offer. It learns what a ticket is only after keeping it. This was true of every
learned agent before December 30.

**Evidence.**

- 3,000 opening deals with 2,121 different offers produced one identical ticket input.
- Agents keep two tickets worth 23.2–23.4 points on average. A random pair is worth 23.3.
- They drop the most valuable of the three 34–38% of the time. Chance is 33%.
- Letting a simple rule keep the two cheapest tickets, with no training, took one October
  agent from 2046 to 2082 and another from 1971 to 2008. Each figure is from 2,048 games per
  opponent, with an interval of about ±16.

**How we missed it.** We put great effort into proving that the encoder matched its
specification, bit for bit, over hundreds of thousands of games. Nobody asked whether the
specification held what each decision needs. A test can only check the question it was given.

**What it cost.** We saw the symptom straight away and explained it: rushing is close to the
best reply to these bots. That may even be right, but it kept us from looking at the input. We
worked on rewards and opponents instead, and tried five things in one night. Some helped in
other ways, but none brought ticket play.

| Tried on Oct 19–20 | Result |
|---|---|
| Reward progress on tickets | Back to the rush |
| Pay a bonus for ticket points | Completions reached 0.42 a game, then fell to 0.15 as winning took over |
| Force some late ticket draws | Completions rose from 0.08 to 0.14 a game in training |
| Self-play | Narrower rushing |
| A league with purpose-trained challengers | Harder to beat, still rushing |

**What would have caught it.** Comparing the agents' ticket choices with random ones. Or a
test that whenever two positions differ in something the player can see, the input differs.

**What happened when we fixed it** (Dec 30). We repeated October's first run and changed only
the input. The unchanged code, on October's settings, first reproduced that run's opening 1.5M
steps to within two parts in a million, so nothing else had changed. PLAN.md's bar is one
completed ticket a game.

| | Offer hidden (October) | Offer visible |
|---|---|---|
| Rating, average from 100M to 120M steps | 1994 | 1995 |
| Points in the opening pair it keeps (random 23.3, cheapest 19.0) | 23.4 | 19.2 |
| Elo lost when its picks are made at random | 3, within the error | 36 |
| Ticket points a game against H6 | −23.0 | −18.7 |
| Tickets completed a game against H6 | 0.01 | 0.03 |
| Extra tickets drawn in 2,048 games | none | none |

(Below the first row, October's figures are for its finished agent, at 183M steps.)

The agent used the new information to lose less on tickets, not to play them. It worked out for
itself the two-cheapest rule we had tried by hand, and forcing that rule on it changes nothing
(2005 against 2006). Its picks are worth 36 Elo and yet it is no stronger overall, so the rest
of its play must be slightly weaker than October's. With one run of each, that could be luck.

**What we took from it.** The explanation fitted every fact we had: the identical inputs, the
random choices, the remedies that failed. It was still only part of the story. There was one
warning, and we had written it down: the agents could always see the tickets they *held*, and
didn't finish those either.

**What we think now** (not tested yet). At least two things keep an agent off tickets, and we
have only ever tackled one at a time. It couldn't see what it was choosing, and it stops
trying tickets before it is good enough to use them. Forcing ticket draws, in October,
addressed the second while the first was still there. This run fixed the first and left the
second. It is also possible that rushing really is the best reply to these bots, and then only
different opponents will change it.

## Other things that went wrong

- **The plan feature was cut short** for 43–44% of open tickets in H3 games, because a
  route search could step back and forth over track the player already owned. Found on Oct 16
  by comparing with a slow, simple version. Play had looked fine.
- **Tests that couldn't fail.** Two old tests could never fail for the reason they were
  written; one passed with the code it guarded deleted. Since then we break the code on
  purpose to see which test notices.
- **A crash that read as a pass.** `cargo test` crashed after printing a page of passing
  tests, and nobody scrolled down for a whole phase.
- **Illegal moves from a library.** PyTorch's sampling on Apple GPUs sometimes picked moves
  that had been ruled out. We sample another way now.
- **Constants that didn't travel.** Bots tuned for two players got worse with four, and some
  never drew a ticket on the small map.

## Tradeoffs that keep coming back

- **Engineered input or learned input.** Engineering made learning fast on a laptop. It also
  put a ceiling on what the agent could know, and we couldn't see that ceiling.
- **A cheap yardstick or an honest one.** Rating against scripted bots takes seconds. It
  can't tell strength from exploiting those bots. Challengers trained to beat the agent are
  more honest and take ten minutes each. People are the real test, and the scarcest.
- **A quick start or a clean start.** Scripted opponents gave a strong agent in minutes, and
  its habits stayed in everything trained from it.
- **Proof or questions.** Exact checks are satisfying and caught real bugs. They also made us
  feel safer than we were.
- **Strictness or continuity.** Old checkpoints refuse to load when the input changes. That
  prevents silent mistakes, and it means each fix cuts us off from past agents.

## Numbers worth a figure

| Figure | Data |
|---|---|
| Rating against training time, with each scripted bot marked | `20261019-215719-scripted-…/metrics.jsonl` |
| Rating against how beatable each agent is | WORKLOG, 2026-10-19 |
| Points per game from routes, tickets and bonus: Edwin, the rusher, H6 | `play.db`, plus the runs above |
| Ticket choices against random and cheapest | "The offer nobody showed", above |
| Rating and tickets completed during training, before and after the fix | [data/2026-12-30-offer-visible.csv](data/2026-12-30-offer-visible.csv) |
| How fast ticket draws disappear | [data/2026-12-30-ticket-draws.csv](data/2026-12-30-ticket-draws.csv) |
| How close unseen tickets are for Edwin, H6 and the agents | WORKLOG, 2026-12-30 |

October's curve: 356 at the start, 1518 at 10M decisions, 1654 at 20M, 1739 at 30M, 1867 at
40M, 1912 at 50M, 1979 at 101M, 2019 at 121M, 2040 at 183M. One run, 40 minutes.

**These files are not in git and exist in one place each.** The runs are in
`.claude/worktrees/game-ui-heuristic-testing-faef81/runs` and Edwin's games against H6 in
`.claude/worktrees/rtk-removal-f18a26/runs/play.db`. The 123–4 win over the old H3 isn't in
either database, only in the worklog. The December 29 scripts, their output and the trial
fix are in `.claude/worktrees/eager-driscoll-1a583f/runs/2026-12-29-fresh-look`, and the
December 30 run is next to it in `runs/20261230-001513-offer-visible-nogit`.

## Related work

| Work | Why it matters to us | Checked? |
|---|---|---|
| [Superhuman Stratego](https://arxiv.org/abs/2511.07312) (2025) | Self-play from scratch plus search. 15 wins, 4 draws and 1 loss against the most decorated player. 16 H100 GPUs for a week. | Main text |
| [Superhuman Generals.io](https://arxiv.org/abs/2606.23348) (2026) | Self-play from scratch, no search, no league. Beat the two strongest humans 189–67 and 32–18. | Main text |
| [Policy gradients in hidden-information games](https://arxiv.org/abs/2502.08938) (ICLR 2026) | Plain methods like PPO match or beat specialised ones, on five small games. | Main text |
| [AIVAT](https://arxiv.org/abs/1612.06915) (2016) | A way to need far fewer games when testing against people. | Search summary only |
| [Yang et al.](https://doaj.org/article/1e3bf9b267ca45548ba722a2f549166c) (2023) | PPO on a reduced Ticket to Ride. Judged weak evidence in July. | In July; not reread |

We have found no published claim of a superhuman Ticket to Ride bot, after one search.

## Open questions

- What gets an agent to play tickets: self-play from scratch with more exploration, or
  starting from one that already plays them? (Trials so far lasted 30 seconds: long enough to
  see ticket draws survive, too short to see tickets completed.)
- How much do two runs differ by luck alone? Every setting so far has been run once.
- How good is the rush against a strong person?
- How far does one laptop night of self-play get?
- How strong are the best two-player US-map players, and how would we get games with them?
- How much would search add, and is it needed at all?
