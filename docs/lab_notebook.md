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

| | Today, 2027-01-01 |
|---|---|
| **We can say** | A correct, fast engine for the full game. An agent trained from scratch, in three nights on one laptop, that beats every scripted bot and every earlier agent of ours, and works out its opponent's tickets from the track. It beats the best rival network we know of in two games of three, as long as that one doesn't look ahead too. Two clear cases of our own yardsticks misleading us. |
| **We can't say yet** | That it's the best program. When neither looks ahead, DeepTTR's large network still beats ours, 56 to 44. With both looking ahead, ours won 59 of 100 games against its small network, too few to be sure, and it hasn't met the large one that way. Anything about strong human players: Edwin is the only person who has played our bots, and has played a learned one twice, winning once. That the same nights would turn out as well a second time. Anything about 3–5 players or other maps, where no agent has been trained past a quick test. |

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
| Dec 30 | A night of self-play from scratch | 2143. Beats every October agent at least 95% of the time, and finishes a ticket a game |
| Dec 30 | First games between a person and a learned agent | One win each. The loss exposed a blind spot, and look-ahead that sees it beats the plain agent two games in three |
| Dec 30 | A friend of Edwin's plays it too | They lose two of three, the first by a slip on the last turn |
| Dec 30 | Look-ahead becomes an agent people can play, and the web client gets a bigger map | 66% against the plain agent over 340 games. Its win rates turn out far too rosy |
| Dec 31 | Research into guessing hidden information | Superhuman Stratego was built the way we are going. A rival Ticket to Ride program turns up |
| Dec 31 | The agent guesses its opponent's tickets | 71.5% against itself without the guess. Against DeepTTR's network it turns 43% into 59% |
| Dec 31 | A second night of self-play | Beats the first night's network 64% of the time, over 20,000 games |
| Dec 31 | First games against another program | DeepTTR's network beats our newest one in 61.5% of games. Our full agent, looking ahead, beats that network in 59.2%. When DeepTTR looks ahead too, on its small network, ours wins 59 of 100 |
| Dec 31 | The friend plays our newest agent twice | It wins both, 122–107 and 118–105 |
| Jan 1, 2027 | A third night, with random hands of tickets to practise on | Beats the second night's network 57% of the time. Against DeepTTR's network it wins 43.6% of 3,000 games, up from 37.4%, and 65.6% when it looks ahead, up from 59.2% |
| Jan 1, 2027 | We take our lost games against DeepTTR apart | Our network alone loses 22 in 100 by its late routes, and more practice doesn't find the better ones |
| Jan 1, 2027 | A bolder look-ahead gets its match | 67.7% against DeepTTR's network, where today's rule wins 66.4% of the same 2,000 games. We had asked for 2.5 more, so it stays off |
| Jan 1, 2027 | New training settings pass a trial | In the same 35 minutes they beat the old ones 50.5 to 49.5. Against DeepTTR's network they win 42.6%, the old ones 39.1% |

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
Edwin beat H3 by 123–4, which led to a stronger H3 (+36). Edwin's games against a learned agent
changed the client in turn: the map was too small to follow, so on December 30 it grew to fill half to
two thirds of the window, with the player's ticket cities lit on it.

**Improve H3 in place** (Oct 18). No frozen copy of the old one was kept. *Cost:* every
earlier rating is on an older scale.

**Keep experiments on the laptop** (Oct 17). Cloud runs were proven to work and to give
identical games (12,800 of them, for half a cent), then set aside. *Still open:* when a
bigger machine is worth paying for.

**Start learning against scripted bots, then self-play from there** (Oct 19). It was the
quickest route to a competent agent. *How it turned out:* quick, but every self-play and
league agent inherited the first one's rush. On December 30, one night of self-play from
scratch beat everything this route had produced.

**Put the style league (Phase 6.1) on hold** (Dec 29). *Proposed, not decided.* The argument
was that blind ticket choices explained the rush, so a league would be treating the wrong
problem. *How it turned out:* the next day's test removed that argument, and that night plain
self-play did what the league was for: an agent that plays tickets and is hard to exploit. See
[NEXT_STEPS.md](NEXT_STEPS.md).

**Test the explanation before building on it** (Dec 30). We trained one agent on a scratch
copy of the input fix instead of first putting the fix into the main code. *How it turned
out:* 28 minutes of training showed that the explanation was only part of the story, before any
plan rested on it.

**Self-play from random weights, with the variety bonus faded slowly** (Dec 30). The published
superhuman agents started from random play, and October's agents had kept whatever habits they
started with. *Cost:* the laptop for a night. We also changed the opponents, the starting point,
the bonus and the length all at once, so we can't say which of them mattered. *How it turned
out:* the strongest agent so far, and the first that plays its tickets.

**Short trials before the long run** (Dec 30). Thirteen minutes of them set the starting bonus:
20 times October's kept play too loose, so we used 10 times. *How it turned out:* right about the
settings, wrong about the outcome. All three trials were losing their tickets, and the night's
run kept them. Judged by its ten-minute version, the idea would have been dropped.

**Look-ahead before more training** (Dec 30). PLAN.md had search last. A trial that took an afternoon
beat the plain agent two games in three without any training, so it went first. *Cost:* up to a second
a move, and it has to imagine the other side's tickets at random, because nothing in it can guess
them. *How it turned out:* built properly, it repeats the trial (66% over 340 games) and still shows
no gain against H6. Against people we don't know yet.

**Look ahead only once someone is down to 30 trains** (Dec 30). We tried starting at 12, 20 and 30 trains. 30
did best, at 65.5% against 58%, and nothing earlier got a clean test. Edwin asked on December 31 why it doesn't
cover the whole game. *What it costs:* the first 38 of about 54 decisions a game are made without it. *Why it isn't as
arbitrary as it looks:* the guess reads track, and early on there is hardly any. It finds DeepTTR's real tickets
no better than chance until DeepTTR is down to about 35 trains, then 3 times better at 30, 7 times at 20 and 21
times at the end (40 games). An early look also takes 2.3 times as long. *What others do:* DeepTTR's network learned
from look-ahead first at every stage, then only below 25 trains, then from the first route on. That last step took 4.4
million games and left its rating where it was, though it beat its former self 55% of the time. Its lessons were also
noisier: three in ten were no better than the move they replaced, against one in ten before. Libratus, in poker,
searched from the third of four betting rounds. The Stratego program guesses and searches before every move. *How it
turned out:* looking from the first move on wins 59.8% against DeepTTR's network, and starting at 30 trains 59.2%, on
the same 250 deals: a difference of 0.6 ± 4.2 points. So we keep 30. A gain or loss of up to about 4 points could
still hide in there. *What we missed:* that test used our cautious rule for changing a move, which changes only 2% of
the first moves, so it couldn't have shown much. By the agent's own forecasts a bolder rule also gains between 42 and
31 trains, and hardly anything before (January 1). But that rule then failed its own match, so we left it there.

**Keep look-ahead out of training** (Dec 30). Training plays about 600 games and takes 16 gradient steps a second.
Looking ahead at every late move would take some 15 seconds of one core for each game, about a thousand times fewer
games. *Cost:* the network never learns what look-ahead finds, so it has to be found again in every game.

**Guess the tickets before anything else** (Dec 31). Look-ahead won 58% with random tickets and 85% with
the real ones, the widest gap we have measured. Stratego's authors saw the same: search added 123 Elo with
a learned guess and 53 with one that ignored how the opponent plays. *What we chose:* weigh every possible
hand, since two tickets make only about 400, and compare a rule, Bayes' rule and a small network. *Cost:* a
guess describes the player it was learned from, and people aren't our network. *How it turned out:* no single
guess was best. Bayes' rule with our own network reads our network well and nobody else. A tiny network that
only knows what track says of tickets reads strangers, people included. The agent uses both, and leans on
the first only while the opponent plays as our network would. It wins 71.5% against itself without the
guess, over 1,000 games. Against players it doesn't know that go for their tickets, it is worth about two thirds of
that on a rating scale (see "The rival that plays its tickets"). Against two that ignore tickets it adds nothing,
and costs nothing we could measure.

**Continue the night's agent instead of starting again** (Dec 31). A new run of the same length would
mostly buy back what we have. *Cost:* we still can't say how much of the first night was luck. *How it turned
out:* 63.7% against the first night's network over 20,000 games. It gained about 100 Elo against its own
kind, 70 against DeepTTR and 23 against H6, and was still improving when it stopped.

**Put both additions into one night** (Dec 31). The third night practises random hands of tickets and also learns to
guess the other side's. Edwin wanted both. *Cost:* whatever comes out, we can't say which of the two did it. Two runs to
compare would have taken two nights. Three trials of ten minutes came first. They could only catch damage, and found a
dip of two points. *How it turned out:* the network finishes more of its tickets and wins more, against DeepTTR too. But it
still opens with the same hands as before in 91% of deals. Plain practice might have brought some of this as well.

**Learn from each decision once, and judge a move by less of what follows** (Jan 1). Late in a night nearly everything
training learns is luck (see "Where the games go"). So three settings changed together. Each decision is learned from
once instead of twice, which leaves time for more games. What follows a move counts for less in judging it, 0.9 instead
of 0.95. And the bonus for varied play was scaled to weigh the same as before. *Why a trial first:* we had measured how
far training pushes, not what it wins. *How it turned out:* in the same 35 minutes the new settings got through 1.6
times as many decisions. Two runs of each met in four pairings, and the new ones won all four, by 50.5 to 49.5 on
average (± 0.4 for each pairing). On fresh deals it was 50.7. Against DeepTTR's large network they won 3.4 ± 2.5 more
in 100. In points that lead is only 0.9 ± 1.2 a game, and one of the old runs came out weak. Going further, to 0.8,
brought nothing more. *Cost:* we can't say which of the three helped, and 35 minutes don't show what a night brings.

**Play one step before training a new part** (Jan 1). Our network has weights of its own for each of the 100 routes. We
wanted to add a rule that judges them all alike, from facts such as how far a route makes the other side go round. Before
training it, we measured whether self-play knows which way to push it. It does, about five times as clearly as for the
network's own weights, and it pushes towards blocking. Then the network played with one step that way, without any
training, and won 50.6 ± 0.4 in 100 at best. The rule would also cost a fifth of a night's games, so we took it out
again. *What we learned:* the first measurement says how steep the hill is, the played step how high. The step takes two
minutes, so next time it comes first.

**Rate against our own networks, not the scripted bots** (Jan 1). All three nights win 94.5% against H3, yet the third
beats the first 68% of the time. So the old rating stood still while the agents got better. Edwin asked for a number that
visibly rises, and whether in-between opponents were missing. *What we found:* partly. The bigger trouble is that the
bots beat each other in circles. October's rusher beats H3 97% of the time. An early snapshot of the first night only
breaks even with H3, and beats the rusher 80% of the time. No single number fits that, and with the bots in the pool some
predictions were 30 points off. *What we chose:* six of our networks with fixed ratings, three of them snapshots from the
first night, fitted together with DeepTTR, whose large network is set to 2200. Predicted win rates then miss the real
ones by 1.6 points on average. The nights come out at 2036, 2112 and 2155. *Cost:* a new scale, not comparable with any
older number here. Bots can be placed on it (H6 1706, H3 1630), but that only says how they do against our networks: H6
beats H3 88% of the time, and the scale says 61%. The agents that look ahead don't fit one number either. The champion is
2317 by its games against DeepTTR and about 2490 by 432 games against our own networks, whose tickets it guesses best. We
quote the lower one.

**Play every game in both engines at once** (Dec 31). To play DeepTTR, both programs get the same deal, each
reads the game from its own engine, and every card, legal move and score is compared as they go. *Cost:* a
small patch to our copy of its engine. *How it turned out:* no unexplained difference in 4,900 games, and
through this connection DeepTTR repeats one of its own published results (396 of 400 against its card
hoarder, where it reports 397). So a wiring mistake isn't why we lost.

**Keep DeepTTR as a test, not a teacher** (Dec 31). *Proposed, not decided.* Its licence lets us train against
it or copy it, and that may be the fastest way past it. But it's the only outside yardstick we have, and
beating it would prove less once we had trained on it.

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
- **Self-play from scratch overtook October's route in ten minutes.** After 40M steps such an
  agent beat October's rusher, which had trained for 183M, 86% of the time.
- **Tickets survived a slow fade and not a fast one.** With the variety bonus faded over 40M
  steps, ticket play vanished. Faded over 1.9 billion, the agent began to rush, left the rush
  again while the bonus was still high, and then kept its tickets as its play sharpened: 0.06
  finished a game at 40M steps, 1.44 at the end. One run of each.
- **The good run looked like a failure for over an hour.** From 100M to 500M steps its rating sat
  near 1350, below H3, while it learned to finish tickets. Over the next billion it gained 700
  points.
- **The scripted bots can't rank learned agents.** Partway through the night the new agent rated
  1985, no higher than October's champions. It beat them 95% of the time.
- **It looked harder to exploit than it is.** October's rusher lost 81% of its games to a new agent
  trained for ten minutes to beat it. Four copies of the night's agent, each trained only to beat
  it, won 49% at best. Hours later the same network, looking ahead, beat it 66% of the time. Our
  guess: ten minutes of training doesn't find moves the original never tries.
- **Looking ahead helps without any training.** Late in the game, the agent plays each legal move
  out on many guesses at what it can't see. It changes about one move a game and wins two games
  in three against itself. Against H6, whose habits it guesses wrong, we saw no gain.
- **Look-ahead doesn't make up for what training adds.** We gave the agent that looks ahead the second night's network
  and then the third's. Against DeepTTR's large network it won 58.1% and 66.4% of the same 2,000 games, a gain of 8.3 ±
  2.7. Playing alone, the same two networks are 4.5 ± 3.9 apart. So we see none of the gain get lost, and training is
  still worth it. About three quarters of it comes from the agent's own moves, the rest from better imagined games.
- **Knowing the other side's tickets would be worth more still:** 85% instead of 58%, with the
  same look-ahead. In October, bots told the tickets gained about 10 Elo from blocking with them.
- **We misjudged the ticket guess twice in one morning.** First we led with what it gains against its own
  copy, 21 points in 100. Then we tried it on H6 and an early version of the first night's network, and called
  it worth 4. But both of those already lost nine games in ten, which left no room for more. Against
  DeepTTR, where games are close, it gains 16. A change should be tested where games are close, or measured in
  rating points.
- **A judge that sees every card can't replace playing on.** The second night trained a value network that sees
  both hands. We let it score each move in 100 imagined deals instead of playing them out. It took half the time and
  changed nearly twice as many moves, but each change lost about 13 points of win rate. The changes that come from playing
  on gain 14 (295 positions from 22 games, checked by playing on with the real tickets).
- **Its look-ahead is far too optimistic.** At 538 late positions, from games that split evenly, it
  gave the side to move 83%. Told the other side's real tickets, it said 54%. Tickets dealt at random
  seldom fit the track that side has built, so it looks worse off than it is. Comparing moves still
  works, but in nearly half of all looks the first choice already scores over 95%, which leaves no
  room for a better move to show. One case to tell it with: on turn 53 of Edwin's first game, both of
  Edwin's tickets were finished, worth 36 points. It would have pictured Edwin losing 9 on tickets and
  given itself 89%. It lost by 40.
- **It never learned to draw extra tickets, and that may not matter yet.** A late-draw rule bolted
  onto it broke even at best. Against itself it finishes in 64 turns, which leaves a late ticket
  little time to pay.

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
- **Measured against H6, Edwin and the night's agent look alike.** Edwin won 8 of 9, by 42 points
  on average; the agent wins 88%, by 34. They get there differently: Edwin finishes 2.8 tickets
  a game to its 1.2, and it scores more from routes and ends games sooner.
- **Edwin and the night's agent have won one game each** (Dec 30): 129 to 89, then 94 to 100. Edwin
  finished all five tickets, the agent two of four. The agent outscored Edwin on routes both times.
  The longest route went to the winner both times, once by a single train.
- **A friend of Edwin's lost two of three to it** the same evening: 92 to 97, 91 to 108, then 118 to
  67. The first was theirs to win. On their last turn they drew tickets, had to keep one they couldn't
  finish, and lost 10 points. Drawing cards instead wins it 102 to 97.
- **Over all five games the agent leads 3 to 2, yet people score more:** 105 points to 92 on average.
  People finished 14 of their 15 tickets, the agent 4 of 10. It outscored them on routes every time,
  by 92 to 69 on average. The longest route went to the winner in all five.
- **Edwin watched the race, not the map.** They took an opponent low on trains to be finished
  connecting and just laying track for points. That's right for H6: once down to 8 trains, it joins
  two pieces of its track 4% of the time. The night's agent does so 37% of the time. A habit learned
  from one bot can cost you against another.
- **Those two games were quick ones,** so they undersell Edwin. For the claim we want, people have
  to be playing carefully, on a board big enough to read.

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

**What we thought then.** At least two things keep an agent off tickets, and we had only ever
tackled one at a time. It couldn't see what it was choosing, and it stops trying tickets before
it is good enough to use them. Forcing ticket draws, in October, addressed the second while the
first was still there. This run fixed the first and left the second.

**What happened when we tackled both** (Dec 30, overnight). Self-play from scratch, with the offer
visible and a variety bonus that stayed above five times October's size for nearly two hours. The
agent finishes 1.2 tickets a game against H6, and its choice of opening tickets is worth 59 Elo
to it over a random one. That fits the two-causes story, but doesn't prove it: we also changed
the opponents, the starting point and the length. A night with the offer hidden would show
whether seeing it was needed at all.

## The gap nobody closed (found Dec 30)

*The clearest single example we have of something a strong agent doesn't know.*

**What happened.** In Edwin's second game against the night's agent, the agent's track was in two
halves from turn 52. By turn 60 one more claim, Helena to Salt Lake City, would join them, finish a
ticket and take the longest route. On turn 61 Edwin had the cards to take that route first. Edwin
drew a ticket instead, the agent joined its halves on the next turn, and it won by 6.

**How we found it.** We replayed the position hundreds of times with the hidden cards dealt again,
trying every legal move. Edwin's chances, over 600 replays of each:

| Move on turn 61 | With the tickets the agent really held | With its tickets dealt at random |
|---|---|---|
| Claim Helena to Salt Lake City | 89% | 96% |
| Claim Denver to Helena, the agent's own choice there | 16% | 75% |
| Draw a ticket, as Edwin did | 9% | 54% |

With the cards as they really lay, Edwin would have won 96 to 76.

**Why Edwin missed it.** Edwin wasn't looking there. They were playing quickly and watching how fast
the agent ran out of trains, and assumed its track was already connected. See "About people".

**Why it matters.** The agent doesn't know this move exists. Asked to play Edwin's seat, it gives
the block no real chance (about 10⁻²¹), and it left its own gap open for ten turns. In self-play
blocks are rare, about one every two games, so a gap seldom gets punished. That's our explanation,
not something we've tested.

**The tool misled us twice.** Keeping the opponent's real tickets judges a player on what they couldn't
know: that way, 35 of the last 80 decisions looked like clear mistakes. So we dealt the tickets at
random too, which left 19, and quoted the win rates in the last column as Edwin's chances for half a
day. Those were wrong in the other direction. What settled it was asking how games from such positions
really ended: 50% for the side to move, where replays with the real tickets said 54% and replays with
random ones 83%. Neither figure had looked wrong on its own. The claim that look-ahead helps never
rested on them: it comes from whole games with nothing revealed.

## The rival that plays its tickets (found Dec 31)

*Our first test against somebody else's work. Our networks lost. Our full agent won, and it probably still leads when
DeepTTR looks ahead too. It hasn't met DeepTTR at its best.*

**What happened.** DeepTTR appeared on GitHub in November. We played our networks against its large one, 1,000
games each, nobody looking ahead:

| Against DeepTTR | We win | Our points | From tickets | Its points | From tickets |
|---|---|---|---|---|---|
| The first night's network | 29.5% ± 2.7% | 104 | +10 | 117 | +33 |
| The second night's network | 38.5% ± 2.8% | 108 | +14 | 116 | +33 |
| The third night's network, a day later | 42.9% ± 2.9% | 111 | +16 | 114 | +32 |

Nothing of ours had warned us. The second night's network beats H6 88% of the time and every earlier agent
we have. Even DeepTTR's small network, a seventh the size of its large one, beats it 56% of the time.

**It plays tickets the way Edwin does.** It finishes 92% of its opening tickets to our 76%. In 54% of games it
draws more, around turn 51 with 18 trains left, and finishes 82% of what it keeps. Edwin finished 2.8 tickets a
game against H6 and drew only from turn 50 on. DeepTTR finishes 2.9.

**How we found what matters.** We swapped one kind of decision at a time, on the same 250 deals:

| Our second night's network against | We win | Change |
|---|---|---|
| DeepTTR as it is | 37.4% | |
| DeepTTR, never drawing tickets after the opening | 40.4% | +3.0 ± 3.8 |
| DeepTTR, with our network choosing its tickets | 47.3% | +9.9 ± 4.6 |
| DeepTTR, while it also chooses *our* tickets | 30.2% | −7.2 ± 3.9 |

Its choice of tickets is most of its edge, and mostly the opening choice. From the same offer the two
networks choose alike 55% of the time. When they differ, ours takes the cheaper hand in 89% of cases, by 7
points on average. But handing our network the better tickets makes it worse, because it can't finish them.

**Looking ahead turns the result round.** The full agent guesses tickets and looks ahead from 30 trains on. Against
the same DeepTTR network it wins 59.2% ± 4.2% of 500 games, where our plain network wins 37.4% on those deals: a
gain of 21.8 ± 4.4 points. Most of that is the guess. Looking ahead without it, the same agent wins 43.4%: looking
ahead adds 6.0 ± 3.1 points, and the guess another 15.8 ± 4.7. It gives DeepTTR's real tickets about 10 times the
chance that even odds would.

It does this without playing its own tickets better. It still never draws extra ones.
But its claims get in the way of an open DeepTTR ticket 0.8 times a game instead of 0.4, and DeepTTR misses 0.60
tickets a game instead of 0.35. Its tickets then bring it 24 points instead of 33. Without the guess the agent
leaves its network's move 0.7 times a game instead of 2.2, and blocks hardly more than the network alone (0.5).

*What the guess is worth, against each opponent that goes for its tickets:*

| Looking ahead, against | Without the guess | With it | In Elo | Games |
|---|---|---|---|---|
| Its own copy | 50% | 71.5% | +160 [138, 182] | 1,000 |
| DeepTTR's network | 43.4% | 59.2% | +111 [78, 145] | 500 |
| H6 | 88.5% | 93.8% | +116 [49, 193] | 400 |
| An early version of the first night's network | 90.2% | 93.5% | +78 [14, 151] | 500 |

*How much a better guess could add.* Told DeepTTR's real tickets, the same agent wins 65.6% of the same 500 games.
That is 6.4 ± 4.6 points more than with the guess, which already brings about 70% of what knowing them would.

**With both looking ahead, we probably lead its small network.** DeepTTR can look ahead too, and in the matches
above it didn't. A look takes its large network about 10 seconds on this laptop, or 14 hours for 100 games, so we began
with the small one:

| 100 games against DeepTTR's small network, the same 50 deals | We win |
|---|---|
| Nobody looks ahead | 49% ± 10% |
| Only ours looks ahead | 75% ± 9% |
| Both look ahead | 59% ± 10% |

Its look-ahead takes 16.0 ± 9.5 points back from us. It changes only 1.5 moves a game, and most of what it brings is
DeepTTR's own: 3 more points from tickets, and the longest-path bonus in 40% of games instead of 25%. It deals our
tickets at random. It isn't short of time either, with 28 times as long per move as ours.

*What to expect from its large network.* That one is stronger by 44 to 91 Elo, going by its own ratings and by how our
network and our full agent do against each. That would put our agent at 46% to 53% against DeepTTR at its best: about
even. It's an estimate, not a match. With the third night's network the same sum gives 53% to 59%, if what it gained
against DeepTTR's large network carries over.

**What we think it means.** Our network has only ever met itself, and both sides nearly always held two cheap
tickets. It never practised bigger hands, and without practice the cheap ones really are its best choice.

**What practice with other hands brought** (Jan 1). On the third night a quarter of all opening hands were picked at
random, and about one seat in eight was made to draw more tickets later.

| The network against DeepTTR's, on the same deals | After the second night | After the third | Change |
|---|---|---|---|
| Wins, choosing its own tickets (1,000 games) | 38.5% | 42.9% | +4.5 ± 3.9 |
| The same on new deals (2,000 games) | 36.9% | 44.0% | +7.2 ± 2.7 |
| Wins, with DeepTTR choosing its tickets (500 games) | 30.2% | 38.4% | +8.2 ± 5.0 |
| Wins of the full agent, looking ahead and guessing tickets (500 games) | 59.2% | 65.6% | +6.4 ± 5.2 |
| Share it finishes of its own tickets | 76% | 81% | |
| Share it finishes of the ones DeepTTR picks | 66% | 75% | |
| Points from its own tickets | 13.9 | 16.2 | +2.3 ± 0.9 |
| Points from routes | 88.7 | 88.4 | −0.3 ± 0.4 |

So the points it gained come from finishing tickets and not from routes, which fits the explanation. It doesn't prove
it: the network also had another night of practice and a second new task. Look-ahead keeps the whole gain: with it, our
side scores 3.4 ± 1.5 points more than before, and DeepTTR as many as before. Dearer tickets no longer clearly cost it
games: handing it DeepTTR's choices takes 2.8 ± 4.1 wins in 100 from it, where it took 7.2 ± 3.9 before. But its taste
hasn't changed. It still keeps three tickets in under 2% of games.

*Does each night add less?* Against the network before it, yes: the second night's won 63.7%, the third's 57.2% (4,000
games). Against DeepTTR we can't tell. The second night added 8.9 ± 3.6 wins in 100, the third 6.2 ± 2.2 over all 3,000
games. We first wrote that it added only 4.5, from 1,000 of them.

*It doesn't choose the bigger hands it practised.* While the variety bonus was high it kept all three tickets in 8% of
its openings, and at the end in under 2% again. That is no longer for want of trying. Made to keep three, it wins 32.8%
against itself. So for this network, against its own kind, the cheap hand really is better.

*Guessing the tickets as an extra task brought no better guess.* Once a side is down to 30 trains, the network finds
DeepTTR's real tickets 3.6 times as often as even odds would, and the small guesser we already had 10.4 times.

**What we got wrong on the way.** The first look split the games by how many tickets DeepTTR ended up with. It
won 58% when it stopped at two, not far below its 62% overall, so for ten minutes we said tickets weren't
the point. But the games where it stops at two aren't like the others. Swapping one decision and keeping
the deal said the opposite. And a day earlier we had proposed dropping "draws extra tickets" from the
finish line, as a sign the agent no longer needed.

## Where the games go (found Jan 1)

*While the third night trained, we took our lost games against DeepTTR apart. The new part isn't where we lose, but why
training alone doesn't mend it.*

| Games lost in 100, against DeepTTR's large network | Our network alone | The full agent |
|---|---|---|
| Which route to claim, once a side is down to 30 trains | 22 ± 4 | 6 ± 5, by not knowing the tickets |
| Dearer tickets, which DeepTTR picks and finishes | 10 ± 5 | not measured |
| Moves before 30 trains, as far as our look-ahead can tell | 3 ± 2 | 1 ± 4 |
| Our own last turn | 2 ± 1 | 0 |

The rows overlap, so they don't add up. They come from swapping one thing at a time on the same deals.

**Practice doesn't find the late routes.** In 500 games look-ahead replaced 1,085 of the network's moves. Six in ten of
its choices had less than 1 chance in 100,000 of ever being tried in training. After 1.9 billion more decisions, the
third night's network gives them no more. A move that is never tried is never learned, however long it trains. Drawing
tickets in mid-game has the same problem, at less than 1 in a billion.

**We thought our look-ahead was too cautious.** A move had to look about 12 wins in 100 better before it replaced the
network's own. We set that on December 30, when it still imagined random tickets and its forecasts were far too rosy,
and didn't set it again once it could guess. A bolder rule spends the same number of trial games on telling the best few
moves apart, and then plays the best. It changes 62% of late moves instead of 18%. By the agent's own forecasts it would
win about 10 more games in 100.

*How it turned out:* it won 1.3 ± 2.4 more. Both rules played the same 2,000 games against DeepTTR's large network with
the third night's network, and we had asked for at least 2.5 more, clear of the margin. It gets in DeepTTR's way more,
which costs DeepTTR 3.5 points a game. But it gives up almost 2 of its own for that, and takes 1.7 times as long. So
the cautious rule stays. The agent's forecasts have now been far too rosy twice. They can say what is worth a match, but
not what a change will bring.

**Its guess took DeepTTR for one of us.** Half of the guess asks what our own network would have done. DeepTTR plays
enough like it to be half believed, and that made the guess worse: the hand it really held got 1 chance in 174, where
without that half it gets 1 in 118. The bolder rule trusts that half less.

**The network can be taught the late routes, but not yet to our profit.** In 56,000 positions from its own games we
played 13 moves each on to the end, and a small extra network, the same one for every route, learned from the results.

| Our network alone, on the same deals | With the lessons | Without |
|---|---|---|
| Against itself without them, 4,000 games | 57.6% ± 1.2% | |
| Against DeepTTR's small network, 500 games | 57.8% ± 4.1% | 44.2% ± 4.2% |
| Against DeepTTR's large network, 300 games | 41.7% ± 5.1% | 40.7% ± 5.2% |

So it beat the smaller rival and hardly helped against the larger one. Look-ahead also finds most of these routes by
itself, so the full agent may gain nothing. Teaching the whole network instead of a small extra one taught it nothing,
or wrecked it.

**Late in a night, training learns almost only from luck.** We let the third night's network play itself for 11.7
million decisions without learning, and looked at what its training batches agree on. A third of the way into the
night, 2.7 ± 0.9% of what a batch tells the network is signal. At the end it is 0.9 ± 0.4%. The rest is the luck of the
cards. One reason is a setting nobody had ever tested: how much of what follows a move counts in judging it. We count
too much of it. Most of what comes later is cards the move had nothing to do with. Counting less, an update gets 1.3 to
1.4 times as far for the same luck. That measures how far training pushes, not games won, so a trial came first. It is
under "Decisions": the new settings passed, by a little.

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
- **Wrong sums on the graphics chip.** PyTorch 2.13 gets some sums over more than 32,768 rows wrong on this laptop's
  kind of chip, and says nothing. The same size comes out right or wrong every time. We found a report of it, tried our
  own sizes, and those are right, so nothing we trained is affected. It was luck, not care.
- **Constants that didn't travel.** Bots tuned for two players got worse with four, and some
  never drew a ticket on the small map.

## Tradeoffs that keep coming back

- **Engineered input or learned input.** Engineering made learning fast on a laptop. It also
  put a ceiling on what the agent could know, and we couldn't see that ceiling.
- **A cheap yardstick or an honest one.** Rating against scripted bots takes seconds. It
  can't tell strength from exploiting those bots. Its own copy is the easiest opponent to arrange and the
  most flattering. Challengers trained to beat the agent are
  more honest and take ten minutes each. A rival's program told us more in two minutes than either.
  People are the real test, and the scarcest.
- **A quick start or a clean start.** Scripted opponents gave a strong agent in minutes, and
  its habits stayed in everything trained from it. A clean start turned out to be as quick:
  ten minutes of self-play from scratch beat it 86% of the time.
- **A short test or a fair one.** Ten-minute trials are cheap. They also said no to a question
  whose answer, after a night, was yes.
- **Training or thinking.** A night of training made the agent. A fraction of a second of thought per
  move made it better the same day. Thinking also shows what training missed.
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
| What look-ahead is worth, by when it starts and whether tickets are known | WORKLOG, 2026-12-30 |
| How rosy the look-ahead's win rates are, by trains left | WORKLOG, 2026-12-30, and `2026-12-30-look-ahead`, below |
| The board at turn 61 of Edwin's second game, with the gap marked | `play-copy.db` in `2026-12-30-first-games`, below |
| Points from routes and tickets against DeepTTR, and what each swap is worth | `2026-12-31-deepttr`, below |
| How much likelier each guess finds the real tickets, by opponent | WORKLOG, 2026-12-31 |
| The game's page before and after December 30, at the same moments of Edwin's two games | `2026-12-31-before-and-after`, below |
| Strength and tickets finished through the night, as the variety bonus fades | [data/2026-12-30-self-play-night.csv](data/2026-12-30-self-play-night.csv) |
| The same for the trials that lost their tickets | [data/2026-12-30-self-play-trials.csv](data/2026-12-30-self-play-trials.csv) |

October's curve: 356 at the start, 1518 at 10M decisions, 1654 at 20M, 1739 at 30M, 1867 at
40M, 1912 at 50M, 1979 at 101M, 2019 at 121M, 2040 at 183M. One run, 40 minutes.

**These files are not in git.** October's runs are in
`.claude/worktrees/game-ui-heuristic-testing-faef81/runs` and Edwin's games against H6 in
`.claude/worktrees/rtk-removal-f18a26/runs/play.db`. There is one copy of both, in
`.claude/worktrees/eager-driscoll-1a583f/runs/backup-october`. Everything from December 29 and 30 is
in that same `runs` folder and nowhere else: `2026-12-29-fresh-look`, `2026-12-30-first-games`,
`2026-12-30-look-ahead`, `2026-12-31-before-and-after`, `2026-12-31-ticket-guessing`, `2026-12-31-deepttr`,
`20261230-001513-offer-visible-nogit` and
`20261230-013142-selfplay-night-nogit`, whose `checks/` holds the night's final agent (also at
`champions/self-play-night.pt`, the name it has in the game). Games people play against it go in
`play.db` there. Cleaning up that worktree would delete them all. The 123–4 win over the old H3
isn't in any of these databases, only in the worklog. The second night's training run and the tests of the
ticket guess are in `.claude/worktrees/guess-tickets-f1ac33/runs`. Its network is also in `champions` in the
first folder. The third night is in `.claude/worktrees/bigger-hands-d21fb5/runs`, and the search for what holds the
agent back, with the taught network, in `.claude/worktrees/strongest-bot-13a6ed/runs/2027-01-01-what-next`.

## Related work

| Work | Why it matters to us | Checked? |
|---|---|---|
| [Superhuman Stratego](https://arxiv.org/abs/2511.07312) (2025) | Self-play from scratch, then a learned guess at the hidden pieces, then search with it. 15 wins, 4 draws and 1 loss against the most decorated player. 16 H100 GPUs for a week. | Main text |
| [DeepTTR](https://github.com/ivan-gorbadei/DeepTTR) (November 2026) | The closest rival: the full US map for 2 to 5 players, with open code and weights. Its network learns to guess tickets, but its look-ahead still deals them at random. Its rating rose from 990 to 1226 while it also learned from look-ahead, among other changes. It learned tickets first, with routes worth nothing, and later played against a mix of opponents. It beats our network when neither looks ahead. | Its documents, the code we run, and several thousand games |
| [Guessing cards in Skat](https://arxiv.org/abs/1905.10911) (2019) | The cleanest comparison of guesses inside one search. Points a game over no guess, in suit games: simple tables 4.7, a network 8.0, Bayes' rule 10.4. In the other two game types the last two tie. | Main text |
| [PerfectDou](https://arxiv.org/abs/2203.16406) (2022) | Letting only the value network see everyone's cards in training took plain PPO from 34.6% to 54.0% against a strong DouDizhu bot. | Tables |
| [SPARTA](https://arxiv.org/abs/1912.02318) (2019) | Look-ahead over a fixed policy, in Hanabi. When both players searched and the guess allowed for no surprises, the score fell from 23 to 14. | Parts |
| [Huchler's thesis](https://project.dke.maastrichtuniversity.nl/games/files/msc/Huchler_thesis.pdf) (2015) | Tree search for Ticket to Ride. Its one attempt at guessing tickets filled the unknown ones with the cheapest, and didn't help. | Tables |
| [Superhuman Generals.io](https://arxiv.org/abs/2606.23348) (2026) | Self-play from scratch, no search, no league. Beat the two strongest humans 189–67 and 32–18. | Main text |
| [Policy gradients in hidden-information games](https://arxiv.org/abs/2502.08938) (ICLR 2026) | Plain methods like PPO match or beat specialised ones, on five small games. | Main text |
| [AIVAT](https://arxiv.org/abs/1612.06915) (2016) | A way to need far fewer games when testing against people. | Search summary only |
| [Yang et al.](https://doaj.org/article/1e3bf9b267ca45548ba722a2f549166c) (2023) | PPO on a reduced Ticket to Ride. Judged weak evidence in July. | In July; not reread |

DeepTTR calls itself superhuman. Its evidence is that its author loses to it almost every time. We found no
recorded games against rated people, for it or for any other Ticket to Ride program. The December 31 rows
come from the sources themselves, and most were read there twice. PerfectDou's and SPARTA's numbers were
read once. The details are in the folder `2026-12-31-ticket-guessing`.

## Open questions

- What brought the tickets: the slow fade, the longer run, the visible offer, or luck?
- How much do two nights differ by luck alone? Two runs of 35 minutes with the same settings came within 0.3 in 100 of
  each other. Against DeepTTR they were 1 and 3 in 100 apart, which the error of those matches covers. No night has been
  repeated.
- How good is the night's agent against a strong person who is taking their time? Two quick games
  with Edwin can't say.
- Practice with random hands closed about a sixth of the gap to DeepTTR's network in tickets. What closes the rest?
  Playing itself, it learns that cheap hands are best.
- Would the network play better if it also had to guess the other side's tickets at every position? As a guess for
  look-ahead it is no help: our small one finds DeepTTR's real tickets three times as well.
- How do we teach a move that the network never tries, such as drawing tickets in mid-game?
- Which of the three new training settings helps: learning once from each decision, counting less of what follows, or the
  bonus? They were only tried together. And does their small lead grow over a whole night?
- Does the full agent gain anything from a network that was taught the late routes?
- Does ours beat DeepTTR's large network when both look ahead? We expect about even. Showing that a 55% win rate is
  better than even takes about 600 games.
- How strong is DeepTTR against people? Nobody has published games that say.
- What limits it now: the training time, the schedule, the size of the network?
- How strong are the best two-player US-map players, and how would we get games with them?
