//! The other side's possible hands of tickets, and what its play says about each.

use rayon::prelude::*;

use crate::actions::BLIND_SLOT;
use crate::board::{Board, MAX_CARD_TYPES};
use crate::config::FREE;
use crate::graph::{all_pairs, steiner_cost_with};
use crate::obs;
use crate::record::Record;
use crate::rng::Pcg32;
use crate::state::State;

/// Most tickets a hand may have for [`score`] to list every hand there is: 296,010 of six among
/// 27. More would take seconds.
pub const LISTED: u32 = 6;

/// What going round a route that is taken costs in [`pair_waste`], on top of its length. Any
/// number of this size does: few hands anyone really holds have such a route on their way.
const DETOUR: u16 = 8;

/// How many trains the other side has wasted if it holds a pair of tickets, for every pair:
/// `[i * n_tickets + j]`, a ticket with itself being that ticket alone.
///
/// The fewest trains that would still connect both on its track, minus the fewest from an empty
/// board; each ticket by itself or both in one network, whichever is less. The trains it has
/// placed belong in the sum too, but they are the same for every hand.
pub fn pair_waste(record: &Record) -> Vec<i16> {
    let (state, other) = (&record.now, 1 - record.seat);
    let board = state.board;
    let length = |segment: usize| u16::from(board.seg_len[segment]);
    let empty: Vec<u16> = (0..board.n_segments).map(length).collect();
    let mut now = empty.clone();
    for (cost, &owner) in now.iter_mut().zip(&state.seg_owner) {
        *cost = match owner {
            FREE => *cost,
            _ if usize::from(owner) == other => 0,
            _ => *cost + DETOUR,
        };
    }
    let (now, empty) = (pair_costs(board, &now), pair_costs(board, &empty));
    now.iter()
        .zip(&empty)
        .map(|(now, empty)| now - empty)
        .collect()
}

/// The fewest trains that connect each pair of tickets, by what each segment costs.
fn pair_costs(board: &Board, cost: &[u16]) -> Vec<i16> {
    let dist = all_pairs(board, cost);
    let n = board.n_tickets;
    let ends = |t: usize| (board.ticket_a[t], board.ticket_b[t]);
    let alone = |t: usize| {
        let (a, b) = ends(t);
        u32::from(dist[usize::from(a)][usize::from(b)])
    };
    let mut costs = vec![0; n * n];
    for i in 0..n {
        costs[i * n + i] = alone(i) as i16;
        for j in i + 1..n {
            let ((a, b), (c, d)) = (ends(i), ends(j));
            let (together, _) = steiner_cost_with(board, &dist, &[a, b, c, d]);
            let fewest = together.min(alone(i) + alone(j)) as i16;
            costs[i * n + j] = fewest;
            costs[j * n + i] = fewest;
        }
    }
    costs
}

/// Every hand of `k` of the `possible` tickets, in ascending order of its mask, and its score:
/// `single[i]` for each ticket in it and `pair[i * n + j]` for each two, `i < j`.
///
/// # Panics
/// For more tickets than [`LISTED`].
pub fn score(possible: u32, k: u32, single: &[f64], pair: &[f64]) -> (Vec<u32>, Vec<f64>) {
    assert!(k <= LISTED, "too many hands of {k} tickets to list");
    let tickets: Vec<usize> = (0..single.len())
        .filter(|t| possible >> t & 1 == 1)
        .collect();
    let mut list = List {
        single,
        pair,
        chosen: Vec::new(),
        hands: Vec::new(),
        scores: Vec::new(),
    };
    list.extend(&tickets, k, 0.0);
    (list.hands, list.scores)
}

/// Hands being listed, the highest ticket of each chosen first: that way round they come out in
/// ascending order.
struct List<'a> {
    single: &'a [f64],
    pair: &'a [f64],
    chosen: Vec<usize>,
    hands: Vec<u32>,
    scores: Vec<f64>,
}

impl List<'_> {
    /// Add every hand of the chosen tickets and `k` more of `below`.
    fn extend(&mut self, below: &[usize], k: u32, score: f64) {
        if k == 0 {
            self.hands
                .push(self.chosen.iter().fold(0, |m, t| m | 1 << t));
            self.scores.push(score);
            return;
        }
        for (i, &ticket) in below.iter().enumerate() {
            let row = &self.pair[ticket * self.single.len()..];
            let pairs: f64 = self.chosen.iter().map(|&c| row[c]).sum();
            self.chosen.push(ticket);
            self.extend(&below[..i], k - 1, score + self.single[ticket] + pairs);
            self.chosen.pop();
        }
    }
}

/// A card the other side drew without showing it.
#[derive(Clone, Copy)]
struct Blind {
    /// The first moment it held it.
    from: usize,
    /// The last one, before it paid with it.
    until: usize,
    /// What it was, once dealt.
    card: usize,
    /// Card types it cannot have been, one bit each.
    never: u16,
}

/// `m` ways the other side's cards may have come to it, given everything it was seen to take
/// and pay: `[history][moment][card type]` flattened, moment 0 being its opening choice and
/// moment `1 + i` its decision `record.past[i]`.
///
/// What it holds at a moment is what it is known to hold and the cards it drew blind. A claim
/// shows some of those: they are given to blind draws before it, evenly. A claim paid with a
/// colour and locomotives shows too that it had no more of that colour. The rest are dealt from
/// the cards nobody has seen.
///
/// **Evenly is not quite right.** The more of a card it held beyond what it paid, the less likely
/// the history, by the number of ways to choose which it paid with. Left out, so a history has
/// about half a card too many of what is paid next (self-play, 2026-12-31). Counting it in did
/// not help Bayes' rule.
pub fn card_histories(record: &Record, m: usize, rng: &mut Pcg32) -> Vec<u8> {
    const UNKNOWN: usize = usize::MAX;
    let (now, other) = (&record.now, 1 - record.seat);
    let k = now.board.n_card_types;
    let theirs = other * k..(other + 1) * k;
    let locomotive = usize::from(now.board.locomotive);
    let blind = Blind {
        from: 0,
        until: usize::MAX,
        card: UNKNOWN,
        never: 0,
    };
    let unseen: Vec<u32> = now
        .unseen_counts(record.seat)
        .iter()
        .map(|&c| c as u32)
        .collect();

    let mut histories = Vec::with_capacity(m * (1 + record.past.len()) * k);
    for _ in 0..m {
        let mut drawn = vec![blind; usize::from(record.opening.unknown[other])];
        for (moment, decision) in (1..).zip(&record.past) {
            if decision.action == Some(now.space.draw(BLIND_SLOT)) {
                drawn.push(Blind {
                    from: moment + 1,
                    ..blind
                });
            }
            let Some((pay, coloured, locomotives)) = decision.paid else {
                continue;
            };
            let pay = usize::from(pay);
            let known = &decision.before.certain[theirs.clone()];
            for (card, count) in [(pay, coloured), (locomotive, locomotives)] {
                for _ in known[card]..count {
                    let held = |b: &Blind| b.card == UNKNOWN && b.from <= moment;
                    let could = |b: &Blind| held(b) && b.never >> card & 1 == 0;
                    let shown = pick(&drawn, could, rng).or_else(|| pick(&drawn, held, rng));
                    let shown = &mut drawn[shown.expect("it paid with cards it had")];
                    (shown.card, shown.until) = (card, moment);
                }
            }
            if coloured > 0 && locomotives > 0 {
                for b in drawn.iter_mut().filter(|b| b.from <= moment) {
                    b.never |= 1 << pay;
                }
            }
        }

        let mut pool = unseen.clone();
        let mut rest: Vec<usize> = (0..drawn.len())
            .filter(|&i| drawn[i].card == UNKNOWN)
            .collect();
        rng.shuffle(&mut rest);
        for i in rest {
            let mut could = pool.clone();
            for (card, count) in could.iter_mut().enumerate() {
                *count *= u32::from(drawn[i].never >> card & 1 == 0);
            }
            if could.iter().sum::<u32>() == 0 {
                could.clone_from(&pool);
            }
            let mut pick = rng.below(could.iter().sum());
            let card = could.iter().position(|&count| {
                let here = pick < count;
                pick = pick.wrapping_sub(count);
                here
            });
            drawn[i].card = card.expect("a pick below the total");
            pool[drawn[i].card] -= 1;
        }

        let befores = record.past.iter().map(|decision| &decision.before);
        for (moment, before) in std::iter::once(&record.opening).chain(befores).enumerate() {
            let mut hand = [0; MAX_CARD_TYPES];
            hand[..k].copy_from_slice(&before.certain[theirs.clone()]);
            for b in &drawn {
                hand[b.card] += u8::from((b.from..=b.until).contains(&moment));
            }
            histories.extend_from_slice(&hand[..k]);
        }
    }
    histories
}

/// The place of one of `drawn` for which `fits` holds, each as likely.
fn pick(drawn: &[Blind], fits: impl Fn(&Blind) -> bool, rng: &mut Pcg32) -> Option<usize> {
    let places: Vec<usize> = (0..drawn.len()).filter(|&i| fits(&drawn[i])).collect();
    (!places.is_empty()).then(|| places[rng.below(places.len() as u32) as usize])
}

/// What the other side saw at its decision `record.past[i]`, as a network reads it, had it held
/// other tickets and cards: a row of `obs` for each of `hands` with the first of `cards`, then a
/// row for each of `cards` with the first of `hands`; and a row of `mask`, its legal moves, for
/// each of `cards`.
///
/// Enough for every pair of the two. In a turn's two phases no feature reads tickets and cards
/// together, so `row(hand, cards) = row(hand, cards 0) + row(hand 0, cards) - row(hand 0, cards
/// 0)`.
///
/// # Panics
/// For a choice of tickets: it saw its offer, and a record has none. And if a buffer has the
/// wrong size: the rows of `obs` may leave out the `claims` ([`obs::width`]).
pub fn encode_decision(
    record: &Record,
    i: usize,
    hands: &[u32],
    cards: &[u8],
    obs: &mut [f32],
    mask: &mut [u8],
) {
    let (other, before) = (1 - record.seat, &record.past[i].before);
    assert_eq!(before.offer_len, 0, "what it chose from is hidden");
    let k = before.board.n_card_types;
    let card_rows = cards.len() / k;
    let rows = hands.len() + card_rows;
    let hold = |state: &mut State, tickets: u32, cards: &[u8]| {
        state.tickets[other] = tickets;
        state.hand[other * k..(other + 1) * k].copy_from_slice(cards);
    };
    encode_rows(before, other, obs, rows, |state, row| {
        let (h, c) = if row < hands.len() {
            (row, 0)
        } else {
            (0, row - hands.len())
        };
        hold(state, hands[h], &cards[c * k..(c + 1) * k]);
    });
    let n_actions = before.space.n as usize;
    assert_eq!(mask.len(), card_rows * n_actions);
    let mut state = before.clone();
    for (cards, out) in cards.chunks_exact(k).zip(mask.chunks_exact_mut(n_actions)) {
        hold(&mut state, hands[0], cards);
        state.legal_action_mask(out);
    }
}

/// What the other side saw at its opening choice, had it been offered each of `offers`, three
/// tickets each; offer `j` with the `j`-th of `cards`, round and round. `mask` gets its legal
/// moves, which are the same for every offer.
///
/// # Panics
/// If a buffer has the wrong size.
pub fn encode_opening(
    record: &Record,
    offers: &[u8],
    cards: &[u8],
    obs: &mut [f32],
    mask: &mut [u8],
) {
    let other = 1 - record.seat;
    let k = record.opening.board.n_card_types;
    let offers: Vec<&[u8]> = offers.chunks_exact(3).collect();
    let cards: Vec<&[u8]> = cards.chunks_exact(k).collect();
    encode_rows(&record.opening, other, obs, offers.len(), |state, row| {
        state.offer.copy_from_slice(offers[row]);
        state.hand[other * k..(other + 1) * k].copy_from_slice(cards[row % cards.len()]);
    });
    record.opening.legal_action_mask(mask);
}

/// Fill `rows` rows of `out` with `seat`'s view of `base`, each after `change`.
fn encode_rows(
    base: &State,
    seat: usize,
    out: &mut [f32],
    rows: usize,
    change: impl Fn(&mut State, usize) + Sync,
) {
    let size = obs::width(base.board.name, rows, out.len()).expect("a buffer that fits");
    out.par_chunks_mut(size).enumerate().for_each_init(
        || (base.clone(), obs::EncoderCache::new()),
        |(state, cache), (row, slot)| {
            change(state, row);
            obs::encode_cached(state, seat, slot, cache);
        },
    );
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use rayon::prelude::*;

    use super::*;
    use crate::actions::Decoded;
    use crate::config::{PHASE_NAMES, RuleConfig};
    use crate::obs::{encode, observation_size};
    use crate::record::Decision;
    use crate::record::tests::{games, play};
    use crate::rng::{Part, stream};
    use crate::state::Game;

    /// A game so far, and what one seat has seen of it.
    struct Look {
        game: Game,
        positions: Vec<State>,
        record: Record,
        rng: Pcg32,
    }

    /// Four looks at each of [`games`], the last one at its end, the seats in turn.
    fn looks(each: u64) -> impl ParallelIterator<Item = Look> {
        let games = games(each).into_par_iter();
        games.flat_map_iter(|(game, tiers, seed)| {
            let positions = play(&game, tiers, seed);
            (1..=4).map(move |quarter| {
                let last = quarter * (positions.len() - 1) / 4;
                Look {
                    game: game.clone(),
                    positions: positions[..=last].to_vec(),
                    record: Record::new(&game, &positions[last], quarter % 2).unwrap(),
                    rng: stream(seed, &[Part::Str("looks"), Part::Int(quarter as u64)]),
                }
            })
        })
    }

    impl std::fmt::Display for Look {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            let (seed, seat) = (self.positions[0].seed, self.record.seat);
            let move_ = self.positions.len() - 1;
            write!(
                f,
                "{} seed {seed} move {move_} seat {seat}",
                self.game.board.name
            )
        }
    }

    /// The least that joins each set of cities, one bit a city. The cities of the best network
    /// are some set, and the least that joins a set by its own routes is its minimum spanning
    /// tree: so try every set, then let each have the best of those it is part of.
    fn cheapest_networks(board: &Board, cost: &[u16]) -> Vec<u32> {
        const NONE: u32 = 1 << 20;
        let n = board.n_cities;
        let mut route = vec![vec![NONE; n]; n];
        for (segment, &cost) in cost.iter().enumerate() {
            let ends = [board.seg_a[segment], board.seg_b[segment]].map(usize::from);
            for (a, b) in [(ends[0], ends[1]), (ends[1], ends[0])] {
                route[a][b] = route[a][b].min(cost.into());
            }
        }
        let tree = |cities: usize| {
            let mut left: Vec<(u32, usize)> = (0..n)
                .filter(|city| cities >> city & 1 == 1)
                .map(|city| (NONE, city))
                .collect();
            let mut total = 0;
            let mut joined = left.pop();
            while let Some((_, last)) = joined {
                for (cost, city) in &mut left {
                    *cost = route[last][*city].min(*cost);
                }
                let nearest = (0..left.len()).min_by_key(|&i| left[i].0);
                joined = nearest.map(|i| left.swap_remove(i));
                total += joined.map_or(0, |(cost, _)| cost);
            }
            total
        };
        let mut least: Vec<u32> = (0..1 << n).map(tree).collect();
        for city in 0..n {
            for cities in (0..1usize << n).filter(|cities| cities >> city & 1 == 0) {
                least[cities] = least[cities].min(least[cities | 1 << city]);
            }
        }
        least
    }

    #[test]
    fn pair_waste_is_what_trying_every_network_gives() {
        let taken: usize = looks(4)
            .filter(|look| look.game.board.name == "mini")
            .map(|look| {
                let (board, other) = (look.game.board, 1 - look.record.seat as u8);
                let owner = |segment: usize| look.record.now.seg_owner[segment];
                let empty: Vec<u16> = board.seg_len.iter().map(|&length| length.into()).collect();
                let now: Vec<u16> = (0..board.n_segments)
                    .map(|segment| match owner(segment) {
                        FREE => empty[segment],
                        seat if seat == other => 0,
                        _ => empty[segment] + 8,
                    })
                    .collect();
                let (now, empty) = (
                    cheapest_networks(board, &now),
                    cheapest_networks(board, &empty),
                );
                let ends = |t: usize| 1usize << board.ticket_a[t] | 1 << board.ticket_b[t];
                let n = board.n_tickets;
                let waste = pair_waste(&look.record);
                for (a, b) in (0..n).flat_map(|a| (0..n).map(move |b| (a, b))) {
                    let fewest = |least: &[u32]| {
                        let apart = if a == b { 0 } else { least[ends(b)] };
                        least[ends(a) | ends(b)].min(least[ends(a)] + apart) as i16
                    };
                    assert_eq!(
                        waste[a * n + b],
                        fewest(&now) - fewest(&empty),
                        "{look}: {} and {}",
                        board.ticket_name(a),
                        board.ticket_name(b)
                    );
                }
                let theirs = |&segment: &usize| ![FREE, other].contains(&owner(segment));
                (0..board.n_segments).filter(theirs).count()
            })
            .sum();
        assert!(taken > 100, "only {taken} routes were in the way");
    }

    #[test]
    fn an_empty_board_wastes_nothing_and_finished_tickets_only_what_they_did_not_need() {
        let game = Game::new(RuleConfig::new("usa", 2).unwrap()).unwrap();
        let (board, n) = (game.board, game.board.n_tickets);
        let mut record = Record::new(&game, &game.new_initial_state(1), 0).unwrap();
        assert!(pair_waste(&record).iter().all(|&waste| waste == 0));

        // Seat 1 lays a cheapest way between the cities of these tickets.
        let mut finish = |tickets: &[usize]| {
            record.now.seg_owner.fill(FREE);
            for &ticket in tickets {
                let to = usize::from(board.ticket_b[ticket]);
                let mut here = usize::from(board.ticket_a[ticket]);
                while here != to {
                    let on_the_way = board.adjacency[here].iter().find(|(city, segment)| {
                        let length = u16::from(board.seg_len[usize::from(*segment)]);
                        board.dist[here][to] == length + board.dist[usize::from(*city)][to]
                    });
                    let (city, segment) = on_the_way.unwrap();
                    record.now.seg_owner[usize::from(*segment)] = 1;
                    here = usize::from(*city);
                }
            }
            let laid = (0..board.n_segments).filter(|&s| record.now.seg_owner[s] == 1);
            let trains: i16 = laid.map(|s| i16::from(board.seg_len[s])).sum();
            (pair_waste(&record), trains)
        };
        // The trains on the board are left out of the sum, so no waste is minus their number.
        for ticket in 0..n {
            let (waste, trains) = finish(&[ticket]);
            assert_eq!(waste[ticket * n + ticket], -trains);
            assert!(
                waste.iter().all(|&waste| waste >= -trains),
                "fewer than none"
            );
        }
        // Atlanta to New York and Denver to El Paso have no route to share.
        let (waste, trains) = finish(&[1, 10]);
        assert_eq!((waste[n + 10], waste[10 * n + 1], trains), (-10, -10, 10));
    }

    #[test]
    fn score_lists_every_hand_once_in_order() {
        const N: usize = 12;
        let single: Vec<f64> = (0..N).map(|i| (i * i) as f64 + 0.5).collect();
        let pair: Vec<f64> = (0..N * N).map(|i| (i * 7 % 31) as f64 - 12.25).collect();
        for possible in [0b1111_1111_1111, 0b1011_0110_1101, 0b10_0001, 0] {
            for k in 0..=LISTED {
                let hands: Vec<u32> = (0..1 << N)
                    .filter(|hand: &u32| hand & !possible == 0 && hand.count_ones() == k)
                    .collect();
                let scores: Vec<f64> = hands
                    .iter()
                    .map(|hand| {
                        let held: Vec<usize> = (0..N).filter(|t| hand >> t & 1 == 1).collect();
                        let two = |i: usize| held[..i].iter().map(move |&a| (a, i));
                        let pairs = (0..held.len()).flat_map(two);
                        let pairs: f64 = pairs.map(|(a, i)| pair[a * N + held[i]]).sum();
                        held.iter().map(|&t| single[t]).sum::<f64>() + pairs
                    })
                    .collect();
                assert_eq!(score(possible, k, &single, &pair), (hands, scores));
            }
        }
        // As many as after the opening, when an observer knows where three of the thirty are.
        let (hands, _) = score((1 << 27) - 1, LISTED, &[0.0; 30], &[0.0; 900]);
        assert_eq!(hands.len(), 296_010);
    }

    #[test]
    #[should_panic(expected = "too many hands")]
    fn score_does_not_list_hands_of_seven() {
        score((1 << 27) - 1, LISTED + 1, &[0.0; 30], &[0.0; 900]);
    }

    #[test]
    fn a_card_history_is_a_way_the_cards_may_have_come() {
        const HISTORIES: usize = 8;
        let tallies: Vec<(usize, usize)> = looks(8)
            .map(|mut look| {
                let histories = card_histories(&look.record, HISTORIES, &mut look.rng);
                let (record, board) = (&look.record, look.game.board);
                let (k, other) = (board.n_card_types, 1 - record.seat);
                let moments = 1 + record.past.len();
                assert_eq!(histories.len(), HISTORIES * moments * k);
                let (mut claims, mut odd_claims) = (0, 0);
                for history in histories.chunks_exact(moments * k) {
                    let hands: Vec<&[u8]> = history.chunks_exact(k).collect();
                    let befores = record.past.iter().map(|decision| &decision.before);
                    let befores = std::iter::once(&record.opening).chain(befores);
                    for (hand, before) in hands.iter().zip(befores) {
                        // The hand of a record's state is what is known of it.
                        let size: u32 = hand.iter().map(|&count| u32::from(count)).sum();
                        let known = before.hand_size(other);
                        assert_eq!(size, known + u32::from(before.unknown[other]), "{look}");
                        // After a reshuffle a card may be dealt back to when it lay in sight.
                        let shuffled_since = before.deck_len != record.now.deck_len;
                        let unseen = before.unseen_counts(record.seat);
                        for (card, &count) in hand.iter().enumerate() {
                            let known = before.certain_of(other)[card];
                            let most = i16::from(known) + unseen[card];
                            assert!(count >= known, "{look}");
                            assert!(count <= board.cards_per_type(card as u8), "{look}");
                            assert!(shuffled_since || i16::from(count) <= most, "{look}");
                        }
                    }
                    assert_eq!(hands[0], *hands.get(1).unwrap_or(&hands[0]), "{look}");
                    for (i, decision) in record.past.iter().enumerate() {
                        let mut after = hands[1 + i].to_vec();
                        let mut drawn = 0;
                        let action = decision.action.and_then(|a| look.game.space.decode(a));
                        match action {
                            Some(Decoded::Draw { slot: BLIND_SLOT }) => drawn = 1,
                            Some(Decoded::Draw { slot }) => {
                                after[decision.before.faceup[usize::from(slot)] as usize] += 1;
                            }
                            Some(Decoded::Claim { segment, pay }) => {
                                let (_, coloured, locomotives) = decision.paid.unwrap();
                                let mut before = decision.before.clone();
                                before.hand[other * k..(other + 1) * k].copy_from_slice(&after);
                                let segment = usize::from(segment);
                                let length = board.seg_len[segment];
                                let paid = before.payment_for(segment, length, pay);
                                claims += 1;
                                odd_claims += usize::from(paid != Ok((coloured, locomotives)));
                                after[usize::from(pay)] -= coloured;
                                after[usize::from(board.locomotive)] -= locomotives;
                            }
                            _ => {}
                        }
                        if let Some(next) = hands.get(2 + i) {
                            let more = |(next, after): (&u8, &u8)| next.checked_sub(*after);
                            let more: Option<Vec<u8>> = next.iter().zip(&after).map(more).collect();
                            let more = more.unwrap_or_else(|| panic!("{look}: a card is lost"));
                            assert_eq!(more.iter().sum::<u8>(), drawn, "{look}");
                        } else {
                            // And it ends with cards that nobody has seen yet.
                            let unseen = record.now.unseen_counts(record.seat);
                            for (card, &count) in after.iter().enumerate() {
                                let known = record.now.certain_of(other)[card];
                                assert!(i16::from(count) <= i16::from(known) + unseen[card]);
                            }
                        }
                    }
                }
                (claims, odd_claims)
            })
            .collect();
        let claims: usize = tallies.iter().map(|(claims, _)| claims).sum();
        let odd: usize = tallies.iter().map(|(_, odd)| odd).sum();
        // One in a thousand here: a draw that the claims leave no card for gets any.
        assert!(
            odd * 200 < claims,
            "{odd} of {claims} claims would be paid otherwise"
        );
    }

    #[test]
    fn rows_are_what_the_other_side_would_have_seen() {
        let met: BTreeSet<&str> = looks(1)
            .flat_map_iter(|mut look| {
                let histories = card_histories(&look.record, 3, &mut look.rng);
                let (record, space) = (&look.record, look.game.space);
                let (k, other) = (look.game.board.n_card_types, 1 - record.seat);
                let (size, n_actions) = (observation_size(&record.now), usize::from(space.n));
                let mut tickets: Vec<u8> = (0..look.game.board.n_tickets as u8).collect();
                let mut some = |rng: &mut Pcg32, count: usize| {
                    rng.shuffle(&mut tickets);
                    tickets[..count].to_vec()
                };
                let mut met = Vec::new();
                let theirs = |state: &&State| usize::from(state.cur) == other;
                let decisions = look.positions.split_last().unwrap().1.iter().filter(theirs);
                for (moment, real) in decisions.enumerate() {
                    // The slow way: give the other side the tickets and cards in the real
                    // position, and look at it from there.
                    let slow = |change: &dyn Fn(&mut State), cards: &[u8]| {
                        let mut state = real.clone();
                        state.hand[other * k..(other + 1) * k].copy_from_slice(cards);
                        change(&mut state);
                        let (mut seen, mut moves) = (vec![0.0; size], vec![0; n_actions]);
                        encode(&state, other, &mut seen);
                        state.legal_action_mask(&mut moves);
                        (seen, moves)
                    };
                    let cards: Vec<&[u8]> = histories
                        .chunks_exact(k)
                        .skip(moment)
                        .step_by(1 + record.past.len())
                        .collect();
                    let mut mask = vec![9; n_actions];
                    if moment == 0 {
                        let offers: Vec<u8> = (0..5).flat_map(|_| some(&mut look.rng, 3)).collect();
                        let mut obs = vec![9.0; 5 * size];
                        encode_opening(record, &offers, &cards.concat(), &mut obs, &mut mask);
                        let rows = obs.chunks_exact(size).zip(offers.chunks_exact(3));
                        for (j, (row, offer)) in rows.enumerate() {
                            let offered = |state: &mut State| state.offer.copy_from_slice(offer);
                            let slow = slow(&offered, cards[j % cards.len()]);
                            assert!((row, &mask) == (&slow.0, &slow.1), "{look}");
                        }
                    } else if real.offer_len == 0 {
                        let held = real.tickets[other].count_ones() as usize;
                        let hand = |tickets: Vec<u8>| tickets.iter().fold(0, |m, t| m | 1 << t);
                        let hands: Vec<u32> =
                            (0..4).map(|_| hand(some(&mut look.rng, held))).collect();
                        let mut obs = vec![9.0; (hands.len() + cards.len()) * size];
                        mask.resize(cards.len() * n_actions, 9);
                        encode_decision(
                            record,
                            moment - 1,
                            &hands,
                            &cards.concat(),
                            &mut obs,
                            &mut mask,
                        );
                        let rows: Vec<&[f32]> = obs.chunks_exact(size).collect();
                        let (of_hands, of_cards) = rows.split_at(hands.len());
                        for (h, c) in
                            (0..hands.len()).flat_map(|h| (0..cards.len()).map(move |c| (h, c)))
                        {
                            let slow = slow(
                                &|state: &mut State| state.tickets[other] = hands[h],
                                cards[c],
                            );
                            let base = of_cards[0];
                            let row = of_hands[h].iter().zip(of_cards[c]).zip(base);
                            let row =
                                row.map(|((of_hand, of_cards), base)| of_hand + of_cards - base);
                            assert!(
                                row.zip(&slow.0)
                                    .all(|(row, slow)| (row - slow).abs() < 1e-6),
                                "{look}"
                            );
                            assert!(c > 0 || *of_hands[h] == slow.0, "{look}");
                            assert!(h > 0 || *of_cards[c] == slow.0, "{look}");
                            assert!(mask[c * n_actions..][..n_actions] == slow.1, "{look}");
                        }
                        met.push(PHASE_NAMES[usize::from(real.phase)]);
                    }
                }
                met
            })
            .collect();
        assert_eq!(met.len(), 2, "only saw {met:?}");
    }

    #[test]
    #[should_panic(expected = "is hidden")]
    fn a_later_choice_of_tickets_cannot_be_encoded() {
        looks(1).for_each(|mut look| {
            let cards = card_histories(&look.record, 1, &mut look.rng);
            let chose = |decision: &Decision| decision.action.is_none();
            if let Some(i) = look.record.past.iter().position(chose) {
                let cards = &cards[..look.game.board.n_card_types];
                let mut obs = vec![0.0; 2 * observation_size(&look.record.now)];
                let mut mask = vec![0; usize::from(look.game.space.n)];
                encode_decision(&look.record, i, &[0b11], cards, &mut obs, &mut mask);
            }
        });
    }
}
