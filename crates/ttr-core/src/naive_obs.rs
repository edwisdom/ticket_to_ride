//! A deliberately naive observation encoder, for differential testing inside the crate.
//!
//! Mutation testing showed most of `obs.rs` was checked only by comparison with recorded
//! values (the golden corpus): replacing `own_hand` with nothing, or a normalizer's `/` with
//! `*`, survived every explicit test. Recorded values stop applying the day `OBS_VERSION`
//! moves; this does not.
//!
//! Every feature is recomputed here straight from the state and the spec's description of
//! it -- one line per feature, remaining costs by Bellman-Ford -- and compared with
//! [`crate::obs::encode`] bit for bit, at every few steps and every ticket offer of random
//! and H3 games on every map and seat count, for every seat.
//!
//! Two features depend on *which* cheapest route the encoder takes, and the route is its
//! choice -- the fewest segments among the cheapest, ties to its search order. For those
//! (`on_my_steiner_tree`, `fragility`) the reference takes the encoder's routes
//! ([`crate::obs::ticket_route`]) and checks everything promised about them from scratch:
//! each is a path between the ticket's cities, costs exactly the Bellman-Ford distance, and
//! has the fewest segments any cheapest route has; the plan is the union of their free
//! segments; and fragility is recomputed by re-running Bellman-Ford with each free segment
//! removed. What a claim would change (`claims`) is found by making it, on a copy of the board,
//! and working out every ticket's cost afresh. The Steiner cost comes from [`crate::graph::steiner_cost_exact`] and the longest
//! trail from [`crate::graph::longest_trail`], both checked against brute force in
//! `naive_graph`.
//!
//! `OBS_VERSION` 2 removed the quirks version 1 had and this reference used to reproduce:
//! the plan walk could truncate on my own track, `extends_my_chain` missed each component's
//! root city, and own-hand counts divided locomotives by the colour count.
#![allow(clippy::needless_range_loop)]

use crate::board::{GRAY, NO_SIBLING, UNREACHABLE};
use crate::config::{CLOSED, EMPTY_SLOT, FREE, NO_TICKET, NOT_TRIGGERED, PHASE_DRAW_SECOND};
use crate::graph::{longest_trail, steiner_cost_exact};
use crate::obs::{spec_for, ticket_route};
use crate::obs_spec::{COST_BUCKETS, HAND_BUCKETS, OPPONENT_SLOTS, TRAIN_BUCKETS};
use crate::state::State;

/// Offsets by name, from the spec (whose layout is pinned separately).
struct Lookup {
    map: &'static str,
}

impl Lookup {
    fn at(&self, block: &str, entity: usize, field: &str) -> usize {
        let spec = spec_for(self.map);
        let b = spec
            .blocks
            .iter()
            .find(|b| b.name == block)
            .unwrap_or_else(|| panic!("no block {block}"));
        let f = b
            .fields
            .iter()
            .find(|f| f.name == field)
            .unwrap_or_else(|| panic!("no field {block}.{field}"));
        b.offset + entity * b.stride + f.offset
    }

    fn width(&self, block: &str, field: &str) -> usize {
        let spec = spec_for(self.map);
        let b = spec.blocks.iter().find(|b| b.name == block).unwrap();
        b.fields.iter().find(|f| f.name == field).unwrap().width
    }
}

fn ratio(numerator: f64, denominator: f64) -> f32 {
    (numerator / denominator) as f32
}

fn flag(on: bool) -> f32 {
    if on { 1.0 } else { 0.0 }
}

/// Cost to me of crossing `segment`: free if mine, its length if free and claimable by me,
/// impassable otherwise (anyone else's, closed, or the twin of my own track at 4-5 seats).
fn crossing_cost(state: &State, me: u8, segment: usize) -> u32 {
    let board = state.board;
    let owner = state.seg_owner[segment];
    if owner == me {
        return 0;
    }
    if owner != FREE {
        return u32::from(UNREACHABLE);
    }
    let twin = board.sibling[segment];
    if !state.rules.doubles_locked && twin != NO_SIBLING && state.seg_owner[usize::from(twin)] == me
    {
        return u32::from(UNREACHABLE);
    }
    u32::from(board.seg_len[segment])
}

/// Bellman-Ford from `source` over [`crossing_cost`], capped at `UNREACHABLE`.
fn costs_from(state: &State, me: u8, source: u8) -> Vec<u32> {
    costs_without(state, me, source, None)
}

/// [`costs_from`] with the segment `without`, if any, uncrossable.
fn costs_without(state: &State, me: u8, source: u8, without: Option<usize>) -> Vec<u32> {
    let board = state.board;
    let mut dist = vec![u32::from(UNREACHABLE); board.n_cities];
    dist[usize::from(source)] = 0;
    for _ in 0..board.n_cities {
        let mut changed = false;
        for s in 0..board.n_segments {
            let w = crossing_cost(state, me, s);
            if w >= u32::from(UNREACHABLE) || without == Some(s) {
                continue;
            }
            let (a, b) = (usize::from(board.seg_a[s]), usize::from(board.seg_b[s]));
            for (x, y) in [(a, b), (b, a)] {
                if dist[x] + w < dist[y] {
                    dist[y] = dist[x] + w;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    dist
}

/// The fewest segments on any cheapest route from `source` to every city: Bellman-Ford
/// over (cost, segments) pairs, compared lexicographically.
fn fewest_segments_from(state: &State, me: u8, source: u8) -> Vec<(u32, u32)> {
    let board = state.board;
    let mut best = vec![(u32::from(UNREACHABLE), 0); board.n_cities];
    best[usize::from(source)] = (0, 0);
    for _ in 0..board.n_cities * board.n_cities {
        let mut changed = false;
        for s in 0..board.n_segments {
            let w = crossing_cost(state, me, s);
            if w >= u32::from(UNREACHABLE) {
                continue;
            }
            let (a, b) = (usize::from(board.seg_a[s]), usize::from(board.seg_b[s]));
            for (x, y) in [(a, b), (b, a)] {
                if best[x].0 >= u32::from(UNREACHABLE) {
                    continue;
                }
                let through = (best[x].0 + w, best[x].1 + 1);
                if through < best[y] {
                    best[y] = through;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    best
}

/// Everything promised of a ticket's route: a path from `a` to `b`, costing `cost`, with
/// the fewest segments of any cheapest route.
fn check_route(state: &State, me: u8, a: u8, b: u8, cost: u32, route: &[(u16, u8)]) {
    let board = state.board;
    let mut here = a;
    let mut paid = 0;
    for &(segment, owner) in route {
        let s = usize::from(segment);
        assert_eq!(owner, state.seg_owner[s], "route owner of segment {s}");
        here = if board.seg_a[s] == here {
            board.seg_b[s]
        } else {
            assert_eq!(
                board.seg_b[s], here,
                "route breaks at segment {s}: {route:?}"
            );
            board.seg_a[s]
        };
        paid += crossing_cost(state, me, s);
    }
    assert_eq!(here, b, "route from {a} ends at {here}, not {b}: {route:?}");
    assert_eq!(
        paid, cost,
        "route from {a} to {b} costs {paid}, not {cost}: {route:?}"
    );
    let fewest = fewest_segments_from(state, me, a)[usize::from(b)];
    assert_eq!(
        route.len() as u32,
        fewest.1,
        "route from {a} to {b} has {} segments, a cheapest one has {}: {route:?}",
        route.len(),
        fewest.1
    );
}

/// The worst extra cost of one enemy claim on the route's free segments, or the whole train
/// supply if one cuts the ticket dead.
fn worst_closure(state: &State, me: u8, a: u8, b: u8, cost: u32, route: &[(u16, u8)]) -> f64 {
    let supply = f64::from(state.board.raw.trains_per_player);
    let mut worst = 0;
    for &(segment, owner) in route {
        if owner != FREE {
            continue;
        }
        let detour = costs_without(state, me, a, Some(usize::from(segment)))[usize::from(b)];
        if detour >= u32::from(UNREACHABLE) {
            return supply;
        }
        worst = worst.max(detour - cost);
    }
    f64::from(worst)
}

/// What `observer` cannot account for: the deck plus everyone else's blind draws.
fn unseen(state: &State, observer: usize) -> Vec<i32> {
    let board = state.board;
    let k = board.n_card_types;
    (0..k)
        .map(|c| {
            let mut n = i32::from(board.deck_composition_counts[c]);
            n -= i32::from(state.hand[observer * k + c]);
            n -= i32::from(state.discard[c]);
            n -= state.faceup.iter().filter(|&&f| f == c as i8).count() as i32;
            for p in 0..state.n_players() {
                if p != observer {
                    n -= i32::from(state.certain[p * k + c]);
                }
            }
            n
        })
        .collect()
}

/// The observation, recomputed.
pub(crate) fn naive_encode(state: &State, player: usize) -> Vec<f32> {
    let board = state.board;
    let at = Lookup { map: board.name };
    let mut out = vec![0.0f32; spec_for(board.name).size];
    let n = state.n_players();
    let me = player as u8;
    let k = board.n_card_types;
    let supply = f64::from(board.raw.trains_per_player);
    let deck = board.deck_size as f64;
    let printed = |c: usize| f64::from(board.deck_composition_counts[c]);
    // Opponents by distance in turn order: whoever acts next is slot 0.
    let order: Vec<usize> = (1..n).map(|i| (player + i) % n).collect();

    // -- segments -----------------------------------------------------------------------
    let hand = &state.hand[player * k..(player + 1) * k];
    let wilds = hand[usize::from(board.locomotive)];
    let on_my_track = |city: u8| {
        (0..board.n_segments)
            .any(|t| state.seg_owner[t] == me && (board.seg_a[t] == city || board.seg_b[t] == city))
    };
    for s in 0..board.n_segments {
        let color = board.seg_color[s];
        let column = if color == GRAY {
            board.n_colors
        } else {
            usize::from(color)
        };
        out[at.at("segment_static", s, "required_color") + column] = 1.0;

        let owner = state.seg_owner[s];
        let owner_slot = if owner == FREE || owner == CLOSED {
            0
        } else if owner == me {
            1
        } else {
            2 + order.iter().position(|&o| o == usize::from(owner)).unwrap()
        };
        out[at.at("segment_dynamic", s, "owner") + owner_slot] = 1.0;
        out[at.at("segment_dynamic", s, "closed")] = flag(owner == CLOSED);
        let twin = board.sibling[s];
        out[at.at("segment_dynamic", s, "twin_locked")] =
            flag(twin != NO_SIBLING && state.seg_owner[usize::from(twin)] == me);

        // The most of this route I could pay for now: my best colour plus every wild, or
        // the wilds alone; a colour I hold none of contributes nothing.
        let length = board.seg_len[s];
        let reach = |c: usize| if hand[c] > 0 { hand[c] + wilds } else { 0 };
        let best = if color == GRAY {
            (0..board.n_colors).map(reach).max().unwrap_or(0)
        } else {
            reach(usize::from(color))
        }
        .max(wilds);
        let short = length.saturating_sub(best);
        out[at.at("segment_dynamic", s, "can_afford_now")] =
            flag(owner == FREE && short == 0 && state.trains[player] >= length);
        for (i, &edge) in HAND_BUCKETS.iter().enumerate() {
            out[at.at("segment_dynamic", s, "cards_short") + i] = flag(short >= edge);
        }
        let (a, b) = (board.seg_a[s], board.seg_b[s]);
        out[at.at("segment_dynamic", s, "extends_my_chain")] =
            flag(owner == FREE && (on_my_track(a) || on_my_track(b)));
    }

    // -- my hand ------------------------------------------------------------------------
    for c in 0..k {
        out[at.at("own_hand", 0, "counts") + c] = ratio(f64::from(hand[c]), printed(c));
        for level in 1..=6u8 {
            let name = if level == 1 {
                "thermometer".to_string()
            } else {
                format!("thermometer{level}")
            };
            out[at.at("own_hand", 0, &name) + c] = flag(hand[c] >= level);
        }
    }

    // -- tickets --------------------------------------------------------------------------
    let max_points = f64::from(*board.ticket_points.iter().max().unwrap());
    let mut terminals: Vec<u8> = Vec::new();
    let mut planned = vec![false; board.n_segments];
    for t in 0..board.n_tickets {
        out[at.at("tickets", t, "points")] = ratio(f64::from(board.ticket_points[t]), max_points);
        if state.tickets[player] >> t & 1 == 0 {
            continue;
        }
        let (a, b) = (board.ticket_a[t], board.ticket_b[t]);
        let cost = costs_from(state, me, a)[usize::from(b)];
        out[at.at("tickets", t, "held")] = 1.0;
        out[at.at("tickets", t, "connected")] = flag(cost == 0);
        let dead = cost >= u32::from(UNREACHABLE);
        out[at.at("tickets", t, "is_dead")] = flag(dead);
        if dead {
            continue;
        }
        out[at.at("tickets", t, "remaining_cost")] = ratio(f64::from(cost), supply);
        for (i, &edge) in COST_BUCKETS.iter().enumerate() {
            out[at.at("tickets", t, "cost_thermometer") + i] = flag(cost >= u32::from(edge));
        }
        if cost > 0 {
            terminals.push(a);
            terminals.push(b);
            let route = ticket_route(state, player, t);
            check_route(state, me, a, b, cost, &route);
            for &(segment, owner) in &route {
                if owner == FREE {
                    planned[usize::from(segment)] = true;
                }
            }
            out[at.at("tickets", t, "fragility")] =
                ratio(worst_closure(state, me, a, b, cost, &route), supply);
        }
    }
    for (s, &on_plan) in planned.iter().enumerate() {
        out[at.at("segment_dynamic", s, "on_my_steiner_tree")] = flag(on_plan);
    }

    // -- the tree over every open ticket --------------------------------------------------
    let (tree, exact) = steiner_cost_exact(
        board,
        &state.seg_owner[..board.n_segments],
        me,
        &terminals,
        state.rules.doubles_locked,
    );
    let capped = f64::from(tree.min(2 * u32::from(board.raw.trains_per_player)));
    out[at.at("steiner", 0, "remaining_cost")] = ratio(capped, supply);
    out[at.at("steiner", 0, "cost_minus_trains")] =
        ratio(f64::from(state.trains[player]) - capped, supply);
    out[at.at("steiner", 0, "exact")] = flag(exact);

    // -- the table ------------------------------------------------------------------------
    for (slot, &card) in state.faceup.iter().enumerate() {
        let column = if card == EMPTY_SLOT { k } else { card as usize };
        out[at.at("faceup", slot, "card") + column] = 1.0;
    }
    let discarded: u32 = state.discard[..k].iter().map(|&c| u32::from(c)).sum();
    let tickets_left = state.tdeck[..board.n_tickets]
        .iter()
        .filter(|&&t| t != NO_TICKET)
        .count();
    let hidden = unseen(state, player);
    out[at.at("piles", 0, "deck_size")] = ratio(f64::from(state.deck_len - state.deck_pos), deck);
    out[at.at("piles", 0, "discard_size")] = ratio(f64::from(discarded), deck);
    out[at.at("piles", 0, "ticket_deck_size")] = ratio(tickets_left as f64, board.n_tickets as f64);
    for c in 0..k {
        out[at.at("piles", 0, "discard_composition") + c] =
            ratio(f64::from(state.discard[c]), printed(c));
        out[at.at("piles", 0, "unseen") + c] = ratio(f64::from(hidden[c]), printed(c));
    }

    // -- opponents ------------------------------------------------------------------------
    assert!(order.len() <= OPPONENT_SLOTS);
    for (slot, &seat) in order.iter().enumerate() {
        out[at.at("opponents", slot, "present")] = 1.0;
        let trains = state.trains[seat];
        out[at.at("opponents", slot, "trains")] = ratio(f64::from(trains), supply);
        for (i, &edge) in TRAIN_BUCKETS.iter().enumerate() {
            out[at.at("opponents", slot, "trains_thermometer") + i] = flag(trains >= edge);
        }
        out[at.at("opponents", slot, "score")] = ratio(f64::from(state.score[seat]), 100.0);
        let held: u32 = state.hand[seat * k..(seat + 1) * k]
            .iter()
            .map(|&c| u32::from(c))
            .sum();
        out[at.at("opponents", slot, "hand_size")] = ratio(f64::from(held), deck);
        out[at.at("opponents", slot, "ticket_count")] = ratio(
            f64::from(state.tickets[seat].count_ones()),
            board.n_tickets as f64,
        );
        out[at.at("opponents", slot, "blind_draws")] = ratio(f64::from(state.unknown[seat]), deck);
        let claimed = (0..board.n_segments)
            .filter(|&s| state.seg_owner[s] == seat as u8)
            .count();
        out[at.at("opponents", slot, "segments_claimed")] =
            ratio(claimed as f64, board.n_segments as f64);
        let trail = longest_trail(board, &state.seg_owner[..board.n_segments], seat as u8);
        out[at.at("opponents", slot, "longest_chain")] = ratio(f64::from(trail), supply);
        for c in 0..k {
            let certain = i32::from(state.certain[seat * k + c]);
            out[at.at("opponents", slot, "certain") + c] = ratio(f64::from(certain), printed(c));
            let possible = certain + hidden[c].min(i32::from(state.unknown[seat]));
            out[at.at("opponents", slot, "max_possible") + c] =
                ratio(f64::from(possible), printed(c));
        }
    }

    // -- the clock -------------------------------------------------------------------------
    out[at.at("clock", 0, "phase") + usize::from(state.phase)] = 1.0;
    assert!(n - 2 < at.width("clock", "seats"));
    out[at.at("clock", 0, "seats") + (n - 2)] = 1.0;
    out[at.at("clock", 0, "draws_left")] = flag(state.phase == PHASE_DRAW_SECOND);
    let triggered = state.final_left != NOT_TRIGGERED;
    out[at.at("clock", 0, "final_triggered")] = flag(triggered);
    if triggered {
        out[at.at("clock", 0, "final_countdown")] = ratio(f64::from(state.final_left), n as f64);
    }
    out[at.at("clock", 0, "turn")] = ratio(f64::from(state.turn.min(200)), 200.0);
    let mine = state.trains[player];
    out[at.at("clock", 0, "my_trains")] = ratio(f64::from(mine), supply);
    for (i, &edge) in TRAIN_BUCKETS.iter().enumerate() {
        out[at.at("clock", 0, "my_trains_thermometer") + i] = flag(mine >= edge);
    }
    out[at.at("clock", 0, "my_score")] = ratio(f64::from(state.score[player]), 100.0);
    out[at.at("clock", 0, "my_ticket_count")] = ratio(
        f64::from(state.tickets[player].count_ones()),
        board.n_tickets as f64,
    );
    let scores = &state.score[..n];
    let ahead = scores.iter().filter(|&&s| s > state.score[player]).count();
    out[at.at("clock", 0, "score_rank")] = (1.0 - ahead as f64 / (n - 1).max(1) as f64) as f32;
    let leader = *scores.iter().max().unwrap();
    out[at.at("clock", 0, "gap_to_leader")] = ratio(f64::from(leader - state.score[player]), 100.0);

    // -- the tickets on offer, if it is me choosing -----------------------------------------
    let offered: Vec<usize> = state
        .offer
        .iter()
        .filter(|&&t| t != NO_TICKET && usize::from(state.cur) == player)
        .map(|&t| usize::from(t))
        .collect();
    let need = |t: usize| costs_from(state, me, board.ticket_a[t])[usize::from(board.ticket_b[t])];
    for (slot, &t) in offered.iter().enumerate() {
        let cost = need(t);
        let dead = cost >= u32::from(UNREACHABLE);
        out[at.at("offer", slot, "present")] = 1.0;
        out[at.at("offer", slot, "ticket") + t] = 1.0;
        out[at.at("offer", slot, "points")] = ratio(f64::from(board.ticket_points[t]), max_points);
        out[at.at("offer", slot, "connected")] = flag(cost == 0);
        out[at.at("offer", slot, "is_dead")] = flag(dead);
        if !dead {
            out[at.at("offer", slot, "remaining_cost")] = ratio(f64::from(cost), supply);
            for (i, &edge) in COST_BUCKETS.iter().enumerate() {
                out[at.at("offer", slot, "cost_thermometer") + i] = flag(cost >= u32::from(edge));
            }
        }
    }
    // Each keep: its tickets' points, and the tree over my open tickets and its open ones.
    for mask in 1..1usize << offered.len() {
        let mut points = 0;
        let mut joined = terminals.clone();
        for (slot, &t) in offered.iter().enumerate() {
            if mask >> slot & 1 == 1 {
                points += u32::from(board.ticket_points[t]);
                if need(t) > 0 && need(t) < u32::from(UNREACHABLE) {
                    joined.extend([board.ticket_a[t], board.ticket_b[t]]);
                }
            }
        }
        let (tree, _) = steiner_cost_exact(
            board,
            &state.seg_owner[..board.n_segments],
            me,
            &joined,
            state.rules.doubles_locked,
        );
        let capped = f64::from(tree.min(2 * u32::from(board.raw.trains_per_player)));
        out[at.at("keep", mask - 1, "points")] = ratio(f64::from(points), max_points);
        out[at.at("keep", mask - 1, "cost")] = ratio(capped, supply);
        out[at.at("keep", mask - 1, "slack")] =
            ratio(f64::from(state.trains[player]) - capped, supply);
    }

    // -- the rest of what I can see ---------------------------------------------------------
    let trail = longest_trail(board, &state.seg_owner[..board.n_segments], me);
    out[at.at("public", 0, "my_longest_chain")] = ratio(f64::from(trail), supply);
    for c in 0..k {
        let certain = f64::from(state.certain[player * k + c]);
        out[at.at("public", 0, "my_certain") + c] = ratio(certain, printed(c));
    }
    out[at.at("public", 0, "pass_streak")] = ratio(f64::from(state.pass_streak), n as f64);
    out[at.at("public", 0, "turn")] = ratio(f64::from(state.turn), 200.0);

    // -- what claiming each segment would change ----------------------------------------------
    let open = open_ways(state);
    for s in 0..board.n_segments {
        for ((field, i), value) in claim_facts(state, me, s, &open) {
            out[at.at("claims", s, field) + i] = value;
        }
    }
    out
}

/// A ticket that a seat has the trains for: what it costs the seat now, and what the way to
/// every city costs from either end.
struct OpenWay {
    seat: u8,
    ticket: usize,
    now: u32,
    from_a: Vec<u32>,
    from_b: Vec<u32>,
}

/// Every ticket that any seat could still finish and has not, whoever holds it.
fn open_ways(state: &State) -> Vec<OpenWay> {
    let board = state.board;
    let mut out = Vec::new();
    for seat in 0..state.n_players() as u8 {
        for ticket in 0..board.n_tickets {
            let (a, b) = (board.ticket_a[ticket], board.ticket_b[ticket]);
            let from_a = costs_from(state, seat, a);
            let now = from_a[usize::from(b)];
            if now > 0 && now <= u32::from(state.trains[usize::from(seat)]) {
                let from_b = costs_from(state, seat, b);
                out.push(OpenWay {
                    seat,
                    ticket,
                    now,
                    from_a,
                    from_b,
                });
            }
        }
    }
    out
}

/// The row of `claims` for segment `s`, or nothing if it cannot be claimed any more.
fn claim_facts(
    state: &State,
    me: u8,
    s: usize,
    open: &[OpenWay],
) -> Vec<((&'static str, usize), f32)> {
    let board = state.board;
    let length = board.seg_len[s];
    let trains = |seat: u8| u32::from(state.trains[usize::from(seat)]);
    if crossing_cost(state, me, s) != u32::from(length) || u32::from(length) > trains(me) {
        return Vec::new();
    }
    let mut after = state.clone();
    after.seg_owner[s] = me;
    let twin = usize::from(board.sibling[s]);
    if state.rules.doubles_locked && board.sibling[s] != NO_SIBLING {
        after.seg_owner[twin] = CLOSED;
    }
    let (u, v) = (board.seg_a[s], board.seg_b[s]);
    let held = |t: usize| state.tickets[usize::from(me)] >> t & 1 == 1;
    let cost = |state: &State, seat: u8, t: usize| {
        costs_from(state, seat, board.ticket_a[t])[usize::from(board.ticket_b[t])]
    };
    let points = |t: usize| u32::from(board.ticket_points[t]);
    let supply = u32::from(board.raw.trains_per_player);

    let (mut saves, mut finishes, mut gives_up) = (0, 0, 0);
    for t in (0..board.n_tickets).filter(|&t| held(t)) {
        let (now, then) = (cost(state, me, t), cost(&after, me, t));
        saves += now.min(supply) - then.min(supply);
        finishes += if now > 0 && then == 0 { points(t) } else { 0 };
        let left = trains(me) - u32::from(length);
        gives_up += if now <= trains(me) && then > left {
            points(t)
        } else {
            0
        };
    }

    let (mut detour, mut cuts_off) = ([0; 4], [0; 4]);
    for way in open
        .iter()
        .filter(|way| way.seat != me && !held(way.ticket))
    {
        // Losing a segment that is on no cheapest way costs nothing.
        let through = |x: u8, y: u8| {
            way.from_a[usize::from(x)] + u32::from(length) + way.from_b[usize::from(y)] == way.now
        };
        if !(through(u, v) || through(v, u)) {
            continue;
        }
        let then = cost(&after, way.seat, way.ticket);
        let (a, b) = (board.ticket_a[way.ticket], board.ticket_b[way.ticket]);
        let whole = f64::from(board.dist[usize::from(a)][usize::from(b)]);
        for (i, share) in [f64::NEG_INFINITY, 0.25, 0.5, 0.75].into_iter().enumerate() {
            if (whole - f64::from(way.now)) / whole >= share {
                detour[i] += (then - way.now).min(6) * points(way.ticket);
                cuts_off[i] += if then > trains(way.seat) {
                    points(way.ticket)
                } else {
                    0
                };
            }
        }
    }

    let (mut meets, mut joins) = (0, false);
    for seat in (0..state.n_players() as u8).filter(|&seat| seat != me) {
        let reached = |city: u8| {
            (0..board.n_segments).any(|t| {
                state.seg_owner[t] == seat && (board.seg_a[t] == city || board.seg_b[t] == city)
            })
        };
        meets = meets.max(u8::from(reached(u)) + u8::from(reached(v)));
        if reached(u) && reached(v) {
            let apart = costs_from(state, seat, u)[usize::from(v)] > 0;
            joins |= apart && length <= state.trains[usize::from(seat)];
        }
    }

    let scores = |length: u8| f64::from(board.route_points[usize::from(length)]);
    let mut row = vec![
        (("open", 0), 1.0),
        (
            ("length", 0),
            ratio(f64::from(length), f64::from(board.max_len)),
        ),
        (("points", 0), ratio(scores(length), scores(board.max_len))),
        (("saves", 0), ratio(f64::from(saves), 5.0)),
        (("finishes", 0), ratio(f64::from(finishes), 10.0)),
        (("gives_up", 0), ratio(f64::from(gives_up), 10.0)),
        (("meets", 0), ratio(f64::from(meets), 2.0)),
        (("joins", 0), flag(joins)),
    ];
    for i in 0..4 {
        row.push((("detour", i), ratio(f64::from(detour[i]), 30.0)));
        row.push((("cuts_off", i), ratio(f64::from(cuts_off[i]), 10.0)));
    }
    row
}

#[cfg(test)]
mod tests {
    use rayon::prelude::*;

    use super::*;
    use crate::config::RuleConfig;
    use crate::heuristic::{Heuristic, HeuristicParams, Tier};
    use crate::obs::encode;
    use crate::rng::{Part, stream};
    use crate::state::Game;

    fn configs() -> Vec<(&'static str, usize)> {
        crate::board::all_boards()
            .iter()
            .flat_map(|b| (b.raw.min_players..=b.raw.max_players).map(|n| (b.name, usize::from(n))))
            .collect()
    }

    /// `block[entity].field[i]` for a slot, for failure messages.
    fn name_of(map: &str, slot: usize) -> String {
        for b in spec_for(map).blocks.iter() {
            if slot >= b.offset && slot < b.offset + b.count * b.stride {
                let (entity, inside) = ((slot - b.offset) / b.stride, (slot - b.offset) % b.stride);
                for f in b.fields.iter() {
                    if inside >= f.offset && inside < f.offset + f.width {
                        return format!("{}[{entity}].{}[{}]", b.name, f.name, inside - f.offset);
                    }
                }
            }
        }
        "?".into()
    }

    /// Compare every seat's observation at this position; returns how many were compared.
    fn check(state: &State, context: &str) -> usize {
        let size = spec_for(state.board.name).size;
        let mut fast = vec![0.0f32; size];
        for player in 0..state.n_players() {
            let naive = naive_encode(state, player);
            encode(state, player, &mut fast);
            for slot in 0..size {
                assert_eq!(
                    fast[slot].to_bits(),
                    naive[slot].to_bits(),
                    "{context} seat {player}: slot {slot} ({}) encoder {} naive {}",
                    name_of(state.board.name, slot),
                    fast[slot],
                    naive[slot]
                );
            }
        }
        state.n_players()
    }

    /// How many observations it compared, in every kind of game.
    fn sweep(seeds: std::ops::Range<u64>, every: usize) -> usize {
        let games: Vec<_> = configs()
            .into_iter()
            .flat_map(|(map, n)| seeds.clone().map(move |seed| (map, n, seed)))
            .collect();
        games
            .par_iter()
            .map(|&(map, n, seed)| compare(map, n, seed, every))
            .sum()
    }

    /// The same for one deck, played at random and by H3.
    fn compare(map: &str, n: usize, seed: u64, every: usize) -> usize {
        let game = Game::new(RuleConfig::new(map, n).unwrap()).unwrap();
        let mut compared = 0;
        // Random play reaches the corners; H3 reaches positions a player would.
        for heuristic in [false, true] {
            let mut state = game.new_initial_state(seed);
            let mut rng = stream(seed, &[Part::Str("naive-obs")]);
            let mut agents: Vec<Heuristic> = (0..n)
                .map(|s| {
                    let mut h = Heuristic::new(Tier::H3, HeuristicParams::default(), 0);
                    h.begin_game(s, seed);
                    h
                })
                .collect();
            let mut step = 0;
            loop {
                if step % every == 0 || state.offer_len > 0 || state.is_terminal() {
                    let context = format!("{map} {n}P seed {seed} h3={heuristic} step {step}");
                    compared += check(&state, &context);
                }
                if state.is_terminal() {
                    break;
                }
                let action = if heuristic {
                    let seat = usize::from(state.current_player());
                    agents[seat].act(&mut state)
                } else {
                    state.sample_legal(&mut rng).unwrap()
                };
                state.step(action).unwrap();
                step += 1;
            }
        }
        compared
    }

    #[test]
    fn the_encoder_matches_a_naive_reference_everywhere() {
        let compared = sweep(0..2, 11);
        assert!(compared > 1_000, "only {compared} observations compared");
    }

    #[test]
    #[ignore = "sweep; run with --release -- --ignored"]
    fn the_encoder_matches_a_naive_reference_sweep() {
        let compared = sweep(0..60, 3);
        assert!(compared > 100_000, "only {compared} observations compared");
    }

    #[test]
    fn the_reference_can_disagree() {
        // Guard the guard: a reference that encodes a different seat must not match.
        let game = Game::new(RuleConfig::new("usa", 3).unwrap()).unwrap();
        let mut state = game.new_initial_state(4);
        let mut rng = stream(4, &[Part::Str("naive-obs")]);
        for _ in 0..40 {
            let a = state.sample_legal(&mut rng).unwrap();
            state.step(a).unwrap();
        }
        let mut fast = vec![0.0f32; spec_for("usa").size];
        encode(&state, 0, &mut fast);
        assert_ne!(naive_encode(&state, 1), fast);
    }
}
