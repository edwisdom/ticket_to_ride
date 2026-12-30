//! The observation holds everything the seat to act can see, and nothing it cannot.
//!
//! `OBS_VERSION` 2 broke the first half and no test noticed. Every feature had a test that
//! it moves when the thing it describes moves; none asked what was missing. What was
//! missing was the tickets on offer, so learned agents chose their tickets blind.
//!
//! The check is a round trip. [`seen`] lists what the seat to act can see of a [`State`],
//! and [`read`] recovers the same list from the observation alone. Where the two agree, two
//! positions that differ in anything visible cannot share an observation: an observation
//! reads back only one way.
//!
//! [`seen`] takes `State` apart without `..`, so a new field does not compile here until
//! someone has decided whether a player sees it.
//!
//! What is checked is the *position*. What a player remembers of how it came about -- the
//! tickets they returned, when each route was claimed -- is not in it; those are the planned
//! history features (PLAN.md §14.3).

mod common;

use std::collections::BTreeSet;

use common::{all_configs, game, observe};
use rayon::prelude::*;
use ttr_core::board::Board;
use ttr_core::config::{
    CLOSED, EMPTY_SLOT, FREE, NO_TICKET, NOT_TRIGGERED, PHASE_NAMES, PHASE_TERMINAL,
};
use ttr_core::heuristic::{Heuristic, HeuristicParams, Tier};
use ttr_core::obs::spec_for;
use ttr_core::resample::resample_from_infoset;
use ttr_core::rng::{Part, Pcg32, stream};
use ttr_core::state::State;

/// What the seat to act can see. Seats go by distance in turn order, itself first, as they
/// do in the observation.
#[derive(Debug, PartialEq)]
struct Seen {
    phase: usize,
    draws_left: i32,
    turn: i32,
    pass_streak: i32,
    final_left: Option<i32>,
    owners: Vec<Owner>,
    /// Card type per slot.
    faceup: Vec<Option<usize>>,
    discard: Vec<i32>,
    deck: i32,
    ticket_deck: i32,
    my_hand: Vec<i32>,
    my_tickets: Vec<usize>,
    /// In offer order, which is what the bits of a keep refer to.
    offer: Vec<usize>,
    seats: Vec<Seat>,
}

#[derive(Debug, PartialEq)]
enum Owner {
    Nobody,
    Closed,
    Seat(usize),
}

/// What the whole table can see of one seat.
#[derive(Debug, PartialEq)]
struct Seat {
    trains: i32,
    score: i32,
    ticket_count: i32,
    /// Cards it was seen to take and has not spent, per card type.
    certain: Vec<i32>,
    /// Cards it holds beyond those.
    unknown: i32,
}

fn seen(state: &State) -> Seen {
    let State {
        // Public, or the seat's own.
        board,
        phase,
        cur,
        draws_left,
        turn,
        pass_streak,
        final_left,
        seg_owner,
        faceup,
        discard,
        deck_len,
        deck_pos,
        tdeck_len,
        hand,
        tickets,
        offer,
        offer_len,
        trains,
        score,
        certain,
        unknown,
        // Hidden: the order of both decks, and the streams behind it.
        deck: _,
        tdeck: _,
        tdeck_head: _,
        seed: _,
        rng: _,
        // Fixed for the game, or derived from the rest.
        space: _,
        rules: _,
        discard_total: _,
        flush_capped: _,
        dsu: _,
        board_version: _,
        // The past, not the position.
        history: _,
    } = state;
    let (n, k, me) = (state.n_players(), board.n_card_types, usize::from(*cur));
    let counts = |all: &[u8]| all.iter().map(|&c| i32::from(c)).collect::<Vec<_>>();
    Seen {
        phase: usize::from(*phase),
        draws_left: i32::from(*draws_left),
        turn: i32::from(*turn),
        pass_streak: i32::from(*pass_streak),
        final_left: (*final_left != NOT_TRIGGERED).then_some(i32::from(*final_left)),
        owners: seg_owner[..board.n_segments]
            .iter()
            .map(|&owner| match owner {
                FREE => Owner::Nobody,
                CLOSED => Owner::Closed,
                seat => Owner::Seat((usize::from(seat) + n - me) % n),
            })
            .collect(),
        faceup: faceup
            .iter()
            .map(|&card| (card != EMPTY_SLOT).then_some(card as usize))
            .collect(),
        discard: counts(&discard[..k]),
        deck: i32::from(deck_len - deck_pos),
        ticket_deck: i32::from(*tdeck_len),
        my_hand: counts(&hand[me * k..(me + 1) * k]),
        my_tickets: (0..board.n_tickets)
            .filter(|t| tickets[me] >> t & 1 == 1)
            .collect(),
        offer: offer[..usize::from(*offer_len)]
            .iter()
            .map(|&t| usize::from(t))
            .collect(),
        seats: (0..n)
            .map(|distance| (me + distance) % n)
            .map(|p| Seat {
                trains: i32::from(trains[p]),
                score: i32::from(score[p]),
                ticket_count: tickets[p].count_ones() as i32,
                certain: counts(&certain[p * k..(p + 1) * k]),
                unknown: i32::from(unknown[p]),
            })
            .collect(),
    }
}

/// [`seen`], from the observation alone.
fn read(board: &Board, view: &[f32]) -> Seen {
    let field = |block: &str, entity: usize, name: &str| {
        let b = spec_for(board.name)
            .block(block)
            .unwrap_or_else(|| panic!("no block {block}"));
        let f = b
            .field(name)
            .unwrap_or_else(|| panic!("no field {block}.{name}"));
        let start = b.offset + entity * b.stride + f.offset;
        &view[start..start + f.width]
    };
    let flag = |block: &str, entity: usize, name: &str| field(block, entity, name)[0] == 1.0;
    // The one set position of a one-hot, if there is one.
    let hot = |block: &str, entity: usize, name: &str| {
        let slots = field(block, entity, name);
        assert!(
            slots.iter().sum::<f32>() <= 1.0,
            "{block}[{entity}].{name} is not a one-hot: {slots:?}"
        );
        slots.iter().position(|&x| x == 1.0)
    };
    // The integer a ratio was made from.
    let whole = |value: f32, over: f64| (f64::from(value) * over).round() as i32;
    let ratio = |block: &str, entity: usize, name: &str, over: f64| {
        whole(field(block, entity, name)[0], over)
    };
    let per_type = |block: &str, entity: usize, name: &str| -> Vec<i32> {
        (0u8..)
            .zip(field(block, entity, name))
            .map(|(c, &value)| whole(value, f64::from(board.cards_per_type(c))))
            .collect()
    };

    let supply = f64::from(board.raw.trains_per_player);
    let cards = board.deck_size as f64;
    let tickets = board.n_tickets as f64;
    let n = 2 + hot("clock", 0, "seats").expect("a seat count");

    let my_hand = per_type("own_hand", 0, "counts");
    let my_certain = per_type("public", 0, "my_certain");
    let mut seats = vec![Seat {
        trains: ratio("clock", 0, "my_trains", supply),
        score: ratio("clock", 0, "my_score", 100.0),
        ticket_count: ratio("clock", 0, "my_ticket_count", tickets),
        unknown: my_hand.iter().sum::<i32>() - my_certain.iter().sum::<i32>(),
        certain: my_certain,
    }];
    seats.extend(
        (0..spec_for(board.name).block("opponents").unwrap().count)
            .filter(|&slot| flag("opponents", slot, "present"))
            .map(|slot| Seat {
                trains: ratio("opponents", slot, "trains", supply),
                score: ratio("opponents", slot, "score", 100.0),
                ticket_count: ratio("opponents", slot, "ticket_count", tickets),
                unknown: ratio("opponents", slot, "blind_draws", cards),
                certain: per_type("opponents", slot, "certain"),
            }),
    );
    assert_eq!(seats.len(), n, "a slot per opponent at the table");

    Seen {
        phase: hot("clock", 0, "phase").expect("a phase"),
        draws_left: i32::from(flag("clock", 0, "draws_left")),
        turn: ratio("public", 0, "turn", 200.0),
        pass_streak: ratio("public", 0, "pass_streak", n as f64),
        final_left: flag("clock", 0, "final_triggered")
            .then(|| ratio("clock", 0, "final_countdown", n as f64)),
        owners: (0..board.n_segments)
            .map(|s| match hot("segment_dynamic", s, "owner") {
                Some(0) if flag("segment_dynamic", s, "closed") => Owner::Closed,
                Some(0) => Owner::Nobody,
                Some(slot) => Owner::Seat(slot - 1),
                None => panic!("segment {s} has no owner column set"),
            })
            .collect(),
        faceup: (0..spec_for(board.name).block("faceup").unwrap().count)
            .map(|slot| hot("faceup", slot, "card").expect("a card or an empty slot"))
            .map(|card| (card < board.n_card_types).then_some(card))
            .collect(),
        discard: per_type("piles", 0, "discard_composition"),
        deck: ratio("piles", 0, "deck_size", cards),
        ticket_deck: ratio("piles", 0, "ticket_deck_size", tickets),
        my_hand,
        my_tickets: (0..board.n_tickets)
            .filter(|&t| flag("tickets", t, "held"))
            .collect(),
        offer: (0..spec_for(board.name).block("offer").unwrap().count)
            .filter(|&slot| flag("offer", slot, "present"))
            .map(|slot| hot("offer", slot, "ticket").expect("the ticket in the slot"))
            .collect(),
        seats,
    }
}

/// `state` with everything `me` cannot see dealt again: the cards by the infoset sampler, and
/// which ticket is which among the opponents' tickets, an opponent's offer and the deck.
fn redealt(state: &State, me: usize, rng: &mut Pcg32) -> State {
    let mut other = resample_from_infoset(state, me, rng);
    let hidden_offer = usize::from(state.cur) != me;
    let mut pool: Vec<u8> = (0..state.board.n_tickets as u8)
        .filter(|t| state.tickets[me] >> t & 1 == 0 && (hidden_offer || !state.offer.contains(t)))
        .collect();
    rng.shuffle(&mut pool);
    let mut deal = || pool.pop().expect("as many tickets as before");
    for seat in (0..state.n_players()).filter(|&seat| seat != me) {
        other.tickets[seat] = (0..state.tickets[seat].count_ones()).fold(0, |m, _| m | 1 << deal());
    }
    let offer = other.offer.iter_mut().filter(|_| hidden_offer);
    for slot in offer.chain(&mut other.tdeck).filter(|t| **t != NO_TICKET) {
        *slot = deal();
    }
    assert!(pool.is_empty(), "tickets left over: {pool:?}");
    other
}

/// Visit every decision of `random` uniformly random games and `h3` H3 games on every map
/// and seat count, and gather what the visits return.
fn at_every_decision<T, F>(random: u64, h3: u64, visit: F) -> BTreeSet<T>
where
    T: Ord + Send,
    F: Fn(&State, &mut Pcg32) -> Vec<T> + Sync,
{
    let games: Vec<(&str, usize, u64)> = all_configs()
        .into_iter()
        .flat_map(|(map, n)| (0..random + h3).map(move |seed| (map, n, seed)))
        .collect();
    games
        .into_par_iter()
        .flat_map_iter(|(map, n, seed)| {
            let mut state = game(map, n).new_initial_state(seed);
            let mut rng = stream(seed, &[Part::Str("obs-visible")]);
            let mut agents: Vec<Heuristic> = (0..n)
                .map(|seat| {
                    let mut agent = Heuristic::new(Tier::H3, HeuristicParams::default(), 0);
                    agent.begin_game(seat, seed);
                    agent
                })
                .collect();
            let mut found = BTreeSet::new();
            while state.phase != PHASE_TERMINAL {
                found.extend(visit(&state, &mut rng));
                let action = if seed < random {
                    state.sample_legal(&mut rng).expect("a decision")
                } else {
                    agents[usize::from(state.cur)].act(&mut state)
                };
                state.step(action).expect("a legal action");
            }
            found
        })
        .collect()
}

#[test]
fn everything_the_seat_to_act_sees_is_in_its_observation() {
    let met = at_every_decision(30, 2, |state, _| {
        let (seen, board) = (seen(state), state.board);
        let read = read(board, &observe(state, usize::from(state.cur)));
        let phase = PHASE_NAMES[seen.phase];
        assert_eq!(
            read,
            seen,
            "{} {}P seed {} turn {} {phase}: what the observation says, then what the seat sees",
            board.name,
            seen.seats.len(),
            state.seed,
            state.turn
        );
        // What the games must reach for the comparison to mean anything.
        let table = format!("{} {}P", board.name, seen.seats.len());
        let mut met = vec![format!("{table} {phase}")];
        for (rare, present) in [
            ("an offer of two", seen.offer.len() == 2),
            ("a pass", seen.pass_streak > 0),
            ("a turn past clock.turn's clip", seen.turn > 200),
            ("the last round", seen.final_left.is_some()),
            ("a closed route", seen.owners.contains(&Owner::Closed)),
            ("an empty face-up slot", seen.faceup.contains(&None)),
        ] {
            if present {
                met.push(rare.to_string());
            }
        }
        met
    });
    for (map, n) in all_configs() {
        for phase in &PHASE_NAMES[..usize::from(PHASE_TERMINAL)] {
            let decision = format!("{map} {n}P {phase}");
            assert!(
                met.contains(&decision),
                "no {decision} decision was checked"
            );
        }
    }
    let rare = met.iter().filter(|m| !m.contains("P ")).count();
    assert_eq!(rare, 6, "some rare positions were never met: {met:?}");
}

#[test]
fn nothing_a_seat_cannot_see_is_in_its_observation() {
    let hidden = at_every_decision(6, 1, |state, rng| {
        let choosing = state.offer_len > 0;
        if !choosing && rng.below(8) > 0 {
            return vec![];
        }
        let mut hidden = vec![];
        for me in 0..state.n_players() {
            let other = redealt(state, me, rng);
            assert_eq!(
                observe(&other, me),
                observe(state, me),
                "{} {}P seed {} turn {}: seat {me} sees something hidden from it",
                state.board.name,
                state.n_players(),
                state.seed,
                state.turn
            );
            // Guard the guard: the redeal must change what is hidden.
            if choosing && me != usize::from(state.cur) && other.offer != state.offer {
                hidden.push("an opponent's offer");
            }
            if other.hand != state.hand {
                hidden.push("an opponent's hand");
            }
            if other.tickets != state.tickets {
                hidden.push("an opponent's tickets");
            }
        }
        hidden
    });
    assert_eq!(hidden.len(), 3, "the redeals only changed {hidden:?}");
}
