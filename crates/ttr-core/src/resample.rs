//! Determinization: sample a full state consistent with what one seat can actually see.
//!
//! This is the primitive search is built on (PLAN.md §5.5), and it is the reason the state
//! carries `certain` and `unknown` at all. **It was built in Phase 2 deliberately**: it is
//! the one search hook that constrains the *state layout*, and if the unseen-pool arithmetic
//! did not close against the fields the engine keeps, that was a second-port-pass problem
//! best discovered while the layout was still free (§8.1 mitigation 2).
//!
//! Far less is hidden in Ticket to Ride than people assume. Face-up takes are public, and
//! cards spent on a claim are publicly discarded. Three things are left, and a sample deals
//! each of them again:
//!
//! 1. **Cards.** The engine maintains `hand[p] == certain[p] + unknown[p] blind-drawn cards`,
//!    so the unseen pool is the printed deck minus my hand, the discard, the face-up display
//!    and every opponent's `certain`. Each opponent is dealt `unknown[q]` cards from it by
//!    multivariate hypergeometric, and **the remainder is the deck.**
//! 2. **Tickets.** Every ticket I neither hold nor am choosing from is unseen. Each opponent
//!    is dealt as many as it holds, an offer open to an opponent as many as it shows, and the
//!    remainder is the ticket deck.
//! 3. **The order the discard will come back in**, which is `State::rng`.
//!
//! **Nothing real may survive in a sample**: it must be a function of what the observer sees
//! and of the stream alone. A search built on a sampler that keeps anything back plays
//! against an opponent it can see through, and it does not look broken, it looks strong.
//! Until 2026-12-30 this one kept the opponents' real tickets (docs/GOTCHAS.md).
//!
//! ## Two approximations, stated so nobody "fixes" them by accident
//!
//! * **Uniform resampling ignores correlation with reshuffle boundaries.** A card that
//!   went into the discard and came back around is treated as interchangeable with one
//!   that never left the deck. Modelling that exactly would require reconstructing when
//!   each reshuffle happened relative to each blind draw.
//! * **Every unseen ticket is equally likely to be anywhere.** An opponent's track says a
//!   good deal about its tickets, and a player remembers the ones it returned to the bottom
//!   of the deck. The sampler uses neither; the state does not record who returned what.
//!
//! Neither affects the conservation laws [`assert_consistent`] checks.
//!
//! ## Not frozen, and not cross-checked against Python
//!
//! docs/CONTRACT.md freezes the PRNG, the draw procedure and `state_hash()`. The sampler
//! is none of those, so there is no requirement that it produce the same particles as some
//! future Python twin -- and writing one purely to compare against would be weak evidence
//! anyway, since two implementations agreeing is exactly what a shared misunderstanding
//! looks like. [`assert_consistent`] is the stronger check: it verifies the sample against
//! the *public state*, so it catches both sides being wrong.

use crate::board::FACEUP_SLOTS;
use crate::config::{EMPTY_SLOT, NO_TICKET};
use crate::rng::Pcg32;
use crate::state::State;

/// A conservation law the sample broke.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Inconsistent(pub String);

impl std::fmt::Display for Inconsistent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Inconsistent {}

/// Sample a state consistent with everything `observer` can see, and holding nothing real
/// that it cannot.
///
/// The observer's own hand, tickets and open offer, the discard, the face-up display and
/// every public counter are reproduced exactly. Opponents' blind-drawn cards, their tickets
/// and open offer, both decks and the next reshuffle are dealt again.
///
/// In debug builds every sample is checked with [`assert_consistent`] before it is
/// returned, because determinization bugs are silent and devastating: a sampler that leaks
/// a card produces plausible-looking particles and a search that is confidently wrong.
///
/// # Panics
/// If the public state is itself inconsistent, which would mean the *engine* has a bug
/// rather than the sampler.
pub fn resample_from_infoset(state: &State, observer: usize, rng: &mut Pcg32) -> State {
    let board = state.board;
    let k = board.n_card_types;
    let n = state.n_players();

    // The unseen pool: what the observer cannot account for.
    let unseen = state.unseen_counts(observer);
    let mut pool: Vec<u8> = unseen
        .iter()
        .map(|&c| {
            u8::try_from(c).expect("the unseen pool went negative; the engine's bookkeeping broke")
        })
        .collect();

    let mut sampled = state.clone();

    // Deal each opponent its blind-drawn count by multivariate hypergeometric: draw one
    // card at a time from the pool weighted by what is left, which is exactly sampling
    // without replacement from the multiset.
    for seat in 0..n {
        if seat == observer {
            continue;
        }
        let blind = state.unknown[seat] as usize;
        // Keep what is publicly known; resample only the blind draws.
        for c in 0..k {
            sampled.hand[seat * k + c] = state.certain[seat * k + c];
        }
        for _ in 0..blind {
            let card = draw_from_pool(&mut pool, rng)
                .expect("the unseen pool ran dry before every blind draw was dealt");
            sampled.hand[seat * k + card] += 1;
        }
    }

    // Whatever is left *is* the deck. Rebuilt in canonical order and shuffled, exactly as a
    // reshuffle does -- the observer knows the multiset, never the order.
    let mut deck: Vec<u8> = Vec::with_capacity(pool.iter().map(|&c| c as usize).sum());
    for (card_type, &count) in pool.iter().enumerate() {
        deck.extend(std::iter::repeat_n(card_type as u8, count as usize));
    }
    rng.shuffle(&mut deck);
    sampled.deck[..deck.len()].copy_from_slice(&deck);
    sampled.deck_len = deck.len() as u16;
    // The consumed prefix is gone: a determinization is a *position*, not a replay, and
    // `position_hash` zeroes that prefix for exactly this reason. The seed goes with it.
    sampled.deck_pos = 0;
    sampled.seed = 0;

    deal_tickets(&mut sampled, observer, rng);

    // A copy of the game's own stream would bring every sample's discard back in the real
    // order.
    let mut word = || u64::from(rng.next_u32()) << 32 | u64::from(rng.next_u32());
    sampled.rng = Pcg32::seeded(word(), word());

    debug_assert!(
        assert_consistent(&sampled, state, observer).is_ok(),
        "{}",
        assert_consistent(&sampled, state, observer).unwrap_err()
    );
    sampled
}

/// Deal every ticket `observer` cannot see again: to the opponents, to an offer one of them
/// has open, and to the ticket deck, each getting as many as it had.
fn deal_tickets(sampled: &mut State, observer: usize, rng: &mut Pcg32) {
    let offer_is_hidden = usize::from(sampled.cur) != observer;
    // In id order before the shuffle, so where each ticket really was leaves no trace.
    let mut unseen: Vec<u8> = (0..sampled.board.n_tickets as u8)
        .filter(|t| {
            sampled.tickets[observer] >> t & 1 == 0
                && (offer_is_hidden || !sampled.offer.contains(t))
        })
        .collect();
    rng.shuffle(&mut unseen);
    let mut deal = unseen.into_iter();
    let mut next = || {
        deal.next()
            .expect("fewer unseen tickets than places for them")
    };

    for seat in (0..sampled.n_players()).filter(|&seat| seat != observer) {
        let held = sampled.tickets[seat].count_ones();
        sampled.tickets[seat] = (0..held).fold(0, |mask, _| mask | 1 << next());
    }
    let offer = sampled.offer.iter_mut().filter(|_| offer_is_hidden);
    for slot in offer.chain(&mut sampled.tdeck) {
        if *slot != NO_TICKET {
            *slot = next();
        }
    }
    debug_assert!(deal.next().is_none(), "an unseen ticket was not dealt");
}

/// Draw one card from a count vector, weighted by what remains. Returns `None` if empty.
fn draw_from_pool(pool: &mut [u8], rng: &mut Pcg32) -> Option<usize> {
    let total: u32 = pool.iter().map(|&c| u32::from(c)).sum();
    if total == 0 {
        return None;
    }
    let mut pick = rng.below(total);
    for (card_type, count) in pool.iter_mut().enumerate() {
        let have = u32::from(*count);
        if pick < have {
            *count -= 1;
            return Some(card_type);
        }
        pick -= have;
    }
    unreachable!("the weighted pick fell past the end of a non-empty pool")
}

/// Check a sample against the public state it claims to be consistent with.
///
/// Run on **every** sample in debug builds. Determinization bugs are silent: a sampler
/// that quietly loses a card still produces states that play, and the search built on them
/// is confidently wrong with nothing in the logs.
///
/// Checks, in the order PLAN.md §5.5 lists them: per-type card conservation against the
/// printed deck, every seat's hand *size*, `opp_hand ⊇ certain`, every ticket in exactly one
/// place and every seat's ticket *count*, and exact reproduction of all public state.
///
/// What it cannot see is a leak: a sample holding an opponent's real tickets is consistent
/// too. The tests below are what hold the sampler to dealing them again.
pub fn assert_consistent(
    sample: &State,
    public: &State,
    observer: usize,
) -> Result<(), Inconsistent> {
    let board = sample.board;
    let k = board.n_card_types;
    let n = sample.n_players();

    macro_rules! fail {
        ($($arg:tt)*) => { return Err(Inconsistent(format!($($arg)*))) };
    }

    // 1. Per-type conservation against what is printed: {cards_per_color x n_colors, locos}.
    for c in 0..k {
        let held: u32 = (0..n).map(|p| u32::from(sample.hand[p * k + c])).sum();
        let faceup = sample
            .faceup
            .iter()
            .filter(|&&x| x != EMPTY_SLOT && x as usize == c)
            .count() as u32;
        let in_deck = sample.deck[sample.deck_pos as usize..sample.deck_len as usize]
            .iter()
            .filter(|&&x| x as usize == c)
            .count() as u32;
        let total = held + faceup + u32::from(sample.discard[c]) + in_deck;
        let printed = u32::from(board.cards_per_type(c as u8));
        if total != printed {
            fail!(
                "card type {} ({}): {total} in the sample, {printed} printed",
                c,
                board.color_name(c as u8)
            );
        }
    }

    // 2. Every seat's hand size is public, and the observer's hand is public *exactly*.
    for p in 0..n {
        if sample.hand_size(p) != public.hand_size(p) {
            fail!(
                "seat {p} holds {} cards in the sample, {} publicly",
                sample.hand_size(p),
                public.hand_size(p)
            );
        }
        if p == observer && sample.hand_of(p) != public.hand_of(p) {
            fail!("the observer's own hand was resampled");
        }
        // 3. opp_hand contains certain: nothing publicly known may go missing.
        for c in 0..k {
            let known = public.certain[p * k + c];
            if sample.hand[p * k + c] < known {
                fail!(
                    "seat {p} is publicly known to hold {known} {} but the sample gives it {}",
                    board.color_name(c as u8),
                    sample.hand[p * k + c]
                );
            }
        }
    }

    // 4. Tickets: how many a seat holds is public, which ones only for the observer's own.
    for p in 0..n {
        let (held, known) = (sample.tickets[p], public.tickets[p]);
        if held.count_ones() != known.count_ones() {
            fail!(
                "seat {p} holds {} tickets in the sample, {} publicly",
                held.count_ones(),
                known.count_ones()
            );
        }
        if p == observer && held != known {
            fail!("the observer's own tickets were dealt again");
        }
    }
    if usize::from(public.cur) == observer && sample.offer != public.offer {
        fail!("the offer the observer is choosing from was dealt again");
    }
    // And each ticket is in exactly one place: a hand, the offer or the deck.
    let in_hands = (0..n).flat_map(|p| sample.tickets_of(p));
    let elsewhere = sample.offer.iter().chain(&sample.tdeck).copied();
    let mut places = vec![0u32; board.n_tickets];
    for ticket in in_hands.chain(elsewhere.filter(|&t| t != NO_TICKET)) {
        places[usize::from(ticket)] += 1;
    }
    if let Some(ticket) = places.iter().position(|&count| count != 1) {
        fail!("ticket {ticket} is in {} places", places[ticket]);
    }

    // 5. Every piece of public state reproduced exactly.
    if sample.discard[..k] != public.discard[..k] {
        fail!("the discard is public and was changed");
    }
    if sample.faceup[..FACEUP_SLOTS] != public.faceup[..FACEUP_SLOTS] {
        fail!("the face-up display is public and was changed");
    }
    if sample.seg_owner[..board.n_segments] != public.seg_owner[..board.n_segments] {
        fail!("the board is public and was changed");
    }
    for p in 0..n {
        if sample.trains[p] != public.trains[p] || sample.score[p] != public.score[p] {
            fail!("seat {p}'s trains or banked score changed");
        }
    }
    if (
        sample.phase,
        sample.cur,
        sample.turn,
        sample.draws_left,
        sample.final_left,
        sample.pass_streak,
        sample.offer_len,
        sample.tdeck_len,
    ) != (
        public.phase,
        public.cur,
        public.turn,
        public.draws_left,
        public.final_left,
        public.pass_streak,
        public.offer_len,
        public.tdeck_len,
    ) {
        fail!("a public counter changed");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{PHASE_TICKET_KEEP, RuleConfig};
    use crate::rng::{Part, stream};
    use crate::state::Game;

    fn mid_game(map: &str, n: usize, seed: u64, steps: usize) -> State {
        let game = Game::new(RuleConfig::new(map, n).unwrap()).unwrap();
        let mut state = game.new_initial_state(seed);
        let mut rng = stream(seed, &[Part::Str("resample-setup")]);
        let mut scratch = Vec::new();
        for _ in 0..steps {
            if state.is_terminal() {
                break;
            }
            let Some(a) = state.sample_legal_into(&mut rng, &mut scratch) else {
                break;
            };
            state.step(a).unwrap();
        }
        state
    }

    #[test]
    fn samples_are_consistent_across_maps_seats_and_depths() {
        for (map, seats) in [("usa", 2..=5), ("mini", 2..=4)] {
            for n in seats {
                for seed in 0..4u64 {
                    for depth in [0usize, 20, 80, 200] {
                        let state = mid_game(map, n, seed, depth);
                        for observer in 0..n {
                            let mut rng = stream(seed, &[Part::Str("resample"), Part::Int(7)]);
                            for _ in 0..5 {
                                let sample = resample_from_infoset(&state, observer, &mut rng);
                                assert_consistent(&sample, &state, observer).unwrap_or_else(|e| {
                                    panic!(
                                        "{map} {n}P seed {seed} depth {depth} obs {observer}: {e}"
                                    )
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_sample_depends_only_on_what_the_observer_sees() {
        // Deal the hidden things again, then sample both positions from the same stream. The
        // two samples must be identical to the last byte, both decks' order and the next
        // reshuffle's stream included.
        let mut dealt_again = std::collections::BTreeSet::new();
        for (map, seats) in [("usa", 2..=5), ("mini", 2..=4)] {
            for (n, seed) in seats.flat_map(|n| (0..2u64).map(move |seed| (n, seed))) {
                let game = Game::new(RuleConfig::new(map, n).unwrap()).unwrap();
                let mut state = game.new_initial_state(seed);
                let mut rng = stream(seed, &[Part::Str("sees")]);
                while !state.is_terminal() {
                    for observer in 0..n {
                        let other = resample_from_infoset(&state, observer, &mut rng);
                        let mut twin = rng;
                        let sample = resample_from_infoset(&state, observer, &mut rng);
                        let same = resample_from_infoset(&other, observer, &mut twin);
                        assert_eq!(
                            (sample.serialize(false), sample.seed),
                            (same.serialize(false), same.seed),
                            "{map} {n}P seed {seed} turn {}: seat {observer}'s sample reads \
                             something hidden from it",
                            state.turn
                        );
                        // Guard the guard: `other` must really differ in each hidden thing.
                        let left =
                            |s: &State| s.deck[s.deck_pos.into()..s.deck_len.into()].to_vec();
                        dealt_again.extend(
                            [
                                ("hands", other.hand != state.hand),
                                ("tickets", other.tickets != state.tickets),
                                ("an offer", other.offer != state.offer),
                                ("the deck", left(&other) != left(&state)),
                                ("the ticket deck", other.tdeck != state.tdeck),
                                ("the next reshuffle", other.rng != state.rng),
                                ("the seed", other.seed != state.seed),
                            ]
                            .into_iter()
                            .filter_map(|(what, changed)| changed.then_some(what)),
                        );
                    }
                    let action = state.sample_legal(&mut rng).unwrap();
                    state.step(action).unwrap();
                }
            }
        }
        assert_eq!(
            dealt_again.len(),
            7,
            "only {dealt_again:?} were dealt again"
        );
    }

    #[test]
    fn every_unseen_card_and_ticket_is_equally_likely_in_every_hidden_place() {
        // What the test above cannot see: something real that every sample keeps.
        const SAMPLES: usize = 6000;
        let observer = 0;
        // Seat 1 drawing more tickets in mid-game, with cards drawn blind on both other seats.
        // At the opening choice neither of them holds a ticket yet.
        let state = (0..)
            .flat_map(|seed| (0..150).map(move |steps| mid_game("usa", 3, seed, steps)))
            .find(|s| {
                (s.phase, s.cur, s.offer_len) == (PHASE_TICKET_KEEP, 1, 3)
                    && s.unknown[1] > 3
                    && s.unknown[2] > 3
            })
            .expect("an opponent with an offer open");
        let k = state.board.n_card_types;
        let unseen = state.unseen_counts(observer);
        let unseen_cards: f64 = unseen.iter().map(|&c| f64::from(c)).sum();
        let unseen_tickets =
            state.board.n_tickets as f64 - f64::from(state.tickets[0].count_ones());

        // Counts per hidden place: two hands, then the deck's next card; two ticket hands, the
        // offer, then the ticket deck's next ticket.
        let mut cards = vec![[0usize; 3]; k];
        let mut tickets = vec![[0usize; 4]; state.board.n_tickets];
        let mut rng = stream(1, &[Part::Str("uniform")]);
        for _ in 0..SAMPLES {
            let s = resample_from_infoset(&state, observer, &mut rng);
            for (c, places) in cards.iter_mut().enumerate() {
                for seat in [1, 2] {
                    let blind = s.hand[seat * k + c] - s.certain[seat * k + c];
                    places[seat - 1] += usize::from(blind);
                }
            }
            cards[usize::from(s.deck[0])][2] += 1;
            for seat in [1, 2] {
                for t in s.tickets_of(seat) {
                    tickets[usize::from(t)][seat - 1] += 1;
                }
            }
            for t in s.offer {
                tickets[usize::from(t)][2] += 1;
            }
            tickets[usize::from(s.tdeck[usize::from(s.tdeck_head)])][3] += 1;
        }

        let near = |got: usize, expected: f64, what: &str| {
            assert!(
                (got as f64 - expected).abs() <= 5.0 * expected.sqrt(),
                "{what}: {got} times in {SAMPLES} samples, {expected:.0} expected"
            );
        };
        let blind = [state.unknown[1], state.unknown[2], 1].map(f64::from);
        for (c, places) in cards.iter().enumerate() {
            for (place, (&got, size)) in places.iter().zip(blind).enumerate() {
                let share = f64::from(unseen[c]) / unseen_cards;
                near(
                    got,
                    SAMPLES as f64 * size * share,
                    &format!("card {c}, place {place}"),
                );
            }
        }
        let held = [1, 2].map(|seat: usize| state.tickets[seat].count_ones());
        let sizes = [held[0], held[1], 3, 1].map(f64::from);
        for (t, places) in tickets.iter().enumerate() {
            for (place, (&got, size)) in places.iter().zip(sizes).enumerate() {
                let mine = state.tickets[observer] >> t & 1 == 1;
                let expected = if mine {
                    0.0
                } else {
                    SAMPLES as f64 * size / unseen_tickets
                };
                near(got, expected, &format!("ticket {t}, place {place}"));
            }
        }
    }

    #[test]
    fn a_sample_is_a_playable_state() {
        // Consistency is not enough: the particle has to be steppable, or search would
        // build a tree over positions the engine rejects.
        let state = mid_game("usa", 3, 2, 60);
        let mut rng = stream(2, &[Part::Str("play")]);
        let mut sample = resample_from_infoset(&state, 0, &mut rng);
        sample
            .validate()
            .expect("a sample must satisfy the engine's own invariants");
        let mut scratch = Vec::new();
        for _ in 0..50 {
            if sample.is_terminal() {
                break;
            }
            let a = sample.sample_legal_into(&mut rng, &mut scratch).unwrap();
            sample.step(a).unwrap();
            sample.validate().unwrap();
        }
    }

    #[test]
    fn resampling_actually_varies_the_hidden_cards() {
        // A sampler that returned the true state every time would pass every consistency
        // check and be useless. This is the guard on that.
        let state = mid_game("usa", 2, 5, 60);
        let mut rng = stream(5, &[Part::Str("vary")]);
        let mut hashes = std::collections::HashSet::new();
        for _ in 0..25 {
            hashes.insert(resample_from_infoset(&state, 0, &mut rng).position_hash());
        }
        assert!(
            hashes.len() > 1,
            "every determinization was identical; the sampler is not sampling"
        );
    }

    #[test]
    fn the_observer_sees_its_own_hand_unchanged() {
        for observer in 0..3 {
            let state = mid_game("usa", 3, 9, 70);
            let mut rng = stream(9, &[Part::Str("own")]);
            let sample = resample_from_infoset(&state, observer, &mut rng);
            assert_eq!(sample.hand_of(observer), state.hand_of(observer));
        }
    }

    #[test]
    fn the_consistency_check_is_not_vacuous() {
        // Guard the guard: hand-corrupt a sample in each of the ways that matter and
        // confirm each is caught. A checker that passes everything is worse than none.
        let state = mid_game("usa", 2, 4, 60);
        let mut rng = stream(4, &[Part::Str("guard")]);
        let good = resample_from_infoset(&state, 0, &mut rng);
        assert!(assert_consistent(&good, &state, 0).is_ok());

        let k = state.board.n_card_types;

        // A card conjured into an opponent's hand.
        let mut extra = good.clone();
        extra.hand[k] += 1;
        assert!(
            assert_consistent(&extra, &state, 0).is_err(),
            "an extra card passed"
        );

        // The observer's own hand quietly resampled.
        let mut mine = good.clone();
        let c = (0..k)
            .find(|&c| mine.hand[c] > 0)
            .expect("the observer holds something");
        mine.hand[c] -= 1;
        assert!(
            assert_consistent(&mine, &state, 0).is_err(),
            "a changed own hand passed"
        );

        // The public discard altered.
        let mut discarded = good.clone();
        discarded.discard[0] += 1;
        assert!(
            assert_consistent(&discarded, &state, 0).is_err(),
            "a changed discard passed"
        );

        // One of the observer's tickets swapped for one of the opponent's.
        let mut swapped = good.clone();
        let (mine, theirs) = (swapped.tickets_of(0)[0], swapped.tickets_of(1)[0]);
        for held in &mut swapped.tickets[..2] {
            *held ^= 1 << mine | 1 << theirs;
        }
        assert!(
            assert_consistent(&swapped, &state, 0).is_err(),
            "the observer's tickets were changed and it passed"
        );

        // A ticket in the opponent's hand and in the ticket deck at once.
        let mut doubled = good.clone();
        doubled.tdeck[usize::from(doubled.tdeck_head)] = theirs;
        assert!(
            assert_consistent(&doubled, &state, 0).is_err(),
            "a ticket in two places passed"
        );

        // The opponent holding one ticket more than everyone can count.
        let mut richer = good.clone();
        let head = usize::from(richer.tdeck_head);
        richer.tickets[1] |= 1 << richer.tdeck[head];
        richer.tdeck[head] = NO_TICKET;
        assert!(
            assert_consistent(&richer, &state, 0).is_err(),
            "an extra ticket passed"
        );

        // Publicly-known cards taken away from an opponent.
        let mut robbed = good.clone();
        if let Some(c) = (0..k).find(|&c| state.certain[k + c] > 0) {
            robbed.hand[k + c] -= 1;
            assert!(
                assert_consistent(&robbed, &state, 0).is_err(),
                "losing a publicly-known card passed"
            );
        }
    }
}
