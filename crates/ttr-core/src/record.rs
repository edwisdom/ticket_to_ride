//! What one seat has seen of a two-player game: all that a guess at the other side's tickets
//! may read.
//!
//! A guess that reads something its seat cannot see looks strong, not broken, so it is never
//! handed a [`State`] with anything real in it. It gets a [`Record`]. [`Record::new`] plays the
//! game again from its deck and its moves, which is the one place that touches what is hidden,
//! and keeps of every position only what [`blank`] leaves.
//!
//! **Hidden from a seat:** the cards the other side drew blind, until it pays with them; its
//! tickets; what it was offered and which of it it kept (so its KEEP ids too); the order of both
//! decks; the seed and the stream of reshuffles.
//!
//! **Seen by it:** every claim and what was paid; every card taken from the display; that a card
//! was drawn blind; how many tickets were offered and kept; its own cards, tickets and offers.
//! The last tells it more than the position does: a ticket it handed back lies at the bottom of
//! the deck, and the other side cannot hold it until the deck has come round to it
//! ([`Record::possible`]).
//!
//! `a_record_is_the_same_whatever_was_hidden` plays games again with other hidden cards and
//! tickets and holds the record to this.

use crate::board::{MAX_DECK, MAX_TICKETS};
use crate::config::{NO_TICKET, PHASE_INITIAL_TICKETS};
use crate::resample::unseen_tickets;
use crate::rng::Pcg32;
use crate::state::{Game, IllegalAction, State};

/// What `seat` has seen of a two-player game. Every [`State`] in it is [`blank`]ed.
#[derive(Clone, Debug)]
pub struct Record {
    pub seat: usize,
    /// The position now.
    pub now: State,
    /// How many tickets the other side holds.
    pub held: u32,
    /// The tickets it may hold, one bit each.
    pub possible: u32,
    /// The other side's opening choice of tickets, before it chose.
    pub opening: State,
    /// The tickets it may have been choosing from, one bit each.
    pub offered: u32,
    /// How many it kept.
    pub kept: u32,
    /// Its decisions since, oldest first.
    pub past: Vec<Decision>,
}

/// One decision of the other side.
#[derive(Clone, Debug)]
pub struct Decision {
    /// The position it decided in.
    pub before: State,
    /// What it did. `None` for a KEEP: the id says which of its offer it kept.
    pub action: Option<u16>,
    /// What a claim was paid with: the card type, how many of it, and how many locomotives.
    pub paid: Option<(u8, u8, u8)>,
}

impl Record {
    /// What `seat` has seen of the game `state` is a position of.
    ///
    /// # Errors
    /// For a game of more than two, and for a position its seed and history do not lead to: one
    /// whose game keeps no history, or a redeal.
    pub fn new(game: &Game, state: &State, seat: usize) -> Result<Self, String> {
        if state.n_players() != 2 {
            return Err("a record is of a two-player game".into());
        }
        let (record, end) = Self::replay(game.new_initial_state(state.seed), &state.history, seat)
            .map_err(|e| format!("this position's history is not its game's: {e}"))?;
        if end.state_hash() != state.state_hash() {
            return Err(
                "this position's seed and history do not lead to it: its game keeps no history, \
                 or it was dealt again"
                    .into(),
            );
        }
        Ok(record)
    }

    /// Play `history` from `start`, keeping what `seat` sees of it; and where that leads.
    fn replay(start: State, history: &[u16], seat: usize) -> Result<(Self, State), IllegalAction> {
        let other = 1 - seat;
        let every = ((1u64 << start.board.n_tickets) - 1) as u32;
        let mut state = start;
        let mut opening = blank(&state, seat);
        let mut offered = every;
        let mut kept = 0;
        let mut past = Vec::new();
        // The tickets `seat` handed back, each with how many lie above it in the ticket deck.
        let mut buried: Vec<(u8, u8)> = Vec::new();

        for &action in history {
            let before = state.clone();
            state.step(action)?;

            let keeps = before.offer_len > 0;
            let returned = if keeps {
                before.offer_len - state.space.decode_keep(action).count_ones() as u8
            } else {
                0
            };
            let mine = usize::from(before.cur) == seat;
            if mine && keeps {
                let mask = state.space.decode_keep(action);
                let back = (0..before.offer_len).filter(|i| mask >> i & 1 == 0);
                let above = before.tdeck_len..;
                buried.extend(back.map(|i| before.offer[usize::from(i)]).zip(above));
            }
            // Whoever they went to, tickets leave the deck from the top.
            let dealt = before.tdeck_len + returned - state.tdeck_len;
            buried.retain_mut(|(_, above)| {
                let stays = *above >= dealt;
                *above = above.saturating_sub(dealt);
                stays
            });

            let opens = before.phase == PHASE_INITIAL_TICKETS;
            if mine && opens {
                offered &= !tickets_in(&before.offer);
            } else if opens {
                kept = state.tickets[other].count_ones();
                opening = blank(&before, seat);
            } else if !mine {
                past.push(Decision {
                    action: (!keeps).then_some(action),
                    paid: state.space.is_claim(action).then(|| paid(&before, action)),
                    before: blank(&before, seat),
                });
            }
        }

        let below = buried.iter().fold(0, |mask, (t, _)| mask | 1 << t);
        let record = Self {
            seat,
            now: blank(&state, seat),
            held: state.tickets[other].count_ones(),
            possible: tickets_in(&unseen_tickets(&state, seat)) & !below,
            opening,
            offered,
            kept,
            past,
        };
        Ok((record, state))
    }
}

/// The tickets an offer shows, one bit each.
fn tickets_in(offer: &[u8]) -> u32 {
    let shown = offer.iter().filter(|&&t| t != NO_TICKET);
    shown.fold(0, |mask, t| mask | 1 << t)
}

/// What claim `action` is paid with in `before`: the card type, how many, and how many
/// locomotives. An all-locomotive claim names the locomotive and counts none of it as coloured.
fn paid(before: &State, action: u16) -> (u8, u8, u8) {
    let (segment, pay) = before.space.decode_claim(action);
    let length = before.board.seg_len[usize::from(segment)];
    let (coloured, locomotives) = before
        .payment_for(usize::from(segment), length, pay as u8)
        .expect("the claim was made");
    (pay as u8, coloured, locomotives)
}

/// `state` with nothing in it that `seat` cannot see. The other side is left the cards it is
/// known to hold and no tickets; both decks keep only their length.
fn blank(state: &State, seat: usize) -> State {
    let other = 1 - seat;
    let k = state.board.n_card_types;
    let mut seen = state.clone();
    let theirs = other * k..(other + 1) * k;
    seen.hand[theirs.clone()].copy_from_slice(&state.certain[theirs]);
    seen.tickets[other] = 0;
    if usize::from(state.cur) != seat {
        seen.offer = [NO_TICKET; 3];
    }
    seen.deck = [0; MAX_DECK];
    seen.tdeck = [NO_TICKET; MAX_TICKETS];
    seen.rng = Pcg32::new(0, 1);
    seen.seed = 0;
    seen.history = Vec::new();
    seen
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::BTreeSet;

    use rayon::prelude::*;

    use super::*;
    use crate::config::RuleConfig;
    use crate::heuristic::{Heuristic, HeuristicParams, Tier};
    use crate::resample::resample_from_infoset;
    use crate::rng::{Part, stream};

    /// Two-player games to test on, `each` of every kind: the game, who plays it and its seed.
    /// H0 plays at random, for so long that both decks come round.
    pub(crate) fn games(each: u64) -> Vec<(Game, [Tier; 2], u64)> {
        let mut games = Vec::new();
        for (map, tiers) in [
            ("usa", [Tier::H0, Tier::H0]),
            ("usa", [Tier::H3, Tier::H5]),
            ("usa", [Tier::H6, Tier::H6]),
            ("mini", [Tier::H0, Tier::H0]),
            ("mini", [Tier::H5, Tier::H3]),
        ] {
            let game = Game::new(RuleConfig::new(map, 2).unwrap()).unwrap();
            games.extend((0..each).map(|seed| (game.clone(), tiers, seed)));
        }
        games
    }

    /// Every position of a game between two tiers, from the first to the last. Now and then they
    /// do what tiers seldom do: keep all three of the tickets they open with, and draw more.
    pub(crate) fn play(game: &Game, tiers: [Tier; 2], seed: u64) -> Vec<State> {
        let mut rng = stream(seed, &[Part::Str("record-tests")]);
        let mut players = tiers.map(|tier| Heuristic::new(tier, HeuristicParams::default(), 0));
        for (seat, player) in players.iter_mut().enumerate() {
            player.begin_game(seat, seed);
        }
        let unasked = [(game.space.keep(0b111), 3), (game.space.draw_tickets, 30)];
        let mut positions = vec![game.new_initial_state(seed)];
        while let Some(state) = positions.last().filter(|state| !state.is_terminal()) {
            let mut state = state.clone();
            let legal = state.legal_actions();
            let unasked = unasked
                .iter()
                .find(|&&(action, odds)| legal.contains(&action) && rng.below(odds) == 0);
            let action = match unasked {
                Some(&(action, _)) => action,
                None => players[usize::from(state.cur)].act(&mut state),
            };
            state.step(action).unwrap();
            positions.push(state);
        }
        positions
    }

    /// The ticket deck, the next one first.
    fn ticket_deck(state: &State) -> Vec<u8> {
        let (head, n) = (usize::from(state.tdeck_head), state.board.n_tickets);
        (0..usize::from(state.tdeck_len))
            .map(|i| state.tdeck[(head + i) % n])
            .collect()
    }

    /// How many cards of each type each seat has fewer of in `after`: what a claim was paid with.
    fn spent(before: &State, after: &State) -> Vec<u8> {
        let hands = before.hand.iter().zip(&after.hand);
        hands.map(|(b, a)| b.saturating_sub(*a)).collect()
    }

    /// Whether `me` sees the same in both positions of a two-player game. Written out from the
    /// rules, not with [`blank`]. `State` is taken apart without `..`, so a new field does not
    /// compile here until someone has decided who sees it.
    fn look_the_same(one: &State, two: &State, me: usize) -> bool {
        let State {
            // On the table, or counted by everyone.
            seg_owner,
            trains,
            score,
            faceup,
            discard,
            certain,
            unknown,
            deck_len,
            deck_pos,
            tdeck_len,
            offer_len,
            phase,
            cur,
            draws_left,
            final_left,
            pass_streak,
            turn,
            // One's own. Of the other side's, only how many.
            hand,
            tickets,
            offer,
            // Hidden. The history has the other side's KEEP ids.
            deck: _,
            tdeck: _,
            rng: _,
            seed: _,
            history: _,
            // Fixed for the game, or derived from the rest.
            board,
            space: _,
            rules: _,
            discard_total: _,
            flush_capped: _,
            dsu: _,
            tdeck_head: _,
            board_version: _,
        } = one;
        let k = board.n_card_types;
        let mine = me * k..(me + 1) * k;
        (seg_owner, trains, score) == (&two.seg_owner, &two.trains, &two.score)
            && (faceup, discard) == (&two.faceup, &two.discard)
            && (certain, unknown) == (&two.certain, &two.unknown)
            && (deck_len, deck_pos) == (&two.deck_len, &two.deck_pos)
            && (tdeck_len, offer_len) == (&two.tdeck_len, &two.offer_len)
            && (phase, cur, turn) == (&two.phase, &two.cur, &two.turn)
            && (draws_left, final_left) == (&two.draws_left, &two.final_left)
            && *pass_streak == two.pass_streak
            && hand[mine.clone()] == two.hand[mine]
            && tickets[me] == two.tickets[me]
            && tickets.map(u32::count_ones) == two.tickets.map(u32::count_ones)
            && (usize::from(*cur) != me || *offer == two.offer)
    }

    /// A game as it was dealt and played.
    #[derive(Clone)]
    struct Deal {
        seed: u64,
        deck: Vec<u8>,
        tickets: Vec<u8>,
        reshuffles: Pcg32,
        moves: Vec<u16>,
    }

    impl Deal {
        /// The deal behind these positions. The first one still has the cards that were dealt,
        /// and only the first offer has left its ticket deck.
        fn of(positions: &[State]) -> Self {
            let start = &positions[0];
            Self {
                seed: start.seed,
                deck: start.deck[..start.deck_len.into()].to_vec(),
                tickets: [start.offer.to_vec(), ticket_deck(start)].concat(),
                reshuffles: start.rng,
                moves: positions[positions.len() - 1].history.clone(),
            }
        }

        fn start(&self, game: &Game) -> State {
            State {
                seed: self.seed,
                ..State::deal(game, &self.deck, &self.tickets, self.reshuffles)
            }
        }

        /// Its positions, if every move is legal and `me` cannot tell any of them from those of
        /// `real`.
        fn passes_for(&self, game: &Game, real: &[State], me: usize) -> Option<Vec<State>> {
            let mut positions = vec![self.start(game)];
            for i in 0..real.len() {
                if !look_the_same(&real[i], &positions[i], me) {
                    return None;
                }
                if let Some(&action) = self.moves.get(i) {
                    let mut next = positions[i].clone();
                    next.step(action).ok()?;
                    let paid = game
                        .space
                        .is_claim(action)
                        .then(|| spent(&positions[i], &next));
                    if paid.is_some_and(|paid| paid != spent(&real[i], &real[i + 1])) {
                        return None;
                    }
                    positions.push(next);
                }
            }
            Some(positions)
        }
    }

    /// A game that `me` cannot tell from this one, as far from it as a few thousand small changes
    /// get: hidden cards and tickets change places, the other side keeps other tickets, and the
    /// discard comes back in another order.
    fn twin(game: &Game, real: &[State], me: usize, rng: &mut Pcg32) -> (Deal, Vec<State>) {
        let mut twin = Deal::of(real);
        let start = twin.start(game);
        assert_eq!(start.state_hash(), real[0].state_hash(), "not this deal");
        twin.seed += 1;
        let choices: Vec<usize> = (0..twin.moves.len())
            .filter(|&i| usize::from(real[i].cur) != me && real[i].offer_len > 0)
            .collect();
        let mut positions = Vec::new();
        for change in 0..3000 {
            let mut next = twin.clone();
            let mut below = |n: usize| rng.below(n as u32) as usize;
            match change % 4 {
                0 | 1 => {
                    let n = next.deck.len();
                    next.deck.swap(below(n), below(n));
                }
                2 => {
                    let n = next.tickets.len();
                    next.tickets.swap(below(n), below(n));
                }
                _ if change < 600 => {
                    next.reshuffles = Pcg32::seeded(change, below(1 << 30) as u64);
                }
                _ => {
                    let i = choices[below(choices.len())];
                    let mask = 1 + below((1 << real[i].offer_len) - 1) as u16;
                    let kept = game.space.decode_keep(next.moves[i]);
                    if mask.count_ones() == kept.count_ones() {
                        next.moves[i] = game.space.keep(mask);
                    }
                }
            }
            if let Some(looks_alike) = next.passes_for(game, real, me) {
                (twin, positions) = (next, looks_alike);
            }
        }
        (twin, positions)
    }

    /// What `me` cannot see of a game, by name.
    fn hidden_from(me: usize, positions: &[State]) -> Vec<(&'static str, Vec<u8>)> {
        let (first, last) = (&positions[0], &positions[positions.len() - 1]);
        let them = 1 - me;
        let k = first.board.n_card_types;
        let theirs = them * k..(them + 1) * k;
        let hand = usize::from(first.rules.initial_hand);
        let mut blind = first.deck[them * hand..(them + 1) * hand].to_vec();
        for two in positions.windows(2) {
            if two[1].unknown[them] > two[0].unknown[them] {
                let more = theirs.clone().find(|&c| two[1].hand[c] > two[0].hand[c]);
                blind.push(more.unwrap() as u8);
            }
        }
        let choosing = positions.iter().filter(|s| usize::from(s.cur) == them);
        let offers = choosing.filter(|s| s.offer_len > 0).flat_map(|s| s.offer);
        vec![
            ("cards drawn blind", blind),
            ("tickets held", last.tickets_of(them)),
            ("offers", offers.collect()),
            (
                "the deck",
                last.deck[last.deck_pos.into()..last.deck_len.into()].to_vec(),
            ),
            ("the ticket deck", ticket_deck(last)),
            (
                "which tickets were kept",
                last.history.iter().flat_map(|a| a.to_le_bytes()).collect(),
            ),
            ("the next reshuffle", last.rng.state.to_le_bytes().to_vec()),
            ("the seed", last.seed.to_le_bytes().to_vec()),
        ]
    }

    /// All there is in a record, a line for each state in it.
    fn written_out(record: &Record) -> Vec<String> {
        let Record {
            seat,
            now,
            held,
            possible,
            opening,
            offered,
            kept,
            past,
        } = record;
        let counts = format!("{seat} {held} {possible} {offered} {kept} {}", past.len());
        let mut lines = vec![counts, whole(now), whole(opening)];
        for Decision {
            before,
            action,
            paid,
        } in past
        {
            lines.push(format!("{action:?} {paid:?} {}", whole(before)));
        }
        lines
    }

    /// All there is in a state, what its hash leaves out included.
    fn whole(state: &State) -> String {
        let State {
            board,
            space,
            rules,
            seed,
            seg_owner,
            hand,
            trains,
            score,
            tickets,
            deck,
            deck_len,
            deck_pos,
            discard,
            discard_total,
            faceup,
            flush_capped,
            certain,
            unknown,
            dsu,
            tdeck,
            tdeck_head,
            tdeck_len,
            offer,
            offer_len,
            phase,
            cur,
            draws_left,
            final_left,
            pass_streak,
            turn,
            board_version,
            rng,
            history,
        } = state;
        format!(
            "{board:?} {space:?} {rules:?} seed {seed} owners {seg_owner:?} hands {hand:?} \
             trains {trains:?} scores {score:?} tickets {tickets:?} deck {deck:?} {deck_len} \
             {deck_pos} discard {discard:?} {discard_total} display {faceup:?} {flush_capped} \
             certain {certain:?} unknown {unknown:?} networks {dsu:?} ticket deck {tdeck:?} \
             {tdeck_head} {tdeck_len} offer {offer:?} {offer_len} phase {phase} seat {cur} \
             {draws_left} {final_left} {pass_streak} turn {turn} {board_version} {rng:?} \
             history {history:?}"
        )
    }

    #[test]
    fn a_record_is_the_same_whatever_was_hidden() {
        let games = games(8).into_par_iter();
        let both = games.flat_map_iter(|(game, tiers, seed)| {
            let real = play(&game, tiers, seed);
            [0, 1].map(|me| (game.clone(), seed, real.clone(), me))
        });
        let found: Vec<(usize, usize, BTreeSet<&str>)> = both
            .map(|(game, seed, mut real, me)| {
                let mut rng = stream(seed, &[Part::Str("hidden"), Part::Int(me as u64)]);
                // Half the games end soon after the cards were shuffled again. Later, too much of
                // the new deck has been seen for another shuffle to have given the same.
                let mut shuffled = real.windows(2).map(|two| two[1].deck_pos < two[0].deck_pos);
                let shuffled = shuffled.position(|again| again);
                if let Some(i) = shuffled.filter(|_| seed % 2 == 0) {
                    real.truncate(i + 2 + rng.below(3) as usize);
                }
                let (twin, other) = twin(&game, &real, me, &mut rng);

                let record = |start: State, moves: &[u16]| {
                    let (record, _) = Record::replay(start, moves, me).unwrap();
                    record
                };
                // At the end, and whenever the other side is choosing tickets: there is more to
                // hide then.
                let choosing = |s: &State| usize::from(s.cur) != me && s.offer_len > 0;
                let moves = &real[real.len() - 1].history;
                let looks = (0..real.len()).filter(|&i| i == moves.len() || choosing(&real[i]));
                for i in looks {
                    let one = written_out(&record(real[0].clone(), &moves[..i]));
                    let two = written_out(&record(twin.start(&game), &twin.moves[..i]));
                    assert_eq!(one.len(), two.len());
                    for (one, two) in one.iter().zip(&two) {
                        let map = game.board.name;
                        assert_eq!(one, two, "{map} seed {seed}: seat {me} is told a secret");
                    }
                }

                // Guard the guard: what `me` cannot see must really have changed, and the games
                // must have in them what makes a record hard.
                let hidden = hidden_from(me, &real);
                let changed = hidden_from(me, &other);
                let blind = hidden[0].1.iter().zip(&changed[0].1);
                let blind_changed = blind.filter(|(one, two)| one != two).count();
                let changed = hidden.iter().zip(&changed);
                let changed = changed.filter_map(|(one, two)| (one != two).then_some(one.0));
                let last = record(real[0].clone(), moves);
                let round = |two: &[State]| two[1].tdeck_head < two[0].tdeck_head;
                let rare = [
                    ("(all three kept)", last.kept == 3),
                    (
                        "(tickets drawn later)",
                        last.past.iter().any(|d| d.action.is_none()),
                    ),
                    ("(the ticket deck come round)", real.windows(2).any(round)),
                    ("(cards shuffled again)", shuffled.is_some()),
                    (
                        "(and otherwise)",
                        shuffled.is_some() && real[0].rng != other[0].rng,
                    ),
                ];
                let rare = rare.iter().filter_map(|(what, met)| met.then_some(*what));
                (
                    hidden[0].1.len(),
                    blind_changed,
                    changed.chain(rare).collect(),
                )
            })
            .collect();
        let blind: usize = found.iter().map(|(blind, _, _)| blind).sum();
        let changed: usize = found.iter().map(|(_, changed, _)| changed).sum();
        assert!(
            2 * changed > blind,
            "only {changed} of {blind} blind cards changed"
        );
        let met: BTreeSet<&str> = found.into_iter().flat_map(|(_, _, met)| met).collect();
        assert_eq!(met.len(), 13, "only {met:?}");
    }

    #[test]
    fn a_record_has_all_that_its_seat_saw() {
        games(4).into_par_iter().for_each(|(game, tiers, seed)| {
            let real = play(&game, tiers, seed);
            let moves = &real[real.len() - 1].history;
            for me in [0, 1] {
                let them = 1 - me;
                let (record, end) = Record::replay(real[0].clone(), moves, me).unwrap();
                assert_eq!(end.state_hash(), real[real.len() - 1].state_hash());
                // The other side's tickets are counted, not held, in a record.
                let shows = |blanked: &State, real: &State| {
                    let mut blanked = blanked.clone();
                    assert_eq!(blanked.tickets[them], 0);
                    blanked.tickets[them] = real.tickets[them];
                    look_the_same(real, &blanked, me)
                };
                assert!(shows(&record.now, &end));
                assert_eq!(record.held, end.tickets[them].count_ones());

                let mut decisions = (0..moves.len()).filter(|&i| usize::from(real[i].cur) == them);
                let opening = decisions.next().unwrap();
                assert!(shows(&record.opening, &real[opening]));
                assert_eq!(record.kept, real[opening + 1].tickets[them].count_ones());
                let mut past = record.past.iter();
                for (i, decision) in decisions.by_ref().zip(past.by_ref()) {
                    assert!(shows(&decision.before, &real[i]));
                    let choice = real[i].offer_len > 0;
                    assert_eq!(decision.action, (!choice).then_some(moves[i]));
                    let paid = decision.paid.map(|(pay, coloured, locomotives)| {
                        let mut paid = vec![0; real[i].hand.len()];
                        let theirs = them * game.board.n_card_types;
                        paid[theirs + usize::from(pay)] += coloured;
                        paid[theirs + usize::from(game.board.locomotive)] += locomotives;
                        paid
                    });
                    let claim = game.space.is_claim(moves[i]);
                    assert_eq!(paid, claim.then(|| spent(&real[i], &real[i + 1])));
                }
                assert!(decisions.next().is_none() && past.next().is_none());
            }
        });
    }

    #[test]
    fn a_ticket_is_impossible_for_as_long_as_its_place_is_known() {
        let met: BTreeSet<&str> = games(4)
            .into_par_iter()
            .flat_map_iter(|(game, tiers, seed)| {
                let real = play(&game, tiers, seed);
                let moves = &real[real.len() - 1].history;
                let every: BTreeSet<u8> = (0..game.board.n_tickets as u8).collect();
                let mut met = BTreeSet::new();
                for me in [0, 1] {
                    let them = 1 - me;
                    // The tickets that `me` put into the deck and that have not left it since:
                    // looked up in the real deck, where a record can only count.
                    let mut buried = BTreeSet::new();
                    let mut offers = Vec::new();
                    for (i, state) in real.iter().enumerate() {
                        let deck = ticket_deck(state);
                        let before = &real[i.saturating_sub(1)];
                        let dug_up: Vec<u8> = buried
                            .iter()
                            .copied()
                            .filter(|t| !deck.contains(t))
                            .collect();
                        buried.retain(|t| deck.contains(t));
                        if usize::from(before.cur) == me {
                            buried.extend(before.offer.iter().filter(|t| deck.contains(t)));
                        }
                        let choosing = usize::from(state.cur) == me;
                        let mut elsewhere = buried.clone();
                        elsewhere.extend(state.tickets_of(me));
                        elsewhere.extend(state.offer.iter().filter(|_| choosing));

                        let (record, _) = Record::replay(real[0].clone(), &moves[..i], me).unwrap();
                        let possible = |t: &u8| record.possible >> t & 1 == 1;
                        let what = format!("{} seed {seed} move {i} seat {me}", game.board.name);
                        assert!(
                            every.iter().all(|t| possible(t) != elsewhere.contains(t)),
                            "{what}: {:b}, known elsewhere {elsewhere:?}",
                            record.possible
                        );
                        assert!(state.tickets_of(them).iter().all(possible), "{what}");

                        // Two offers from one deck share no ticket. Seat `me` chooses from its
                        // own in move `me`, and a record leaves it out from then on.
                        offers.extend((state.offer_len > 0).then_some((state.cur, state.offer)));
                        let opening = |seat: usize| {
                            let of = offers.iter().find(|(cur, _)| usize::from(*cur) == seat);
                            of.map_or(0, |(_, offer)| tickets_in(offer))
                        };
                        let mine = if i > me { opening(me) } else { 0 };
                        let all = tickets_in(&every.iter().copied().collect::<Vec<_>>());
                        assert_eq!(record.offered, all & !mine, "{what}");
                        assert_eq!(opening(them) & !record.offered, 0, "{what}");

                        for t in dug_up {
                            if state.tickets[them] >> t & 1 == 1 || state.offer.contains(&t) {
                                met.insert(if choosing { "back to me" } else { "to them" });
                            }
                        }
                    }
                }
                met
            })
            .collect();
        assert_eq!(met.len(), 2, "tickets put back only came {met:?}");
    }

    #[test]
    fn a_record_refuses_what_its_moves_do_not_lead_to() {
        let config = |n_players, track_history| RuleConfig {
            n_players,
            track_history,
            ..RuleConfig::default()
        };
        let game = |n, track| Game::new(config(n, track)).unwrap();
        let (two, untracked, three) = (game(2, true), game(2, false), game(3, true));
        let (mut real, mut forgetful) = (two.new_initial_state(4), untracked.new_initial_state(4));
        let mut rng = stream(4, &[Part::Str("refuse")]);
        for _ in 0..60 {
            for me in [0, 1] {
                assert!(Record::new(&two, &real, me).is_ok());
                // What is played without a history can be looked at with the history of the
                // same game: the moves are all that matters.
                assert!(Record::new(&untracked, &real, me).is_ok());
                let redeal = resample_from_infoset(&real, me, None, &mut rng);
                assert!(Record::new(&two, &redeal, me).is_err(), "a redeal");
                let start = real.history.is_empty();
                assert_eq!(
                    Record::new(&two, &forgetful, me).is_ok(),
                    start,
                    "no history"
                );
            }
            let action = real.sample_legal(&mut rng).unwrap();
            real.step(action).unwrap();
            forgetful.step(action).unwrap();
        }
        assert!(Record::new(&three, &three.new_initial_state(4), 0).is_err());
    }
}
