//! What the trained guess at the other side's tickets (`ticket_to_ride/rl/ticket_net.py`) reads
//! of a [`Record`].
//!
//! Whole numbers from 0 to 255, all of them: the network is fitted on hundreds of thousands of
//! recorded positions, and as bytes they fit in memory. It brings them to one scale itself.

use crate::board::UNREACHABLE;
use crate::config::NOT_TRIGGERED;
use crate::graph::{all_pairs, crossing_costs};
use crate::record::Record;
use crate::state::State;

/// How many of the other side's claims are told one by one, the last one first. It seldom makes
/// more in a whole game.
const CLAIMS: usize = 20;

/// A detour of this many trains is as good as no way at all.
const FAR: u16 = 20;

const COUNTS: usize = 11;
const PER_TICKET: usize = 2;
const PER_CLAIM: usize = 5;

/// What `record` says about the other side's tickets, one after another:
///
/// * the turn, my trains and its trains, its known and its blind cards, the tickets it holds, how
///   many it kept at the opening, whether the last round has begun, how often it has drawn
///   tickets since, on which turn last, and how many it kept then;
/// * for every ticket, the trains it would still cost the other side, and whether its cities are
///   connected;
/// * for each of its last [`CLAIMS`] claims, the length, the turn, what it paid (coloured cards,
///   locomotives), and how many tickets it held;
/// * for each of those claims and every ticket, how long a detour this ticket's way would have
///   made through the claim ([`FAR`] at most);
/// * for each of those claims and every ticket, what the ticket cost before it.
pub fn features(record: &Record) -> Vec<u8> {
    let (now, seat, other) = (&record.now, record.seat, 1 - record.seat);
    let (board, space) = (now.board, now.space);
    let n = board.n_tickets;
    let mut out = vec![0; COUNTS + n * PER_TICKET + CLAIMS * (PER_CLAIM + 2 * n)];
    let (counts, rest) = out.split_at_mut(COUNTS);
    let (tickets, rest) = rest.split_at_mut(n * PER_TICKET);
    let (claims, rest) = rest.split_at_mut(CLAIMS * PER_CLAIM);
    let (detours, costs) = rest.split_at_mut(CLAIMS * n);

    let turn = |state: &State| state.turn.min(255) as u8;
    // How many tickets the other side holds in `state`: those that are nowhere else.
    let holds = |state: &State| {
        let elsewhere = u32::from(state.tdeck_len) + u32::from(state.offer_len);
        n as u32 - state.tickets[seat].count_ones() - elsewhere
    };
    // The trains every two cities still cost the other side in `state`.
    let apart = |state: &State| {
        let doubles_locked = state.rules.doubles_locked;
        let cost = crossing_costs(board, &state.seg_owner, other as u8, doubles_locked);
        all_pairs(board, &cost)
    };
    let ends = |t: usize| {
        let (a, b) = (board.ticket_a[t], board.ticket_b[t]);
        (usize::from(a), usize::from(b))
    };

    let dist = apart(now);
    for (t, slot) in tickets.chunks_exact_mut(PER_TICKET).enumerate() {
        let (a, b) = ends(t);
        slot[0] = dist[a][b].min(2 * FAR) as u8;
        slot[1] = u8::from(dist[a][b] == 0);
    }

    // What it did since the opening, the last first.
    let mut claim = 0;
    let (mut choices, mut chose, mut kept) = (0, 0, 0);
    let mut after = now;
    for decision in record.past.iter().rev() {
        let before = &decision.before;
        if let (Some(action), Some((_, coloured, locomotives))) = (decision.action, decision.paid)
            && claim < CLAIMS
        {
            let s = usize::from(space.decode_claim(action).0);
            let length = u16::from(board.seg_len[s]);
            claims[claim * PER_CLAIM..][..PER_CLAIM].copy_from_slice(&[
                length as u8,
                turn(before),
                coloured,
                locomotives,
                holds(before) as u8,
            ]);
            let dist = apart(before);
            let (u, v) = (usize::from(board.seg_a[s]), usize::from(board.seg_b[s]));
            for t in 0..n {
                let (a, b) = ends(t);
                let cost = dist[a][b];
                let through = (dist[a][u] + dist[v][b]).min(dist[a][v] + dist[u][b]) + length;
                let detour = if cost < UNREACHABLE {
                    through - cost
                } else {
                    FAR
                };
                detours[claim * n + t] = detour.min(FAR) as u8;
                costs[claim * n + t] = cost.min(2 * FAR) as u8;
            }
            claim += 1;
        }
        if decision.action.is_none() {
            if choices == 0 {
                (chose, kept) = (turn(before), holds(after) - holds(before));
            }
            choices += 1;
        }
        after = before;
    }
    counts.copy_from_slice(&[
        turn(now),
        now.trains[seat],
        now.trains[other],
        now.hand_size(other) as u8,
        now.unknown[other],
        record.held as u8,
        record.kept as u8,
        u8::from(now.final_left != NOT_TRIGGERED),
        choices,
        chose,
        kept as u8,
    ]);
    out
}
