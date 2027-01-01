//! What a claim would change, for the seat that makes it and for the others: the facts behind
//! the observation's `claims` block.
//!
//! The older blocks say what each of a seat's own tickets still costs, and leave the rest to the
//! network. Most of what a claim does is that rest: what it takes off those costs, and whether it
//! lies on a way that another side needs, and how far round that side would then have to go. Like
//! the costs themselves, this is exact graph work, which a network is bad at and an engine is
//! good at.
//!
//! Nothing hidden is read. The others' tickets are any that the seat does not hold itself, each
//! counted by how much shorter its way is by now than on an empty board.

use crate::board::{Board, MAX_SEGMENTS};
use crate::graph::{Distances, all_pairs, crossing_costs, detours};
use crate::state::State;

/// The others' tickets are counted this many times over: all of them, then those whose way has
/// become at least a quarter, a half and three quarters shorter than it is on an empty board. The
/// shorter it has become, the likelier it is that the owner of the track holds the ticket.
pub const LAID: usize = 4;

/// A way round that is longer than this counts as this long, and so does none at all.
const FAR: u16 = 6;

/// What claiming one segment would change. All zero if the seat cannot claim it any more.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Claim {
    /// It is free, and the seat has the trains and may: everything but the cards.
    pub open: bool,
    /// The trains that the seat's open tickets would then no longer need, ticket by ticket, added
    /// up. A ticket that no way leads to counts as needing all the trains of the game.
    pub saves: u16,
    /// The points of the tickets it would finish.
    pub finishes: u16,
    /// The points of the tickets that the seat still has the trains for, and then would not.
    pub gives_up: u16,
    /// Over the others' open tickets that they have the trains for, by how much is laid
    /// ([`LAID`]): the trains it takes to go round this segment, [`FAR`] at most, times the
    /// ticket's points.
    pub detour: [u16; LAID],
    /// And the points of those that they would then not have the trains for.
    pub cuts_off: [u16; LAID],
    /// How many of its two cities another side's track reaches.
    pub meets: u8,
    /// It would join two pieces of another side's track, and that side has the trains for it.
    pub joins: bool,
}

/// What losing a segment would do to one ticket, if another side holds it.
#[derive(Clone, Copy, Debug)]
struct Way {
    ticket: u8,
    segment: u8,
    /// How many of the [`LAID`] counts the ticket belongs to.
    counts: u8,
    detour: u16,
    /// The ticket's points if the way round takes more trains than its owner has, else 0.
    cuts_off: u16,
}

/// What follows from the track alone, for one seat: all of the work but for its own tickets.
#[derive(Clone, Debug)]
pub struct Track {
    /// What each segment, and the way between any two cities, costs the seat.
    cost: [u16; MAX_SEGMENTS],
    dist: Distances,
    ways: Vec<Way>,
    /// [`Claim::meets`] and [`Claim::joins`].
    others: [(u8, bool); MAX_SEGMENTS],
}

impl Track {
    /// # Panics
    /// If the board has more segments or tickets than a byte counts.
    pub fn of(state: &State, me: usize) -> Self {
        let board = state.board;
        let (owners, locked) = (
            &state.seg_owner[..board.n_segments],
            state.rules.doubles_locked,
        );
        let points = board.ticket_points[..board.n_tickets].iter();
        debug_assert!(
            points.map(|&p| usize::from(p)).sum::<usize>() * usize::from(FAR) * state.n_players()
                <= usize::from(u16::MAX),
            "the largest sum, of detours, stays in a u16"
        );
        let cost = crossing_costs(board, owners, me as u8, locked);
        let mut track = Self {
            dist: all_pairs(board, &cost),
            cost,
            ways: Vec::new(),
            others: [(0, false); MAX_SEGMENTS],
        };
        for seat in (0..state.n_players()).filter(|&seat| seat != me) {
            track.add(
                board,
                owners,
                locked,
                seat as u8,
                u16::from(state.trains[seat]),
            );
        }
        track
    }

    /// What `seat`, which has `trains` left, needs of the board.
    fn add(&mut self, board: &Board, owners: &[u8], locked: bool, seat: u8, trains: u16) {
        let cost = crossing_costs(board, owners, seat, locked);
        let dist = all_pairs(board, &cost);
        for ticket in 0..board.n_tickets {
            let (a, b) = (board.ticket_a[ticket], board.ticket_b[ticket]);
            let now = dist[usize::from(a)][usize::from(b)];
            if now == 0 || now > trains {
                continue;
            }
            let whole = board.dist[usize::from(a)][usize::from(b)];
            let laid = usize::from(whole.saturating_sub(now));
            let counts = 1
                + (1..LAID)
                    .filter(|k| laid * LAID >= usize::from(whole) * k)
                    .count();
            let points = u16::from(board.ticket_points[ticket]);
            detours(board, &cost, &dist, (a, b), locked, |segment, extra| {
                self.ways.push(Way {
                    ticket: u8::try_from(ticket).expect("a board has few tickets"),
                    segment: u8::try_from(segment).expect("a board has few segments"),
                    counts: counts as u8,
                    detour: extra.min(FAR) * points,
                    cuts_off: if now + extra > trains { points } else { 0 },
                });
            });
        }
        let mut reached = 0u64;
        for (segment, _) in owners.iter().enumerate().filter(|&(_, &o)| o == seat) {
            reached |= 1 << board.seg_a[segment] | 1 << board.seg_b[segment];
        }
        for (segment, (meets, joins)) in self.others.iter_mut().enumerate().take(owners.len()) {
            let (u, v) = (board.seg_a[segment], board.seg_b[segment]);
            let both = (reached >> u & 1) + (reached >> v & 1);
            *meets = (*meets).max(both as u8);
            *joins |= both == 2
                && dist[usize::from(u)][usize::from(v)] > 0
                && u16::from(board.seg_len[segment]) <= trains;
        }
    }

    /// [`Claim`] for every segment, as a seat with these `tickets` (bit `t` for ticket `t`) and
    /// this many `trains` left sees them.
    pub fn claims(&self, board: &Board, tickets: u32, trains: u16) -> [Claim; MAX_SEGMENTS] {
        let mut out = [Claim::default(); MAX_SEGMENTS];
        let supply = u16::from(board.raw.trains_per_player);
        let held = |ticket: usize| tickets >> ticket & 1 == 1;
        for (segment, claim) in out.iter_mut().enumerate().take(board.n_segments) {
            let length = self.cost[segment];
            if length == 0 || length > trains {
                continue;
            }
            let (u, v) = (
                usize::from(board.seg_a[segment]),
                usize::from(board.seg_b[segment]),
            );
            claim.open = true;
            (claim.meets, claim.joins) = self.others[segment];
            for ticket in (0..board.n_tickets).filter(|&ticket| held(ticket)) {
                let from_a = &self.dist[usize::from(board.ticket_a[ticket])];
                let b = usize::from(board.ticket_b[ticket]);
                let now = from_a[b];
                if now == 0 {
                    continue;
                }
                let to_b = &self.dist[b];
                let then = now.min(from_a[u] + to_b[v]).min(from_a[v] + to_b[u]);
                let points = u16::from(board.ticket_points[ticket]);
                claim.saves += now.min(supply) - then.min(supply);
                if then == 0 {
                    claim.finishes += points;
                } else if now <= trains && then + length > trains {
                    claim.gives_up += points;
                }
            }
        }
        for way in &self.ways {
            let claim = &mut out[usize::from(way.segment)];
            if claim.open && !held(usize::from(way.ticket)) {
                for laid in 0..usize::from(way.counts) {
                    claim.detour[laid] += way.detour;
                    claim.cuts_off[laid] += way.cuts_off;
                }
            }
        }
        out
    }
}
