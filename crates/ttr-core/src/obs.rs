//! The observation encoder.
//!
//! Layout comes entirely from [`crate::obs_spec`], the declarative feature table, so the
//! encoder decides only the *value* written into a slot, never where it goes (PLAN.md
//! §8.2).
//!
//! **Arithmetic: computed in `f64`, narrowed on store.** The buffer is `f32`; every
//! intermediate is an integer or an `f64`, and each feature is narrowed once -- what the
//! golden corpus's observation digests were recorded under. Dividing
//! directly in `f32` happens to agree over every divisor used today --
//! `double_rounding_does_not_bite_over_the_ranges_used` checks that rather than assuming it
//! -- but it agrees by luck of the ranges, and a new feature with a different divisor could
//! double-round differently in one slot.
//!
//! **Cost.** Nearly all of an observation is graph work that depends only on the board and
//! the observing seat's tickets ([`Derived`]): the all-pairs table, the Steiner DP,
//! fragility's searches, every seat's longest trail. [`encode_cached`] keeps it per seat
//! in an [`EncoderCache`] and skips it whenever a step changed neither -- card draws, about
//! half of all steps. [`encode`] recomputes everything; the two write identical buffers.
//! The last block, `claims`, takes twice as much work as all the rest ([`crate::claims`]). A
//! buffer that ends before it does without, for networks that do not read it.

use crate::board::{
    Board, CityId, GRAY, MAX_CARD_TYPES, MAX_CITIES, MAX_PLAYERS, MAX_SEGMENTS, MAX_TICKETS,
    NO_SIBLING, SegmentId, UNREACHABLE,
};
use crate::claims::{Claim, LAID, Track};
use crate::config::{CLOSED, EMPTY_SLOT, FREE, NOT_TRIGGERED, PHASE_DRAW_SECOND};
use crate::graph::{
    Distances, all_pairs, crossing_costs, detours, longest_trail, steiner_cost_with,
};
pub use crate::obs_spec::spec_for;
use crate::obs_spec::{
    COST_BUCKETS, HAND_BUCKETS, OBS_VERSION, OPPONENT_SLOTS, ObsBlock, ObsSpec, TRAIN_BUCKETS,
};
use crate::state::State;

/// Score and gap-to-leader are normalized by this; the scale is a rough game maximum, not
/// a bound, so the feature may exceed 1.
const SCORE_SCALE: f64 = 100.0;

/// Turn index is clipped here before normalizing. The analytical 4P bound is ~335 turns,
/// but a typical game is well under 200 and the clip keeps the feature informative.
const TURN_CLIP: f64 = 200.0;

/// The number of `own_hand` thermometer levels: "at least one" through "at least six".
const HAND_THERMOMETER_LEVELS: usize = 6;

/// Scales of the `claims` block, which bring its sums near 1: trains saved over several tickets,
/// points of tickets, and trains times points.
const SAVED_SCALE: f64 = 5.0;
const CLAIM_POINTS_SCALE: f64 = 10.0;
const DETOUR_SCALE: f64 = 30.0;

pub fn observation_size(state: &State) -> usize {
    spec_for(state.board.name).size
}

/// How many floats each of `rows` observations of `map` gets of a buffer of `len`: all of them, or
/// those before the `claims`. `None` if it is the wrong size for either.
pub fn width(map: &str, rows: usize, len: usize) -> Option<usize> {
    let l = layout_for(map);
    [l.claims.offset, l.size]
        .into_iter()
        .find(|width| len == rows * width)
}

pub fn obs_version() -> u32 {
    OBS_VERSION
}

// ---------------------------------------------------------------------------
// Resolved layout
// ---------------------------------------------------------------------------

/// One block's geometry plus its field offsets, resolved by name **once** per board.
///
/// The spec is a table of names; looking a field up by name on every write would cost more
/// than the encoding. This resolves them at first use and caches per board.
#[derive(Clone, Copy)]
struct Blk {
    stride: usize,
    offset: usize,
}

impl Blk {
    #[inline]
    fn at(&self, entity: usize, field: usize) -> usize {
        self.offset + entity * self.stride + field
    }
}

fn block_of<'a>(spec: &'a ObsSpec, name: &str) -> &'a ObsBlock {
    spec.block(name)
        .unwrap_or_else(|| panic!("the spec has no block {name:?}"))
}

fn field_of(block: &ObsBlock, name: &str) -> usize {
    block
        .field(name)
        .unwrap_or_else(|| panic!("block {:?} has no field {name:?}", block.name))
        .offset
}

macro_rules! resolve {
    ($spec:expr, $block:literal, { $($field:ident : $fname:literal),* $(,)? }) => {{
        let b = block_of($spec, $block);
        (
            Blk { stride: b.stride, offset: b.offset },
            $( field_of(b, $fname), )*
        )
    }};
}

struct Layout {
    size: usize,
    seg_static: Blk,
    required_color: usize,
    seg_dyn: Blk,
    owner: usize,
    closed: usize,
    twin_locked: usize,
    can_afford_now: usize,
    cards_short: usize,
    on_my_steiner_tree: usize,
    extends_my_chain: usize,
    own_hand: Blk,
    counts: usize,
    hand_therm: [usize; HAND_THERMOMETER_LEVELS],
    tickets: Blk,
    held: usize,
    connected: usize,
    ticket_remaining_cost: usize,
    cost_thermometer: usize,
    is_dead: usize,
    points: usize,
    fragility: usize,
    steiner: Blk,
    steiner_remaining_cost: usize,
    cost_minus_trains: usize,
    exact: usize,
    faceup: Blk,
    card: usize,
    piles: Blk,
    deck_size: usize,
    discard_size: usize,
    ticket_deck_size: usize,
    discard_composition: usize,
    unseen: usize,
    opponents: Blk,
    present: usize,
    opp_trains: usize,
    trains_thermometer: usize,
    opp_score: usize,
    hand_size: usize,
    ticket_count: usize,
    blind_draws: usize,
    segments_claimed: usize,
    longest_chain: usize,
    certain: usize,
    max_possible: usize,
    clock: Blk,
    phase: usize,
    seats: usize,
    draws_left: usize,
    final_triggered: usize,
    final_countdown: usize,
    turn: usize,
    my_trains: usize,
    my_trains_thermometer: usize,
    my_score: usize,
    my_ticket_count: usize,
    score_rank: usize,
    gap_to_leader: usize,
    offer: Blk,
    offer_present: usize,
    offer_ticket: usize,
    offer_points: usize,
    offer_connected: usize,
    offer_is_dead: usize,
    offer_cost: usize,
    offer_cost_therm: usize,
    keep: Blk,
    keep_points: usize,
    keep_cost: usize,
    keep_slack: usize,
    public: Blk,
    my_longest_chain: usize,
    my_certain: usize,
    pass_streak: usize,
    turn_unclipped: usize,
    claims: Blk,
    open: usize,
    length: usize,
    claim_points: usize,
    saves: usize,
    finishes: usize,
    gives_up: usize,
    detour: usize,
    cuts_off: usize,
    meets: usize,
    joins: usize,
}

impl Layout {
    fn build(spec: &ObsSpec) -> Self {
        let (seg_static, required_color) =
            resolve!(spec, "segment_static", { required_color: "required_color" });
        let (
            seg_dyn,
            owner,
            closed,
            twin_locked,
            can_afford_now,
            cards_short,
            on_my_steiner_tree,
            extends_my_chain,
        ) = resolve!(spec, "segment_dynamic", {
            owner: "owner",
            closed: "closed",
            twin_locked: "twin_locked",
            can_afford_now: "can_afford_now",
            cards_short: "cards_short",
            on_my_steiner_tree: "on_my_steiner_tree",
            extends_my_chain: "extends_my_chain",
        });
        let hand_block = block_of(spec, "own_hand");
        let own_hand = Blk {
            stride: hand_block.stride,
            offset: hand_block.offset,
        };
        let counts = field_of(hand_block, "counts");
        let mut hand_therm = [0usize; HAND_THERMOMETER_LEVELS];
        for (level, slot) in hand_therm.iter_mut().enumerate() {
            // The spec names level 1 "thermometer" and the rest "thermometerN".
            *slot = if level == 0 {
                field_of(hand_block, "thermometer")
            } else {
                field_of(hand_block, &format!("thermometer{}", level + 1))
            };
        }
        let (
            tickets,
            held,
            connected,
            ticket_remaining_cost,
            cost_thermometer,
            is_dead,
            points,
            fragility,
        ) = resolve!(spec, "tickets", {
            held: "held",
            connected: "connected",
            ticket_remaining_cost: "remaining_cost",
            cost_thermometer: "cost_thermometer",
            is_dead: "is_dead",
            points: "points",
            fragility: "fragility",
        });
        let (steiner, steiner_remaining_cost, cost_minus_trains, exact) = resolve!(spec, "steiner", {
            steiner_remaining_cost: "remaining_cost",
            cost_minus_trains: "cost_minus_trains",
            exact: "exact",
        });
        let (faceup, card) = resolve!(spec, "faceup", { card: "card" });
        let (piles, deck_size, discard_size, ticket_deck_size, discard_composition, unseen) = resolve!(spec, "piles", {
            deck_size: "deck_size",
            discard_size: "discard_size",
            ticket_deck_size: "ticket_deck_size",
            discard_composition: "discard_composition",
            unseen: "unseen",
        });
        let (
            opponents,
            present,
            opp_trains,
            trains_thermometer,
            opp_score,
            hand_size,
            ticket_count,
            blind_draws,
            segments_claimed,
            longest_chain,
            certain,
            max_possible,
        ) = resolve!(spec, "opponents", {
            present: "present",
            opp_trains: "trains",
            trains_thermometer: "trains_thermometer",
            opp_score: "score",
            hand_size: "hand_size",
            ticket_count: "ticket_count",
            blind_draws: "blind_draws",
            segments_claimed: "segments_claimed",
            longest_chain: "longest_chain",
            certain: "certain",
            max_possible: "max_possible",
        });
        let (
            clock,
            phase,
            seats,
            draws_left,
            final_triggered,
            final_countdown,
            turn,
            my_trains,
            my_trains_thermometer,
            my_score,
            my_ticket_count,
            score_rank,
            gap_to_leader,
        ) = resolve!(spec, "clock", {
            phase: "phase",
            seats: "seats",
            draws_left: "draws_left",
            final_triggered: "final_triggered",
            final_countdown: "final_countdown",
            turn: "turn",
            my_trains: "my_trains",
            my_trains_thermometer: "my_trains_thermometer",
            my_score: "my_score",
            my_ticket_count: "my_ticket_count",
            score_rank: "score_rank",
            gap_to_leader: "gap_to_leader",
        });
        let (
            offer,
            offer_present,
            offer_ticket,
            offer_points,
            offer_connected,
            offer_is_dead,
            offer_cost,
            offer_cost_therm,
        ) = resolve!(spec, "offer", {
            offer_present: "present",
            offer_ticket: "ticket",
            offer_points: "points",
            offer_connected: "connected",
            offer_is_dead: "is_dead",
            offer_cost: "remaining_cost",
            offer_cost_therm: "cost_thermometer",
        });
        let (keep, keep_points, keep_cost, keep_slack) = resolve!(spec, "keep", {
            keep_points: "points",
            keep_cost: "cost",
            keep_slack: "slack",
        });
        let (public, my_longest_chain, my_certain, pass_streak, turn_unclipped) = resolve!(spec, "public", {
            my_longest_chain: "my_longest_chain",
            my_certain: "my_certain",
            pass_streak: "pass_streak",
            turn_unclipped: "turn",
        });
        let (
            claims,
            open,
            length,
            claim_points,
            saves,
            finishes,
            gives_up,
            detour,
            cuts_off,
            meets,
            joins,
        ) = resolve!(spec, "claims", {
            open: "open",
            length: "length",
            claim_points: "points",
            saves: "saves",
            finishes: "finishes",
            gives_up: "gives_up",
            detour: "detour",
            cuts_off: "cuts_off",
            meets: "meets",
            joins: "joins",
        });

        Self {
            size: spec.size,
            seg_static,
            required_color,
            seg_dyn,
            owner,
            closed,
            twin_locked,
            can_afford_now,
            cards_short,
            on_my_steiner_tree,
            extends_my_chain,
            own_hand,
            counts,
            hand_therm,
            tickets,
            held,
            connected,
            ticket_remaining_cost,
            cost_thermometer,
            is_dead,
            points,
            fragility,
            steiner,
            steiner_remaining_cost,
            cost_minus_trains,
            exact,
            faceup,
            card,
            piles,
            deck_size,
            discard_size,
            ticket_deck_size,
            discard_composition,
            unseen,
            opponents,
            present,
            opp_trains,
            trains_thermometer,
            opp_score,
            hand_size,
            ticket_count,
            blind_draws,
            segments_claimed,
            longest_chain,
            certain,
            max_possible,
            clock,
            phase,
            seats,
            draws_left,
            final_triggered,
            final_countdown,
            turn,
            my_trains,
            my_trains_thermometer,
            my_score,
            my_ticket_count,
            score_rank,
            gap_to_leader,
            offer,
            offer_present,
            offer_ticket,
            offer_points,
            offer_connected,
            offer_is_dead,
            offer_cost,
            offer_cost_therm,
            keep,
            keep_points,
            keep_cost,
            keep_slack,
            public,
            my_longest_chain,
            my_certain,
            pass_streak,
            turn_unclipped,
            claims,
            open,
            length,
            claim_points,
            saves,
            finishes,
            gives_up,
            detour,
            cuts_off,
            meets,
            joins,
        }
    }
}

fn layout_for(map: &str) -> &'static Layout {
    use std::sync::OnceLock;
    static CACHE: OnceLock<Vec<(&'static str, Layout)>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| {
        crate::board::all_boards()
            .iter()
            .map(|board| (board.name, Layout::build(spec_for(board.name))))
            .collect()
    });
    &cache
        .iter()
        .find(|(name, _)| *name == map)
        .expect("every board has a resolved layout")
        .1
}

// ---------------------------------------------------------------------------
// The graph work, and the cache that skips it
// ---------------------------------------------------------------------------

/// What the encoder derives from the board and one seat's tickets: the graph work, and all
/// but a few percent of an observation's cost.
///
/// A pure function of [`Key`] -- the board, the seat count, the double-route rule, every
/// segment's owner and the seat's tickets -- and of nothing a card draw changes, which lets
/// [`EncoderCache`] reuse it. Fixed-size throughout, so computing one allocates nothing.
/// My crossing costs and the all-pairs table over them are built once, and every distance
/// read -- ticket costs, the Steiner DP's terminals, the planned routes, fragility's
/// guide -- is a row of that table. Neither is kept: [`offer`] works them out again, for the few
/// positions with an offer open, and [`Track`] for whoever reads the claims.
#[derive(Clone, Debug, PartialEq)]
struct Derived {
    /// Held ticket ids, ascending.
    held: [u8; MAX_TICKETS],
    n_held: usize,
    /// Remaining cost per ticket id; meaningful for held tickets only.
    ticket_cost: [u16; MAX_TICKETS],
    /// [`fragility`] per ticket id; meaningful for held tickets that are not dead.
    fragility: [f64; MAX_TICKETS],
    steiner: u32,
    steiner_exact: bool,
    /// Free segments on the planned routes, one bit per segment.
    plan: u128,
    /// Cities my own track reaches, one bit per city.
    network: u64,
    /// Longest trail per seat, the observer's included.
    trails: [u16; MAX_PLAYERS],
}

const _: () = assert!(MAX_SEGMENTS <= 128, "the plan bitset is a u128");

impl Derived {
    fn compute(state: &State, player: usize) -> Self {
        let board = state.board;
        let seg_owner = &state.seg_owner[..board.n_segments];
        let me = player as u8;
        let cost = crossing_costs(board, seg_owner, me, state.rules.doubles_locked);
        let dist = all_pairs(board, &cost);
        let trains_supply = f64::from(board.raw.trains_per_player);

        let mut held = [0u8; MAX_TICKETS];
        let mut n_held = 0;
        let mut ticket_cost = [UNREACHABLE; MAX_TICKETS];
        let mut fragility_of = [0.0; MAX_TICKETS];
        let mut terminals = [0 as CityId; 2 * MAX_TICKETS];
        let mut n_terminals = 0;
        for (ticket, slot) in ticket_cost.iter_mut().enumerate().take(board.n_tickets) {
            if state.tickets[player] >> ticket & 1 == 0 {
                continue;
            }
            held[n_held] = ticket as u8;
            n_held += 1;
            let (a, b) = (board.ticket_a[ticket], board.ticket_b[ticket]);
            let c = dist[usize::from(a)][usize::from(b)];
            *slot = c;
            if c > 0 && c < UNREACHABLE {
                terminals[n_terminals] = a;
                terminals[n_terminals + 1] = b;
                n_terminals += 2;
                fragility_of[ticket] = fragility(board, &cost, &dist, ticket, trains_supply);
            }
        }
        let terminals = &terminals[..n_terminals];
        let (steiner, steiner_exact) = steiner_cost_with(board, &dist, terminals);
        let plan = planned_segments(state, &cost, &dist, terminals);
        let mut network = 0u64;
        for (segment, &owner) in seg_owner.iter().enumerate() {
            if owner == me {
                network |= 1 << board.seg_a[segment];
                network |= 1 << board.seg_b[segment];
            }
        }

        let mut trails = [0u16; MAX_PLAYERS];
        for (seat, trail) in trails.iter_mut().enumerate().take(state.n_players()) {
            *trail = longest_trail(board, seg_owner, seat as u8);
        }
        Self {
            held,
            n_held,
            ticket_cost,
            fragility: fragility_of,
            steiner,
            steiner_exact,
            plan,
            network,
            trails,
        }
    }

    fn held(&self) -> &[u8] {
        &self.held[..self.n_held]
    }
}

/// Everything [`Derived`] and the `claims` block are functions of, compared whole: the inputs
/// themselves rather than a version counter, so nothing ever has to invalidate a cache entry.
#[derive(Clone, Debug, PartialEq)]
struct Key {
    /// The board's address: boards are `'static`, one per map.
    board: usize,
    n_players: usize,
    doubles_locked: bool,
    seg_owner: [u8; MAX_SEGMENTS],
    /// They follow from the track in any real game, but not in one a test has put together.
    trains: [u8; MAX_PLAYERS],
    tickets: u32,
}

impl Key {
    fn of(state: &State, player: usize) -> Self {
        Self {
            board: std::ptr::from_ref(state.board) as usize,
            n_players: state.n_players(),
            doubles_locked: state.rules.doubles_locked,
            seg_owner: state.seg_owner,
            trains: state.trains,
            tickets: state.tickets[player],
        }
    }
}

#[derive(Clone, Debug)]
struct Entry {
    key: Key,
    derived: Derived,
    /// The facts of the `claims` block, once a buffer has asked for them.
    claims: Option<[Claim; MAX_SEGMENTS]>,
}

/// One seat's part of the cache.
#[derive(Clone, Debug)]
struct Remembered {
    entry: Option<Box<Entry>>,
    /// What the `claims` block needs of the track alone, and its key, without the tickets: a seat
    /// with other tickets on the same board starts from here.
    track: Option<Box<(Key, Track)>>,
}

const _: () = assert!(
    size_of::<EncoderCache>() <= 256,
    "boxed, because `crate::hands` makes caches on the small stacks of worker threads"
);

impl Remembered {
    const EMPTY: Self = Self {
        entry: None,
        track: None,
    };
}

/// The encoder's graph work, remembered per seat -- one of these per environment.
///
/// Each seat keeps the [`Derived`] of the last position it was encoded in, keyed by the
/// inputs it came from. A reset, a replaced state or another game simply misses; a hit is
/// equal to recomputing by construction, and debug builds recompute on every hit and assert
/// it (PLAN.md §14.1, Phase 3.2). `tests/encoder_cache.rs` drives that over ten thousand
/// games.
#[derive(Clone, Debug)]
pub struct EncoderCache {
    seats: [Remembered; MAX_PLAYERS],
    hits: u64,
    misses: u64,
}

impl Default for EncoderCache {
    fn default() -> Self {
        Self::new()
    }
}

impl EncoderCache {
    pub const fn new() -> Self {
        Self {
            seats: [const { Remembered::EMPTY }; MAX_PLAYERS],
            hits: 0,
            misses: 0,
        }
    }

    /// Lookups answered from the cache.
    pub fn hits(&self) -> u64 {
        self.hits
    }

    /// Lookups that recomputed.
    pub fn misses(&self) -> u64 {
        self.misses
    }

    /// What `player`'s blocks read of the board, with the facts of `claims` if they are wanted.
    fn lookup(
        &mut self,
        state: &State,
        player: usize,
        claims: bool,
    ) -> (&Derived, Option<&[Claim; MAX_SEGMENTS]>) {
        let key = Key::of(state, player);
        let Remembered { entry, track } = &mut self.seats[player];
        if matches!(entry, Some(entry) if entry.key == key) {
            self.hits += 1;
            debug_assert_eq!(
                entry.as_ref().map(|entry| &entry.derived),
                Some(&Derived::compute(state, player)),
                "the encoder cache disagrees with recomputation"
            );
        } else {
            self.misses += 1;
            *entry = None;
        }
        let entry = entry.get_or_insert_with(|| {
            Box::new(Entry {
                derived: Derived::compute(state, player),
                key,
                claims: None,
            })
        });
        if claims && entry.claims.is_none() {
            let bare = Key {
                tickets: 0,
                ..entry.key.clone()
            };
            if !matches!(track, Some(track) if track.0 == bare) {
                *track = Some(Box::new((bare, Track::of(state, player))));
            }
            let (_, track) = &**track.as_ref().expect("filled above");
            entry.claims = Some(claims_of(track, state, player));
        }
        debug_assert!(
            entry.claims.is_none()
                || entry.claims == Some(claims_of(&Track::of(state, player), state, player)),
            "the encoder cache disagrees with recomputation about claims"
        );
        (&entry.derived, entry.claims.as_ref().filter(|_| claims))
    }
}

/// What claiming each segment would change for `player`, given the work for the track alone.
fn claims_of(track: &Track, state: &State, player: usize) -> [Claim; MAX_SEGMENTS] {
    track.claims(
        state.board,
        state.tickets[player],
        u16::from(state.trains[player]),
    )
}

/// What the blocks read: the board-derived work, and the per-position rest -- seat order and
/// unseen counts -- which is cheap and changes with every card.
struct View<'a> {
    me: usize,
    /// Opponents by distance in turn order: slot 0 acts next. `n_players - 1` entries.
    order: [usize; MAX_PLAYERS - 1],
    n_opponents: usize,
    trains_supply: f64,
    unseen: [i16; MAX_CARD_TYPES],
    derived: &'a Derived,
}

impl<'a> View<'a> {
    fn build(state: &State, player: usize, derived: &'a Derived) -> Self {
        let board = state.board;
        let n = state.n_players();
        // Every slot is filled; `order()` reads the first `n - 1`.
        let mut order = [0usize; MAX_PLAYERS - 1];
        for (i, slot) in order.iter_mut().enumerate() {
            *slot = (player + 1 + i) % n;
        }
        let mut unseen = [0i16; MAX_CARD_TYPES];
        for (slot, count) in unseen.iter_mut().zip(state.unseen_counts(player)) {
            *slot = count;
        }
        Self {
            me: player,
            order,
            n_opponents: n - 1,
            trains_supply: f64::from(board.raw.trains_per_player),
            unseen,
            derived,
        }
    }

    fn order(&self) -> &[usize] {
        &self.order[..self.n_opponents]
    }
}

/// One cheapest route from `source` to `target` over my crossing costs, calling `step` with
/// each segment on it and its owner. `dist` is the all-pairs row from `source`.
///
/// The route is a cheapest one with the fewest segments, ties to the first found: a
/// breadth-first search back from `target` over *tight* segments -- those on some cheapest
/// route, `dist[near] + cost == dist[far]` -- taking cities in index order and each city's
/// segments in board order. Breadth-first is what makes it safe on my own track, which
/// costs nothing: `OBS_VERSION` 1 walked greedily and could step back and forth across a
/// zero-cost segment until a guard ran out, truncating the plan (`tests/obs_plan.rs`).
fn walk_route(
    state: &State,
    cost: &[u16; MAX_SEGMENTS],
    dist: &[u16],
    source: CityId,
    target: CityId,
    mut step: impl FnMut(SegmentId, u8),
) {
    let board = state.board;
    if dist[usize::from(target)] >= UNREACHABLE {
        return;
    }
    // For each city reached: the city one step nearer the target, and the segment between.
    let mut toward = [(0 as CityId, 0 as SegmentId); MAX_CITIES];
    let mut reached = 1u64 << target;
    let mut frontier = reached;
    while reached >> source & 1 == 0 {
        let mut next = 0u64;
        let mut cities = frontier;
        while cities != 0 {
            let here = cities.trailing_zeros() as usize;
            cities &= cities - 1;
            for &(near, segment) in &board.adjacency[here] {
                // A blocked segment costs UNREACHABLE, more than any finite distance it
                // could close, so it is never tight (and the sum still fits a u16).
                let w = cost[usize::from(segment)];
                if reached >> near & 1 == 0 && dist[usize::from(near)] + w == dist[here] {
                    reached |= 1 << near;
                    next |= 1 << near;
                    toward[usize::from(near)] = (here as CityId, segment);
                }
            }
        }
        // Every city on a cheapest route has a tight segment back towards the source, so
        // the search reaches it before it runs out of cities.
        debug_assert!(next != 0, "no tight route from {target} back to {source}");
        frontier = next;
    }
    let mut here = source;
    while here != target {
        let (next, segment) = toward[usize::from(here)];
        step(segment, state.seg_owner[usize::from(segment)]);
        here = next;
    }
}

/// The route [`walk_route`] takes for `player`'s ticket -- segments and their owners, from
/// the ticket's first city -- for `naive_obs`, which checks it is what is promised.
#[cfg(test)]
pub(crate) fn ticket_route(state: &State, player: usize, ticket: usize) -> Vec<(SegmentId, u8)> {
    let board = state.board;
    let seg_owner = &state.seg_owner[..board.n_segments];
    let cost = crossing_costs(board, seg_owner, player as u8, state.rules.doubles_locked);
    let dist = all_pairs(board, &cost);
    let (a, b) = (board.ticket_a[ticket], board.ticket_b[ticket]);
    let mut route = Vec::new();
    walk_route(
        state,
        &cost,
        &dist[usize::from(a)],
        a,
        b,
        |segment, owner| {
            route.push((segment, owner));
        },
    );
    route
}

/// Free segments on each live, open ticket's route ([`walk_route`]).
///
/// An approximation of "on my Steiner tree", and deliberately so: the exact edge set of a
/// Dreyfus-Wagner solution needs back-pointers through the subset DP, which is a lot of
/// machinery for a boolean hint. What the network needs is "this route is on my plan", and
/// a union of cheapest paths gives that.
fn planned_segments(
    state: &State,
    cost: &[u16; MAX_SEGMENTS],
    dist: &Distances,
    terminals: &[CityId],
) -> u128 {
    let mut plan = 0u128;
    for pair in terminals.chunks_exact(2) {
        let (source, target) = (pair[0], pair[1]);
        walk_route(
            state,
            cost,
            &dist[usize::from(source)],
            source,
            target,
            |segment, owner| {
                if owner == FREE {
                    plan |= 1 << segment;
                }
            },
        );
    }
    plan
}

/// Each of `player`'s tickets with the train cars it still needs -- 0 once connected,
/// [`UNREACHABLE`] once no route is left -- in ticket order.
///
/// The encoder's own numbers, not a second derivation of them: what the `tickets` block
/// encodes as `connected`, `remaining_cost` and `is_dead`. The web client shows exactly
/// these, because the bots' observation holds them (PLAN.md §14.2, bot-parity assistance).
pub fn ticket_costs(state: &State, player: usize) -> Vec<(u8, u16)> {
    let derived = Derived::compute(state, player);
    derived
        .held()
        .iter()
        .map(|&ticket| (ticket, derived.ticket_cost[usize::from(ticket)]))
        .collect()
}

// ---------------------------------------------------------------------------
// Encoding
// ---------------------------------------------------------------------------

/// Encode `state` from `player`'s point of view into `out`, computing everything.
///
/// Opponents are ordered by **distance in turn order**, so slot 0 is whoever acts next.
/// Seat-relative rather than permutation-invariant, which is the right prior: in Ticket to
/// Ride, who moves before you is decisive.
///
/// `out` may also end where the `claims` start. Then they are not even worked out.
///
/// # Panics
/// If `out` has any other size ([`width`]).
pub fn encode(state: &State, player: usize, out: &mut [f32]) {
    let derived = Derived::compute(state, player);
    let claims =
        wants_claims(state, out).then(|| claims_of(&Track::of(state, player), state, player));
    encode_with(state, player, (&derived, claims.as_ref()), out);
}

fn wants_claims(state: &State, out: &[f32]) -> bool {
    out.len() > layout_for(state.board.name).claims.offset
}

/// [`encode`], reusing the graph work `cache` holds for `player` when the board and their
/// tickets are as they were; the buffer written is identical either way.
///
/// # Panics
/// As [`encode`].
pub fn encode_cached(state: &State, player: usize, out: &mut [f32], cache: &mut EncoderCache) {
    let found = cache.lookup(state, player, wants_claims(state, out));
    encode_with(state, player, found, out);
}

/// Where a seat's secrets lie in its own observation: its cards, its tickets and what they
/// still cost (`own_hand`, `tickets` and `steiner`, which are neighbours in the table).
pub fn private_range(map: &str) -> std::ops::Range<usize> {
    let l = layout_for(map);
    let tickets_end = l.tickets.offset
        + spec_for(map)
            .block("tickets")
            .map_or(0, |b| b.count * b.stride);
    assert!(
        l.own_hand.offset + l.own_hand.stride == l.tickets.offset
            && tickets_end == l.steiner.offset,
        "the private blocks are no longer side by side"
    );
    l.own_hand.offset..l.steiner.offset + l.steiner.stride
}

/// Write only `player`'s [`private_range`] into `out`, a whole observation's buffer; the rest
/// of it is left as it was.
pub fn encode_private_cached(
    state: &State,
    player: usize,
    out: &mut [f32],
    cache: &mut EncoderCache,
) {
    let layout = layout_for(state.board.name);
    assert_eq!(out.len(), layout.size, "a whole observation's buffer");
    out[private_range(state.board.name)].fill(0.0);
    let view = View::build(state, player, cache.lookup(state, player, false).0);
    own_hand(&view, state, layout, out);
    tickets(&view, state, layout, out);
    steiner(&view, state, layout, out);
}

fn encode_with(
    state: &State,
    player: usize,
    found: (&Derived, Option<&[Claim; MAX_SEGMENTS]>),
    out: &mut [f32],
) {
    let layout = layout_for(state.board.name);
    assert!(
        width(state.board.name, 1, out.len()).is_some(),
        "buffer holds {} floats, spec needs {}, or {} without the claims",
        out.len(),
        layout.size,
        layout.claims.offset
    );
    out.fill(0.0);

    let view = View::build(state, player, found.0);
    segment_static(&view, state, layout, out);
    segment_dynamic(&view, state, layout, out);
    own_hand(&view, state, layout, out);
    tickets(&view, state, layout, out);
    steiner(&view, state, layout, out);
    faceup(&view, state, layout, out);
    piles(&view, state, layout, out);
    opponents(&view, state, layout, out);
    clock(&view, state, layout, out);
    offer(&view, state, layout, out);
    public(&view, state, layout, out);
    if let Some(facts) = found.1 {
        claims(facts, state.board, layout, out);
    }
}

fn thermometer<T: Copy + Into<u32>>(out: &mut [f32], base: usize, value: u32, buckets: &[T]) {
    for (i, &edge) in buckets.iter().enumerate() {
        out[base + i] = if value >= edge.into() { 1.0 } else { 0.0 };
    }
}

fn segment_static(_view: &View, state: &State, l: &Layout, out: &mut [f32]) {
    let board = state.board;
    for segment in 0..board.n_segments {
        let color = board.seg_color[segment];
        let index = if color == GRAY {
            board.n_colors
        } else {
            color as usize
        };
        out[l.seg_static.at(segment, l.required_color) + index] = 1.0;
    }
}

fn segment_dynamic(view: &View, state: &State, l: &Layout, out: &mut [f32]) {
    let board = state.board;
    let mut seat_slot = [0usize; MAX_PLAYERS];
    for (i, &seat) in view.order().iter().enumerate() {
        seat_slot[seat] = i;
    }
    let hand_base = view.me * board.n_card_types;
    let wilds = state.hand[hand_base + board.locomotive as usize];
    let mut reach = [0u8; crate::board::MAX_CARD_TYPES];
    for (r, &held) in reach
        .iter_mut()
        .zip(&state.hand[hand_base..hand_base + board.n_colors])
    {
        *r = if held > 0 { held + wilds } else { 0 };
    }
    let best_any = reach[..board.n_colors].iter().copied().max().unwrap_or(0);
    let my_trains = state.trains[view.me];

    for segment in 0..board.n_segments {
        let owner = state.seg_owner[segment];
        let length = board.seg_len[segment];
        let color = board.seg_color[segment];

        let owner_slot = if owner == FREE || owner == CLOSED {
            0
        } else if owner as usize == view.me {
            1
        } else {
            2 + seat_slot[owner as usize]
        };
        out[l.seg_dyn.at(segment, l.owner) + owner_slot] = 1.0;
        out[l.seg_dyn.at(segment, l.closed)] = if owner == CLOSED { 1.0 } else { 0.0 };

        let twin = board.sibling[segment];
        out[l.seg_dyn.at(segment, l.twin_locked)] =
            if twin != NO_SIBLING && state.seg_owner[twin as usize] as usize == view.me {
                1.0
            } else {
                0.0
            };

        let best = if color == GRAY {
            best_any
        } else {
            reach[color as usize]
        }
        .max(wilds);
        let short = u32::from(length.saturating_sub(best));
        out[l.seg_dyn.at(segment, l.can_afford_now)] =
            if owner == FREE && short == 0 && my_trains >= length {
                1.0
            } else {
                0.0
            };
        thermometer(
            out,
            l.seg_dyn.at(segment, l.cards_short),
            short,
            &HAND_BUCKETS,
        );

        out[l.seg_dyn.at(segment, l.on_my_steiner_tree)] = if view.derived.plan >> segment & 1 == 1
        {
            1.0
        } else {
            0.0
        };
        let (a, b) = (board.seg_a[segment], board.seg_b[segment]);
        let network = view.derived.network;
        let touches = network >> a & 1 == 1 || network >> b & 1 == 1;
        out[l.seg_dyn.at(segment, l.extends_my_chain)] =
            if owner == FREE && touches { 1.0 } else { 0.0 };
    }
}

fn own_hand(view: &View, state: &State, l: &Layout, out: &mut [f32]) {
    let board = state.board;
    let base = view.me * board.n_card_types;
    for c in 0..board.n_card_types {
        let count = state.hand[base + c];
        let printed = f64::from(board.cards_per_type(c as u8));
        out[l.own_hand.at(0, l.counts) + c] = (f64::from(count) / printed) as f32;
        for (level, &field) in l.hand_therm.iter().enumerate() {
            // `hand_therm[0]` is "at least one", so the threshold is the index plus one.
            out[l.own_hand.at(0, field) + c] = if u32::from(count) > level as u32 {
                1.0
            } else {
                0.0
            };
        }
    }
}

fn tickets(view: &View, state: &State, l: &Layout, out: &mut [f32]) {
    let board = state.board;
    let max_points = f64::from(*board.ticket_points.iter().max().expect("tickets exist"));
    for ticket in 0..board.n_tickets {
        out[l.tickets.at(ticket, l.points)] =
            (f64::from(board.ticket_points[ticket]) / max_points) as f32;
    }
    for &t in view.derived.held() {
        let ticket = usize::from(t);
        let cost = view.derived.ticket_cost[ticket];
        let dead = cost >= UNREACHABLE;
        out[l.tickets.at(ticket, l.held)] = 1.0;
        out[l.tickets.at(ticket, l.connected)] = if cost == 0 { 1.0 } else { 0.0 };
        out[l.tickets.at(ticket, l.is_dead)] = if dead { 1.0 } else { 0.0 };
        if dead {
            continue;
        }
        out[l.tickets.at(ticket, l.ticket_remaining_cost)] =
            (f64::from(cost) / view.trains_supply) as f32;
        thermometer(
            out,
            l.tickets.at(ticket, l.cost_thermometer),
            u32::from(cost),
            &COST_BUCKETS,
        );
        out[l.tickets.at(ticket, l.fragility)] =
            (view.derived.fragility[ticket] / view.trains_supply) as f32;
    }
}

/// Worst extra cost if one enemy claim lands on my cheapest route for this ticket, or the train
/// supply if it then has none. That separates a safe connection from one hanging on a single
/// contested edge.
///
/// Each track is lost by itself, also where one claim closes both of a double route. For those it
/// says too little, and every trained network knows it that way.
///
/// Only for a ticket that is open and alive (`0 < cost < UNREACHABLE`); `Derived::compute`
/// calls it for no other.
fn fragility(
    board: &Board,
    cost: &[u16; MAX_SEGMENTS],
    dist: &Distances,
    ticket: usize,
    trains_supply: f64,
) -> f64 {
    let ends = (board.ticket_a[ticket], board.ticket_b[ticket]);
    let mut worst = 0;
    detours(board, cost, dist, ends, false, |_, extra| {
        worst = worst.max(extra);
    });
    if worst >= UNREACHABLE {
        return trains_supply;
    }
    f64::from(worst)
}

fn steiner(view: &View, state: &State, l: &Layout, out: &mut [f32]) {
    let cost = f64::from(view.derived.steiner.min((view.trains_supply as u32) * 2));
    out[l.steiner.at(0, l.steiner_remaining_cost)] = (cost / view.trains_supply) as f32;
    let slack = f64::from(state.trains[view.me]) - cost;
    out[l.steiner.at(0, l.cost_minus_trains)] = (slack / view.trains_supply) as f32;
    out[l.steiner.at(0, l.exact)] = if view.derived.steiner_exact { 1.0 } else { 0.0 };
}

fn faceup(_view: &View, state: &State, l: &Layout, out: &mut [f32]) {
    let empty = state.board.n_card_types;
    for (slot, &card) in state.faceup.iter().enumerate() {
        let index = if card == EMPTY_SLOT {
            empty
        } else {
            card as usize
        };
        out[l.faceup.at(slot, l.card) + index] = 1.0;
    }
}

fn piles(view: &View, state: &State, l: &Layout, out: &mut [f32]) {
    let board = state.board;
    let size = f64::from(board.deck_size as u32);
    out[l.piles.at(0, l.deck_size)] = (f64::from(state.deck_len - state.deck_pos) / size) as f32;
    out[l.piles.at(0, l.discard_size)] = (f64::from(state.discard_total) / size) as f32;
    out[l.piles.at(0, l.ticket_deck_size)] =
        (f64::from(state.tdeck_len) / f64::from(board.n_tickets as u32)) as f32;
    for c in 0..board.n_card_types {
        let printed = f64::from(board.cards_per_type(c as u8));
        out[l.piles.at(0, l.discard_composition) + c] =
            (f64::from(state.discard[c]) / printed) as f32;
        out[l.piles.at(0, l.unseen) + c] = (f64::from(view.unseen[c]) / printed) as f32;
    }
}

fn opponents(view: &View, state: &State, l: &Layout, out: &mut [f32]) {
    let board = state.board;
    let k = board.n_card_types;
    let n_segments = board.n_segments;
    for slot in 0..OPPONENT_SLOTS {
        let Some(&seat) = view.order().get(slot) else {
            continue;
        };
        out[l.opponents.at(slot, l.present)] = 1.0;
        let trains = state.trains[seat];
        out[l.opponents.at(slot, l.opp_trains)] = (f64::from(trains) / view.trains_supply) as f32;
        thermometer(
            out,
            l.opponents.at(slot, l.trains_thermometer),
            u32::from(trains),
            &TRAIN_BUCKETS,
        );
        out[l.opponents.at(slot, l.opp_score)] =
            (f64::from(state.score[seat]) / SCORE_SCALE) as f32;
        out[l.opponents.at(slot, l.hand_size)] =
            (f64::from(state.hand_size(seat)) / f64::from(board.deck_size as u32)) as f32;
        out[l.opponents.at(slot, l.ticket_count)] = (f64::from(state.tickets[seat].count_ones())
            / f64::from(board.n_tickets as u32))
            as f32;
        out[l.opponents.at(slot, l.blind_draws)] =
            (f64::from(state.unknown[seat]) / f64::from(board.deck_size as u32)) as f32;
        let claimed = state.seg_owner[..n_segments]
            .iter()
            .filter(|&&o| o as usize == seat)
            .count();
        out[l.opponents.at(slot, l.segments_claimed)] = (claimed as f64 / n_segments as f64) as f32;
        let trail = view.derived.trails[seat];
        out[l.opponents.at(slot, l.longest_chain)] = (f64::from(trail) / view.trains_supply) as f32;
        for c in 0..k {
            let printed = f64::from(board.cards_per_type(c as u8));
            let certain = state.certain[seat * k + c];
            out[l.opponents.at(slot, l.certain) + c] = (f64::from(certain) / printed) as f32;
            // Everything I cannot see could in principle be theirs, on top of what I know.
            let possible =
                i32::from(certain) + i32::from(view.unseen[c]).min(i32::from(state.unknown[seat]));
            out[l.opponents.at(slot, l.max_possible) + c] = (f64::from(possible) / printed) as f32;
        }
    }
}

fn clock(view: &View, state: &State, l: &Layout, out: &mut [f32]) {
    let board = state.board;
    let n = state.n_players();
    out[l.clock.at(0, l.phase) + state.phase as usize] = 1.0;
    out[l.clock.at(0, l.seats) + (n - 2)] = 1.0;
    out[l.clock.at(0, l.draws_left)] = if state.phase == PHASE_DRAW_SECOND {
        1.0
    } else {
        0.0
    };

    let triggered = state.final_left != NOT_TRIGGERED;
    out[l.clock.at(0, l.final_triggered)] = if triggered { 1.0 } else { 0.0 };
    out[l.clock.at(0, l.final_countdown)] = if triggered {
        (f64::from(state.final_left) / n as f64) as f32
    } else {
        0.0
    };
    out[l.clock.at(0, l.turn)] = (f64::from(state.turn).min(TURN_CLIP) / TURN_CLIP) as f32;

    let trains = state.trains[view.me];
    out[l.clock.at(0, l.my_trains)] = (f64::from(trains) / view.trains_supply) as f32;
    thermometer(
        out,
        l.clock.at(0, l.my_trains_thermometer),
        u32::from(trains),
        &TRAIN_BUCKETS,
    );
    out[l.clock.at(0, l.my_score)] = (f64::from(state.score[view.me]) / SCORE_SCALE) as f32;
    out[l.clock.at(0, l.my_ticket_count)] =
        (f64::from(state.tickets[view.me].count_ones()) / f64::from(board.n_tickets as u32)) as f32;

    let scores = &state.score[..n];
    let leader = *scores.iter().max().expect("at least one seat");
    let mine = state.score[view.me];
    let behind = scores.iter().filter(|&&s| s > mine).count();
    out[l.clock.at(0, l.score_rank)] = (1.0 - behind as f64 / (n - 1).max(1) as f64) as f32;
    out[l.clock.at(0, l.gap_to_leader)] = (f64::from(leader - mine) / SCORE_SCALE) as f32;
}

/// The tickets on offer, by slot, and what each keep would commit me to. Only for the seat
/// that is choosing: an opponent's offer is hidden.
///
/// Every subset of the offer is priced, the ones too small to be legal at the opening
/// included. A keep's tree joins its tickets and the open ones I hold; a dead ticket counts
/// towards a keep's points and adds nothing to its tree.
fn offer(view: &View, state: &State, l: &Layout, out: &mut [f32]) {
    let n = usize::from(state.offer_len);
    if n == 0 || usize::from(state.cur) != view.me {
        return;
    }
    let board = state.board;
    let seg_owner = &state.seg_owner[..board.n_segments];
    let cost = crossing_costs(board, seg_owner, view.me as u8, state.rules.doubles_locked);
    let dist = all_pairs(board, &cost);
    let max_points = f64::from(*board.ticket_points.iter().max().expect("tickets exist"));
    let need = |ticket: usize| {
        dist[usize::from(board.ticket_a[ticket])][usize::from(board.ticket_b[ticket])]
    };
    // Room enough: a ticket is held or on offer, never both.
    let mut open = [0 as CityId; 2 * MAX_TICKETS];
    let mut n_open = 0;
    for &t in view.derived.held() {
        let c = view.derived.ticket_cost[usize::from(t)];
        if c > 0 && c < UNREACHABLE {
            open[n_open] = board.ticket_a[usize::from(t)];
            open[n_open + 1] = board.ticket_b[usize::from(t)];
            n_open += 2;
        }
    }
    for slot in 0..n {
        let ticket = usize::from(state.offer[slot]);
        let c = need(ticket);
        out[l.offer.at(slot, l.offer_present)] = 1.0;
        out[l.offer.at(slot, l.offer_ticket) + ticket] = 1.0;
        out[l.offer.at(slot, l.offer_points)] =
            (f64::from(board.ticket_points[ticket]) / max_points) as f32;
        out[l.offer.at(slot, l.offer_connected)] = if c == 0 { 1.0 } else { 0.0 };
        if c >= UNREACHABLE {
            out[l.offer.at(slot, l.offer_is_dead)] = 1.0;
            continue;
        }
        out[l.offer.at(slot, l.offer_cost)] = (f64::from(c) / view.trains_supply) as f32;
        thermometer(
            out,
            l.offer.at(slot, l.offer_cost_therm),
            u32::from(c),
            &COST_BUCKETS,
        );
    }
    for mask in 1usize..(1 << n) {
        let mut terminals = open;
        let mut k = n_open;
        let mut points = 0u32;
        for slot in (0..n).filter(|s| mask >> s & 1 == 1) {
            let ticket = usize::from(state.offer[slot]);
            points += u32::from(board.ticket_points[ticket]);
            let c = need(ticket);
            if c > 0 && c < UNREACHABLE {
                terminals[k] = board.ticket_a[ticket];
                terminals[k + 1] = board.ticket_b[ticket];
                k += 2;
            }
        }
        let (tree, _) = steiner_cost_with(board, &dist, &terminals[..k]);
        let tree = f64::from(tree.min((view.trains_supply as u32) * 2));
        out[l.keep.at(mask - 1, l.keep_points)] = (f64::from(points) / max_points) as f32;
        out[l.keep.at(mask - 1, l.keep_cost)] = (tree / view.trains_supply) as f32;
        out[l.keep.at(mask - 1, l.keep_slack)] =
            ((f64::from(state.trains[view.me]) - tree) / view.trains_supply) as f32;
    }
}

/// What the seat to act can see that no block above holds.
fn public(view: &View, state: &State, l: &Layout, out: &mut [f32]) {
    let board = state.board;
    let k = board.n_card_types;
    let trail = view.derived.trails[view.me];
    out[l.public.at(0, l.my_longest_chain)] = (f64::from(trail) / view.trains_supply) as f32;
    for c in 0..k {
        let printed = f64::from(board.cards_per_type(c as u8));
        out[l.public.at(0, l.my_certain) + c] =
            (f64::from(state.certain[view.me * k + c]) / printed) as f32;
    }
    out[l.public.at(0, l.pass_streak)] =
        (f64::from(state.pass_streak) / state.n_players() as f64) as f32;
    out[l.public.at(0, l.turn_unclipped)] = (f64::from(state.turn) / TURN_CLIP) as f32;
}

fn claims(facts: &[Claim; MAX_SEGMENTS], board: &Board, l: &Layout, out: &mut [f32]) {
    let longest = f64::from(board.max_len);
    let most = f64::from(board.route_points[usize::from(board.max_len)]);
    for (segment, fact) in facts.iter().enumerate().take(board.n_segments) {
        if !fact.open {
            continue;
        }
        let length = board.seg_len[segment];
        let mut put = |field: usize, value: f64| out[l.claims.at(segment, field)] = value as f32;
        put(l.open, 1.0);
        put(l.length, f64::from(length) / longest);
        put(
            l.claim_points,
            f64::from(board.route_points[usize::from(length)]) / most,
        );
        put(l.saves, f64::from(fact.saves) / SAVED_SCALE);
        put(l.finishes, f64::from(fact.finishes) / CLAIM_POINTS_SCALE);
        put(l.gives_up, f64::from(fact.gives_up) / CLAIM_POINTS_SCALE);
        for laid in 0..LAID {
            put(l.detour + laid, f64::from(fact.detour[laid]) / DETOUR_SCALE);
            put(
                l.cuts_off + laid,
                f64::from(fact.cuts_off[laid]) / CLAIM_POINTS_SCALE,
            );
        }
        put(l.meets, f64::from(fact.meets) / 2.0);
        put(l.joins, f64::from(u8::from(fact.joins)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::RuleConfig;
    use crate::rng::{Part, stream};
    use crate::state::Game;

    #[test]
    fn every_board_has_a_spec_and_the_sizes_are_the_recorded_ones() {
        // More on USA than the ~2000-2800 PLAN.md §6.1 estimated: the 100x9 required-colour
        // block is the difference, and §6.2 needs it as an input for the colour-symmetry
        // regularizer.
        assert_eq!(spec_for("usa").size, 5111);
        assert_eq!(spec_for("mini").size, 1755);
        // Version 2 ended where the offer starts, and version 3 where the claims do.
        for (map, block, offset) in [
            ("usa", "offer", 3355),
            ("mini", "offer", 1169),
            ("usa", "claims", 3511),
            ("mini", "claims", 1275),
        ] {
            assert_eq!(spec_for(map).block(block).unwrap().offset, offset, "{map}");
        }
    }

    #[test]
    fn the_layout_resolves_for_every_board() {
        // The name lookups happen once, at first use, and a typo in a field name would
        // otherwise panic the first time some rare feature was written.
        for board in crate::board::all_boards() {
            assert_eq!(layout_for(board.name).size, spec_for(board.name).size);
        }
    }

    #[test]
    fn double_rounding_does_not_bite_over_the_ranges_used() {
        // Checks the claim in this module's header: the cheaper direct-f32 form would
        // *also* agree today, so the reason to keep f64 is the guarantee rather than a
        // difference anyone can currently observe. Every divisor up to the largest used (the
        // turn's 200), over numerators up to the default turn cap.
        for d in 1i32..=200 {
            for n in -400i32..=1000 {
                let via_f64 = (f64::from(n) / f64::from(d)) as f32;
                let via_f32 = n as f32 / d as f32;
                assert_eq!(via_f64.to_bits(), via_f32.to_bits(), "{n}/{d}");
            }
        }
    }

    #[test]
    fn encoding_is_deterministic_mid_game() {
        // Mid-game, with tickets held, so the plan, fragility and the cache's inputs are all
        // live; at setup nobody holds a ticket.
        let game = Game::new(RuleConfig::new("usa", 3).unwrap()).unwrap();
        let mut state = game.new_initial_state(5);
        let mut rng = stream(5, &[Part::Str("obs"), Part::Str("policy")]);
        for _ in 0..60 {
            let action = state.sample_legal(&mut rng).expect("not over yet");
            state.step(action).unwrap();
        }
        assert!(
            (0..3).all(|p| state.tickets[p] != 0),
            "every seat holds tickets"
        );
        let size = observation_size(&state);
        for player in 0..3 {
            let mut first = vec![0.0f32; size];
            encode(&state, player, &mut first);
            let mut second = vec![0.0f32; size];
            encode(&state, player, &mut second);
            assert_eq!(first, second, "encoding is not deterministic");
        }
    }
}
