//! Batched environments, and the rollout entry points benchmarks measure.
//!
//! **The FFI boundary is where the performance is, not the Rust itself** (PLAN.md §8.3).
//! A per-step call into Rust is call-bound at a few microseconds, which throws away most
//! of what the port bought; the fix is that Python never loops over environments. It hands
//! down one slice of actions and gets back one contiguous buffer of observations, masks or
//! flags, written in place.
//!
//! Every `*_into` method writes into a caller-provided buffer rather than allocating and
//! returning, so the training loop can point them straight at a torch-shared tensor and
//! copy nothing.
//!
//! ## Thread count, and why this is not "pin to the P-cores"
//!
//! PLAN.md §8.3 says to pin rayon to the 8 performance cores: E-core stragglers hurt
//! batch-synchronised self-play more than their throughput helps. The intent is right and
//! the mechanism is not available -- **macOS exposes no thread-affinity API**. There is no
//! equivalent of `sched_setaffinity`; the only lever is a QoS class, which is a hint the
//! scheduler may ignore. What is achievable is *sizing* the pool to the performance-core
//! count, which keeps the batch from being split across cores that finish at wildly
//! different times. That is what [`performance_threads`] does, and the difference between
//! "pinned" and "sized" is recorded here rather than left as an unmet claim.

use rayon::prelude::*;

use crate::arena::{self, GameOutcome};
use crate::heuristic::probe::Coverage;
use crate::heuristic::{Heuristic, HeuristicParams, Tier};
use crate::obs;
use crate::rng::{Part, Pcg32, stream};
use crate::scoring;
use crate::state::{Game, IllegalAction, State};

/// Who plays a seat. The learner's actions come from Python, one batch per call; a scripted
/// seat is a heuristic that moves inside Rust, so Python only ever sees the learner's turns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seat {
    Learner,
    Scripted(Tier),
}

/// A ticket's status in [`VecEnv::ticket_status`].
pub const TICKET_NOT_HELD: u8 = 0;
pub const TICKET_OPEN: u8 = 1;
pub const TICKET_COMPLETE: u8 = 2;

/// How many worker threads to use for batched work.
///
/// `TTR_THREADS`, when it holds a positive integer, decides: a machine dedicated to one job
/// -- a cloud container -- should use every CPU it was given, and only the job knows that
/// it is dedicated. Otherwise, on Apple silicon this is the performance-core count read from
/// `sysctl`; elsewhere it is the CPU count less two, leaving room for the Python process and
/// the allocator. The CPU count is `available_parallelism`, which follows a container's
/// CPU limit -- checked on Modal, where gVisor shows a capped container exactly its limit
/// (PLAN.md §14.1, Phase 3.3). Falls back to 1 rather than panicking if nothing can be
/// determined -- a slow batch beats a crashed worker.
pub fn performance_threads() -> usize {
    threads_from(
        std::env::var("TTR_THREADS").ok().as_deref(),
        detected_threads,
    )
}

fn threads_from(setting: Option<&str>, detect: impl FnOnce() -> usize) -> usize {
    match setting.and_then(|s| s.trim().parse::<usize>().ok()) {
        Some(n) if n > 0 => n,
        _ => detect(),
    }
}

fn detected_threads() -> usize {
    #[cfg(target_os = "macos")]
    {
        if let Some(n) = sysctl_usize("hw.perflevel0.logicalcpu") {
            return n.max(1);
        }
    }
    std::thread::available_parallelism()
        .map(|n| n.get().saturating_sub(2).max(1))
        .unwrap_or(1)
}

#[cfg(target_os = "macos")]
fn sysctl_usize(name: &str) -> Option<usize> {
    let output = std::process::Command::new("sysctl")
        .args(["-n", name])
        .output()
        .ok()?;
    String::from_utf8(output.stdout).ok()?.trim().parse().ok()
}

/// A batch of independent games stepped together.
///
/// Every environment runs the same board and seat count, which is what lets the
/// observation and mask buffers be plain rectangles.
pub struct VecEnv {
    game: Game,
    states: Vec<State>,
    /// The seed each environment was last reset with. Auto-reset advances it by
    /// `n_envs`, so no two environments ever replay each other's game.
    seeds: Vec<u64>,
    next_seed: u64,
    /// One per environment: the encoder's graph work per seat, reused across steps that
    /// change neither the board nor that seat's tickets ([`obs::EncoderCache`]). Keyed by
    /// content, so resets need not touch it.
    caches: Vec<obs::EncoderCache>,
    /// Per environment, per seat: the heuristic playing it, or `None` for the learner.
    /// Empty until [`VecEnv::assign`] is called -- then every seat is the learner's.
    scripted: Vec<Vec<Option<Heuristic>>>,
    /// Per environment, per seat: what that seat has done this game, learner and scripted
    /// moves alike -- the arena's counters, so [`VecEnv::outcomes`] reads like its table.
    coverage: Vec<Vec<Coverage>>,
    /// Per environment: decisions taken this game, across every seat.
    decisions: Vec<u32>,
    obs_size: usize,
    n_actions: usize,
}

impl VecEnv {
    pub fn new(game: Game, n_envs: usize, base_seed: u64) -> Self {
        let states = (0..n_envs)
            .map(|i| game.new_initial_state(base_seed + i as u64))
            .collect();
        Self::from_states(game, states)
    }

    /// A batch that carries on from given positions of `game`, every seat the learner's: how
    /// a search plays its samples out. Action counts start at zero.
    pub fn from_states(game: Game, states: Vec<State>) -> Self {
        let n_envs = states.len();
        assert!(n_envs > 0, "a VecEnv needs at least one environment");
        let n_players = game.cfg.n_players;
        assert!(
            states
                .iter()
                .all(|s| std::ptr::eq(s.board, game.board) && s.n_players() == n_players),
            "every position of a VecEnv is one of the same game"
        );
        let seeds: Vec<u64> = states.iter().map(|s| s.seed).collect();
        Self {
            n_actions: game.space.n as usize,
            obs_size: obs::observation_size(&states[0]),
            next_seed: seeds.iter().max().map_or(0, |&seed| seed.wrapping_add(1)),
            seeds,
            caches: vec![obs::EncoderCache::new(); n_envs],
            scripted: (0..n_envs).map(|_| Vec::new()).collect(),
            coverage: vec![vec![Coverage::default(); n_players]; n_envs],
            decisions: vec![0; n_envs],
            states,
            game,
        }
    }

    pub fn len(&self) -> usize {
        self.states.len()
    }

    pub fn is_empty(&self) -> bool {
        self.states.is_empty()
    }

    pub fn obs_size(&self) -> usize {
        self.obs_size
    }

    pub fn n_actions(&self) -> usize {
        self.n_actions
    }

    pub fn states(&self) -> &[State] {
        &self.states
    }

    pub fn states_mut(&mut self) -> &mut [State] {
        &mut self.states
    }

    pub fn seeds(&self) -> &[u64] {
        &self.seeds
    }

    /// Step every environment. Terminal environments are skipped, not errors.
    ///
    /// Returns the first illegal action encountered, with the environment index, rather
    /// than panicking: a policy leaking past its mask is a bug worth a clean report.
    pub fn step(&mut self, actions: &[u16]) -> Result<(), (usize, IllegalAction)> {
        assert_eq!(
            actions.len(),
            self.states.len(),
            "one action per environment"
        );
        // Sequential: a step is ~1 microsecond, well under rayon's per-item overhead, and
        // the error has to name an index. The parallel win is in `observe`, which is two
        // orders of magnitude more work per environment.
        for (i, (state, &action)) in self.states.iter_mut().zip(actions).enumerate() {
            if state.is_terminal() {
                continue;
            }
            // Counted before the step, which is what `Coverage::record` reads, and only
            // once the step is known to be legal: an illegal action is reported, not
            // tallied.
            let seat = usize::from(state.current_player());
            let before = self.coverage[i][seat];
            self.coverage[i][seat].record(state, action);
            if let Err(e) = state.step(action) {
                self.coverage[i][seat] = before;
                return Err((i, e));
            }
            self.decisions[i] += 1;
        }
        self.advance_scripted();
        Ok(())
    }

    /// Give environment `env`'s seats to the learner or to heuristics. Takes effect at once:
    /// scripted seats move until it is the learner's turn or the game is over, and again
    /// after every [`VecEnv::step`] and [`VecEnv::auto_reset`]. A seat assignment outlives
    /// resets; each new game re-seeds the heuristics from the game's seed.
    pub fn assign(&mut self, env: usize, seats: &[Seat]) {
        let n = self.states[env].n_players();
        assert_eq!(seats.len(), n, "one assignment per seat");
        let seed = self.seeds[env];
        self.scripted[env] = seats
            .iter()
            .enumerate()
            .map(|(seat, &who)| match who {
                Seat::Learner => None,
                Seat::Scripted(tier) => {
                    let mut agent = Heuristic::new(tier, HeuristicParams::default(), 0);
                    agent.begin_game(seat, seed);
                    Some(agent)
                }
            })
            .collect();
        // Only this environment can have changed: every other one was advanced after the
        // last step or reset. A training loop reassigns several environments per step, and
        // a pass over the whole batch each time was most of its bookkeeping.
        advance(
            &mut self.states[env],
            &mut self.scripted[env],
            &mut self.coverage[env],
            &mut self.decisions[env],
        );
    }

    /// Step every scripted seat whose turn it is, until each game is over or waiting on the
    /// learner. Parallel: an H3 decision costs a microsecond or more, and envs are
    /// independent.
    fn advance_scripted(&mut self) {
        self.states
            .par_iter_mut()
            .zip(self.scripted.par_iter_mut())
            .zip(self.coverage.par_iter_mut())
            .zip(self.decisions.par_iter_mut())
            .for_each(|(((state, agents), coverage), decisions)| {
                advance(state, agents, coverage, decisions);
            });
    }

    /// Reset only the environments that have finished, each onto a fresh unused seed.
    ///
    /// Returns how many were reset. Seeds advance monotonically rather than being reused,
    /// so a long run never silently replays the same game twice.
    pub fn auto_reset(&mut self) -> usize {
        let mut reset = 0;
        for i in 0..self.states.len() {
            if !self.states[i].is_terminal() {
                continue;
            }
            let seed = self.next_seed;
            self.next_seed += 1;
            self.seeds[i] = seed;
            self.states[i] = self.game.new_initial_state(seed);
            self.coverage[i].fill(Coverage::default());
            self.decisions[i] = 0;
            for (seat, agent) in self.scripted[i].iter_mut().enumerate() {
                if let Some(agent) = agent {
                    agent.begin_game(seat, seed);
                }
            }
            reset += 1;
        }
        self.advance_scripted();
        reset
    }

    /// Every seat's return (`scoring::returns`) for finished games, zero for the rest:
    /// `len() * n_players` floats. Read it *before* [`VecEnv::auto_reset`], which replaces
    /// finished games.
    pub fn returns(&mut self, out: &mut [f32]) {
        let n = self.states[0].n_players();
        assert_eq!(out.len(), self.states.len() * n);
        for (state, slot) in self.states.iter_mut().zip(out.chunks_mut(n)) {
            if state.is_terminal() {
                for (cell, r) in slot.iter_mut().zip(scoring::returns(state)) {
                    *cell = r as f32;
                }
            } else {
                slot.fill(0.0);
            }
        }
    }

    /// Every finished game as the arena records one ([`arena::outcome`]), with the index
    /// of its environment: score breakdown, rank, return, trains and cards left, and each
    /// seat's action counts. A seat's `agent` is the seat itself and `rotation` is 0 --
    /// who sat where is the caller's to know. Read it *before* [`VecEnv::auto_reset`].
    pub fn outcomes(&mut self) -> Vec<(usize, GameOutcome)> {
        let seats: Vec<u16> = (0..self.states[0].n_players() as u16).collect();
        let mut out = Vec::new();
        for (i, state) in self.states.iter_mut().enumerate() {
            if state.is_terminal() {
                let record = arena::outcome(
                    state,
                    &seats,
                    &self.coverage[i],
                    self.seeds[i],
                    0,
                    self.decisions[i],
                );
                out.push((i, record));
            }
        }
        out
    }

    /// Final scores for finished games, zero for the rest: `len() * n_players`.
    pub fn final_scores(&mut self, out: &mut [i16]) {
        let n = self.states[0].n_players();
        assert_eq!(out.len(), self.states.len() * n);
        for (state, slot) in self.states.iter_mut().zip(out.chunks_mut(n)) {
            if state.is_terminal() {
                slot.copy_from_slice(&scoring::final_scores(state));
            } else {
                slot.fill(0);
            }
        }
    }

    /// Every seat's tickets, as of now: [`TICKET_NOT_HELD`], [`TICKET_OPEN`] or
    /// [`TICKET_COMPLETE`], `len() * n_players * n_tickets` bytes. The auxiliary targets:
    /// at a finished game, which of my tickets were completed; at any time, which tickets
    /// my opponents really hold.
    pub fn ticket_status(&mut self, out: &mut [u8]) {
        let n = self.states[0].n_players();
        let t = self.game.board.n_tickets;
        assert_eq!(out.len(), self.states.len() * n * t);
        for (state, slot) in self.states.iter_mut().zip(out.chunks_mut(n * t)) {
            slot.fill(TICKET_NOT_HELD);
            for seat in 0..n {
                for ticket in state.tickets_of(seat) {
                    let ticket = usize::from(ticket);
                    slot[seat * t + ticket] = if state.ticket_complete(seat, ticket) {
                        TICKET_COMPLETE
                    } else {
                        TICKET_OPEN
                    };
                }
            }
        }
    }

    /// Write every environment's observation for the acting seat into `out`.
    ///
    /// `out` is environment-major: `obs_size()` floats for each, or for none of them the `claims`
    /// ([`obs::width`]). Parallel because the encoder is the expensive part of a training step by
    /// a wide margin.
    pub fn observe_current(&mut self, out: &mut [f32]) {
        let width = self.width_of(out);
        self.states
            .par_iter()
            .zip(self.caches.par_iter_mut())
            .zip(out.par_chunks_mut(width))
            .for_each(|((state, cache), slot)| {
                let player = state.current_player() as usize;
                obs::encode_cached(state, player, slot, cache);
            });
    }

    /// [`Self::observe_current`] from a fixed seat's point of view.
    pub fn observe_seat(&mut self, player: usize, out: &mut [f32]) {
        let width = self.width_of(out);
        self.states
            .par_iter()
            .zip(self.caches.par_iter_mut())
            .zip(out.par_chunks_mut(width))
            .for_each(|((state, cache), slot)| obs::encode_cached(state, player, slot, cache));
    }

    /// How many floats of `out` each environment gets.
    fn width_of(&self, out: &[f32]) -> usize {
        obs::width(self.game.board.name, self.states.len(), out.len()).expect("a buffer that fits")
    }

    /// Floats per environment in [`VecEnv::observe_hidden`].
    pub fn hidden_size(&self) -> usize {
        (self.game.cfg.n_players - 1) * obs::private_range(self.game.board.name).len()
    }

    /// Write what the acting seat cannot see of the others into `out`, `len() * hidden_size()`
    /// floats: each opponent's cards and tickets ([`obs::private_range`]) as its own
    /// observation shows them, whoever acts next first.
    ///
    /// For a value network in training. Nothing that chooses a move may read it.
    pub fn observe_hidden(&mut self, out: &mut [f32]) {
        let hidden = self.hidden_size();
        assert_eq!(out.len(), self.states.len() * hidden);
        let private = obs::private_range(self.game.board.name);
        let obs_size = self.obs_size;
        self.states
            .par_iter()
            .zip(self.caches.par_iter_mut())
            .zip(out.par_chunks_mut(hidden))
            .for_each_init(
                || vec![0.0f32; obs_size],
                |scratch, ((state, cache), slot)| {
                    let (me, n) = (usize::from(state.current_player()), state.n_players());
                    for (i, part) in slot.chunks_mut(private.len()).enumerate() {
                        obs::encode_private_cached(state, (me + 1 + i) % n, scratch, cache);
                        part.copy_from_slice(&scratch[private.clone()]);
                    }
                },
            );
    }

    /// Encoder-cache lookups so far across every environment, as (hits, misses).
    pub fn encoder_cache_stats(&self) -> (u64, u64) {
        self.caches
            .iter()
            .fold((0, 0), |(h, m), c| (h + c.hits(), m + c.misses()))
    }

    /// Write every environment's legal-action mask into `out`, `len() * n_actions()` bytes.
    pub fn legal_masks(&self, out: &mut [u8]) {
        assert_eq!(out.len(), self.states.len() * self.n_actions);
        self.states
            .par_iter()
            .zip(out.par_chunks_mut(self.n_actions))
            .for_each(|(state, slot)| {
                if state.is_terminal() {
                    slot.fill(0);
                } else {
                    state.legal_action_mask(slot);
                }
            });
    }

    pub fn current_players(&self, out: &mut [u8]) {
        assert_eq!(out.len(), self.states.len());
        for (slot, state) in out.iter_mut().zip(&self.states) {
            *slot = state.current_player();
        }
    }

    pub fn terminal_flags(&self, out: &mut [u8]) {
        assert_eq!(out.len(), self.states.len());
        for (slot, state) in out.iter_mut().zip(&self.states) {
            *slot = u8::from(state.is_terminal());
        }
    }
}

/// One environment's scripted seats move until its game is over or a learner is to move.
fn advance(
    state: &mut State,
    agents: &mut [Option<Heuristic>],
    coverage: &mut [Coverage],
    decisions: &mut u32,
) {
    if agents.is_empty() {
        return;
    }
    while !state.is_terminal() {
        let seat = usize::from(state.current_player());
        let Some(agent) = agents[seat].as_mut() else {
            break;
        };
        let action = agent.act(state);
        coverage[seat].record(state, action);
        *decisions += 1;
        state.step(action).expect("a heuristic plays legal moves");
    }
}

// ---------------------------------------------------------------------------
// Rollouts -- what the benchmarks measure
// ---------------------------------------------------------------------------

/// What a batch of random playouts cost.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RolloutStats {
    pub games: u64,
    pub steps: u64,
}

/// Play `games` uniformly-random games entirely inside Rust, single-threaded.
///
/// The point of running the whole rollout in one call is to measure **the engine** rather
/// than the FFI boundary. A Python-driven loop pays a few microseconds per step in call
/// overhead, which on a sub-microsecond engine is the only thing the number would measure.
/// Both figures are worth having and `ttr bench` reports them separately.
pub fn random_playouts(game: &Game, games: u64, base_seed: u64) -> RolloutStats {
    let mut steps = 0u64;
    let mut scratch = Vec::new();
    for i in 0..games {
        let seed = base_seed + i;
        let mut state = game.new_initial_state(seed);
        let mut rng = policy_stream(seed);
        while !state.is_terminal() {
            let Some(action) = state.sample_legal_into(&mut rng, &mut scratch) else {
                break;
            };
            state.step(action).expect("sampled from the legal set");
            steps += 1;
        }
    }
    RolloutStats { games, steps }
}

/// [`random_playouts`] spread over a rayon pool sized to the performance cores.
pub fn random_playouts_parallel(
    game: &Game,
    games: u64,
    base_seed: u64,
    threads: usize,
) -> RolloutStats {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build()
        .expect("building a rayon pool");
    pool.install(|| {
        (0..games)
            .into_par_iter()
            .map(|i| random_playouts(game, 1, base_seed + i))
            .reduce(RolloutStats::default, |a, b| RolloutStats {
                games: a.games + b.games,
                steps: a.steps + b.steps,
            })
    })
}

/// The policy stream a benchmark rollout draws from.
///
/// Named `"bench"` to match `ticket_to_ride.cli.cmd_bench`, so the two engines play the
/// *same* random games and the comparison is like for like rather than one engine having
/// drawn an easier set of positions.
fn policy_stream(seed: u64) -> Pcg32 {
    stream(seed, &[Part::Str("bench")])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::RuleConfig;

    fn game(map: &str, n: usize) -> Game {
        Game::new(RuleConfig::new(map, n).unwrap()).unwrap()
    }

    #[test]
    fn ttr_threads_overrides_detection_only_when_it_is_a_positive_count() {
        assert_eq!(threads_from(Some("16"), || 3), 16);
        assert_eq!(threads_from(Some(" 4\n"), || 3), 4);
        for ignored in [None, Some(""), Some("0"), Some("-2"), Some("all")] {
            assert_eq!(threads_from(ignored, || 3), 3, "{ignored:?}");
        }
    }

    #[test]
    fn a_batch_steps_every_environment() {
        let g = game("usa", 2);
        let mut env = VecEnv::new(g, 8, 100);
        let mut mask = vec![0u8; env.len() * env.n_actions()];
        env.legal_masks(&mut mask);

        // Take each environment's lowest legal action.
        let actions: Vec<u16> = (0..env.len())
            .map(|i| {
                let row = &mask[i * env.n_actions()..(i + 1) * env.n_actions()];
                row.iter().position(|&m| m == 1).expect("a legal action") as u16
            })
            .collect();
        let before: Vec<u64> = env.states().iter().map(|s| s.state_hash()).collect();
        env.step(&actions).expect("legal actions");
        let after: Vec<u64> = env.states().iter().map(|s| s.state_hash()).collect();
        assert!(
            before.iter().zip(&after).all(|(a, b)| a != b),
            "some environment did not advance"
        );
    }

    #[test]
    fn the_batch_matches_one_env_stepped_alone() {
        // The whole reason to batch is throughput, not different behaviour. Environment i
        // of a batch must be bit-identical to the same seed run on its own.
        let g = game("mini", 3);
        let mut env = VecEnv::new(g.clone(), 4, 7);
        let mut singles: Vec<State> = (0..4).map(|i| g.new_initial_state(7 + i)).collect();

        let mut rng = policy_stream(999);
        let mut scratch = Vec::new();
        for _ in 0..30 {
            let actions: Vec<u16> = env
                .states()
                .iter()
                .map(|s| {
                    if s.is_terminal() {
                        0
                    } else {
                        s.sample_legal_into(&mut rng, &mut scratch).unwrap()
                    }
                })
                .collect();
            env.step(&actions).unwrap();
            for (single, &action) in singles.iter_mut().zip(&actions) {
                if !single.is_terminal() {
                    single.step(action).unwrap();
                }
            }
            for (i, (a, b)) in env.states().iter().zip(&singles).enumerate() {
                assert_eq!(a.state_hash(), b.state_hash(), "env {i} diverged from solo");
            }
        }
    }

    #[test]
    fn the_hidden_view_is_each_opponents_own_cards_and_tickets() {
        for (map, n) in [("usa", 2), ("mini", 3)] {
            let g = game(map, n);
            let mut env = VecEnv::new(g, 6, 90);
            let mut rng = policy_stream(5);
            let private = obs::private_range(map);
            let mut hidden = vec![0.0f32; env.len() * env.hidden_size()];
            let mut whole = vec![0.0f32; env.obs_size()];
            for _ in 0..80 {
                env.observe_hidden(&mut hidden);
                for (state, slot) in env.states().iter().zip(hidden.chunks(hidden.len() / 6)) {
                    let me = usize::from(state.current_player());
                    for (i, part) in slot.chunks(private.len()).enumerate() {
                        obs::encode(state, (me + 1 + i) % n, &mut whole);
                        assert_eq!(part, &whole[private.clone()]);
                    }
                }
                let actions: Vec<u16> = env
                    .states()
                    .iter()
                    .map(|s| s.sample_legal(&mut rng).unwrap_or(0))
                    .collect();
                env.step(&actions).unwrap();
            }
        }
    }

    #[test]
    fn a_batch_carries_on_from_given_positions() {
        // What a search does: copies of positions from anywhere in a game, played out side by
        // side, must go where each would have gone alone and look the same on the way.
        let g = game("usa", 2);
        let mut rng = policy_stream(31);
        let mut singles: Vec<State> = [3, 60, 0, 110]
            .iter()
            .zip([40, 12, 77, 12])
            .map(|(&moves, seed)| {
                let mut state = g.new_initial_state(seed);
                for _ in 0..moves {
                    state.step(state.sample_legal(&mut rng).unwrap()).unwrap();
                }
                state
            })
            .collect();
        let mut env = VecEnv::from_states(g.clone(), singles.clone());
        assert_eq!(env.seeds(), [40, 12, 77, 12]);

        let mut buffer = vec![0.0f32; env.len() * env.obs_size()];
        let mut want = vec![0.0f32; env.obs_size()];
        while !singles.iter().all(State::is_terminal) {
            env.observe_current(&mut buffer);
            for (state, got) in singles.iter().zip(buffer.chunks(want.len())) {
                obs::encode(state, state.current_player() as usize, &mut want);
                assert_eq!(got, &want[..]);
            }
            let actions: Vec<u16> = singles
                .iter()
                .map(|s| s.sample_legal(&mut rng).unwrap_or(0))
                .collect();
            env.step(&actions).unwrap();
            for (single, &action) in singles.iter_mut().zip(&actions) {
                if !single.is_terminal() {
                    single.step(action).unwrap();
                }
            }
            for (a, b) in env.states().iter().zip(&singles) {
                assert_eq!(a.state_hash(), b.state_hash());
            }
        }
        // A finished environment starts a game nobody in the batch has played.
        env.auto_reset();
        assert_eq!(env.seeds(), [78, 79, 80, 81]);
    }

    #[test]
    #[should_panic(expected = "one of the same game")]
    fn a_batch_refuses_a_position_of_another_game() {
        let states = vec![
            game("mini", 2).new_initial_state(1),
            game("mini", 3).new_initial_state(1),
        ];
        let _ = VecEnv::from_states(game("mini", 2), states);
    }

    #[test]
    fn observations_are_written_in_place_and_match_the_single_encoder() {
        let g = game("usa", 2);
        let mut env = VecEnv::new(g, 5, 42);
        let mut buffer = vec![0.0f32; env.len() * env.obs_size()];
        env.observe_current(&mut buffer);

        for i in 0..env.len() {
            let mut want = vec![0.0f32; env.obs_size()];
            let player = env.states()[i].current_player() as usize;
            obs::encode(&env.states()[i], player, &mut want);
            let got = &buffer[i * env.obs_size()..(i + 1) * env.obs_size()];
            assert_eq!(got, &want[..], "env {i}");
        }
    }

    #[test]
    fn cached_observations_match_the_single_encoder_step_after_step() {
        let mut env = VecEnv::new(game("usa", 3), 4, 7);
        let mut buffer = vec![0.0f32; env.len() * env.obs_size()];
        let mut want = vec![0.0f32; env.obs_size()];
        let mut rng = policy_stream(7);
        for _ in 0..300 {
            env.observe_current(&mut buffer);
            for i in 0..env.len() {
                let player = env.states()[i].current_player() as usize;
                obs::encode(&env.states()[i], player, &mut want);
                let got = &buffer[i * env.obs_size()..(i + 1) * env.obs_size()];
                assert_eq!(got, &want[..], "env {i}");
            }
            let actions: Vec<u16> = env
                .states()
                .iter()
                .map(|s| s.sample_legal(&mut rng).unwrap_or(0))
                .collect();
            env.step(&actions).expect("sampled actions are legal");
            env.auto_reset();
        }
        let (hits, misses) = env.encoder_cache_stats();
        assert_eq!(hits + misses, 4 * 300);
        assert!(hits > misses / 2, "{hits} hits, {misses} misses");
    }

    /// Play every env to the end with random learner moves; returns the final hashes.
    fn play_against(seats: &[Seat], seed: u64) -> (VecEnv, Vec<u64>) {
        let mut env = VecEnv::new(game("mini", 2), 6, seed);
        for i in 0..env.len() {
            env.assign(i, seats);
        }
        let mut rng = policy_stream(seed);
        while !env.states().iter().all(State::is_terminal) {
            for state in env.states() {
                if !state.is_terminal() {
                    let seat = usize::from(state.current_player());
                    assert_eq!(seats[seat], Seat::Learner, "Python only sees the learner");
                }
            }
            let actions: Vec<u16> = env
                .states()
                .iter()
                .map(|s| s.sample_legal(&mut rng).unwrap_or(0))
                .collect();
            env.step(&actions).expect("sampled actions are legal");
        }
        let hashes = env.states().iter().map(State::state_hash).collect();
        (env, hashes)
    }

    #[test]
    fn scripted_seats_move_inside_rust_until_the_learner_is_up() {
        for seats in [
            [Seat::Learner, Seat::Scripted(Tier::H1)],
            [Seat::Scripted(Tier::H0), Seat::Learner],
        ] {
            let (mut env, first) = play_against(&seats, 3);
            let (_, again) = play_against(&seats, 3);
            assert_eq!(first, again, "seeded heuristics replay identically");

            let mut returns = vec![0.0f32; env.len() * 2];
            env.returns(&mut returns);
            let mut scores = vec![0i16; env.len() * 2];
            env.final_scores(&mut scores);
            for (i, state) in env.states_mut().iter_mut().enumerate() {
                let want = scoring::returns(state);
                assert_eq!(returns[2 * i..2 * i + 2], [want[0] as f32, want[1] as f32]);
                assert_eq!(&scores[2 * i..2 * i + 2], &scoring::final_scores(state)[..]);
            }
        }
    }

    #[test]
    fn outcomes_read_exactly_like_the_arena_table() {
        // The same agents on the same seeds play the same games, and each is recorded by
        // the arena's own code (`arena::outcome`): one implementation of the table, so a
        // learned agent's games and a heuristic's land in the store alike.
        let g = game("mini", 2);
        let spec = |tier| arena::AgentSpec {
            tier,
            params: HeuristicParams::default(),
            seed: 0,
        };
        let want = arena::run(&g, &[spec(Tier::H2), spec(Tier::H3)], &[0, 1], 50, 4, 1);
        let mut env = VecEnv::new(g, 4, 50);
        for i in 0..env.len() {
            env.assign(i, &[Seat::Scripted(Tier::H2), Seat::Scripted(Tier::H3)]);
        }
        let got = env.outcomes();
        assert_eq!(got.len(), 4, "scripted seats play every game to its end");
        for (i, record) in got {
            let arena = want
                .iter()
                .find(|o| o.block_seed == 50 + i as u64 && o.rotation == 0)
                .expect("the arena played this block");
            let key = |o: &GameOutcome| (o.block_seed, o.turns, o.decisions, o.final_hash);
            assert_eq!(key(&record), key(arena), "env {i}");
            for (a, b) in record.seats.iter().zip(&arena.seats) {
                let row = |s: &arena::SeatOutcome| {
                    (
                        s.agent,
                        s.score,
                        s.rank,
                        s.tickets_kept,
                        s.tickets_made,
                        s.trains_left,
                        s.cards_left,
                        s.routes_claimed,
                        s.longest_bonus,
                        s.coverage,
                    )
                };
                assert_eq!(row(a), row(b), "env {i}");
            }
        }
    }

    #[test]
    fn learner_moves_are_counted_and_a_reset_clears_the_count() {
        let mut env = VecEnv::new(game("mini", 2), 3, 21);
        for i in 0..env.len() {
            env.assign(i, &[Seat::Learner, Seat::Scripted(Tier::H1)]);
        }
        let mut rng = policy_stream(21);
        for round in 0..2 {
            let mut learner_moves = [0u32; 3];
            while !env.states().iter().all(State::is_terminal) {
                let actions: Vec<u16> = env
                    .states()
                    .iter()
                    .enumerate()
                    .map(|(i, s)| match s.sample_legal(&mut rng) {
                        Some(a) => {
                            learner_moves[i] += 1;
                            a
                        }
                        None => 0,
                    })
                    .collect();
                env.step(&actions).unwrap();
            }
            for (i, record) in env.outcomes() {
                let learner = record.seats[0].coverage;
                let scripted = record.seats[1].coverage;
                assert_eq!(
                    learner.decisions, learner_moves[i],
                    "round {round}, env {i}"
                );
                assert_eq!(learner.decisions + scripted.decisions, record.decisions);
                assert!(
                    learner.keep >= 1 && scripted.keep >= 1,
                    "both keep opening tickets"
                );
            }
            assert_eq!(env.auto_reset(), 3);
        }
    }

    #[test]
    fn an_assignment_survives_reset() {
        let mut env = VecEnv::new(game("mini", 2), 1, 9);
        env.assign(0, &[Seat::Scripted(Tier::H1), Seat::Learner]);
        let mut rng = policy_stream(9);
        for _ in 0..3 {
            while !env.states()[0].is_terminal() {
                assert_eq!(env.states()[0].current_player(), 1);
                let action = env.states()[0].sample_legal(&mut rng).unwrap();
                env.step(&[action]).unwrap();
            }
            assert_eq!(env.auto_reset(), 1);
        }
    }

    #[test]
    fn returns_and_ticket_status_report_unfinished_games_as_such() {
        let mut env = VecEnv::new(game("mini", 2), 2, 4);
        let mut returns = vec![1.0f32; 4];
        env.returns(&mut returns);
        assert!(returns.iter().all(|&r| r == 0.0));

        let t = env.game.board.n_tickets;
        let mut status = vec![9u8; 2 * 2 * t];
        env.ticket_status(&mut status);
        for (i, state) in env.states_mut().iter_mut().enumerate() {
            for seat in 0..2 {
                let held = state.tickets_of(seat);
                for ticket in 0..t {
                    let got = status[(i * 2 + seat) * t + ticket];
                    if held.contains(&(ticket as u8)) {
                        let done = state.ticket_complete(seat, ticket);
                        assert_eq!(got, if done { TICKET_COMPLETE } else { TICKET_OPEN });
                    } else {
                        assert_eq!(got, TICKET_NOT_HELD);
                    }
                }
            }
        }
    }

    #[test]
    fn a_terminal_environment_has_an_empty_mask_and_is_not_stepped() {
        let g = game("mini", 2);
        let mut env = VecEnv::new(g, 2, 3);
        // Drive env 0 to the end.
        let mut rng = policy_stream(3);
        let mut scratch = Vec::new();
        while !env.states()[0].is_terminal() {
            let a = env.states()[0]
                .sample_legal_into(&mut rng, &mut scratch)
                .unwrap();
            let b = if env.states()[1].is_terminal() {
                0
            } else {
                env.states()[1]
                    .sample_legal_into(&mut rng, &mut scratch)
                    .unwrap()
            };
            env.step(&[a, b]).unwrap();
        }
        let mut mask = vec![1u8; env.len() * env.n_actions()];
        env.legal_masks(&mut mask);
        assert!(mask[..env.n_actions()].iter().all(|&m| m == 0));

        // Stepping a finished environment is a no-op, not an error. Env 1 is still live,
        // so it needs a genuinely legal action -- handing every environment a placeholder
        // would be testing that the *batch* tolerates an illegal action, which it must not.
        let hash = env.states()[0].state_hash();
        let live = if env.states()[1].is_terminal() {
            0
        } else {
            env.states()[1]
                .sample_legal_into(&mut rng, &mut scratch)
                .unwrap()
        };
        env.step(&[0, live]).unwrap();
        assert_eq!(
            env.states()[0].state_hash(),
            hash,
            "a finished environment was stepped"
        );
    }

    #[test]
    fn auto_reset_gives_every_environment_a_fresh_unused_seed() {
        let g = game("mini", 2);
        let mut env = VecEnv::new(g, 3, 0);
        let original: Vec<u64> = env.seeds().to_vec();
        let mut rng = policy_stream(11);
        let mut scratch = Vec::new();
        while !env.states()[0].is_terminal() {
            let actions: Vec<u16> = env
                .states()
                .iter()
                .map(|s| {
                    if s.is_terminal() {
                        0
                    } else {
                        s.sample_legal_into(&mut rng, &mut scratch).unwrap()
                    }
                })
                .collect();
            env.step(&actions).unwrap();
        }
        assert!(env.auto_reset() >= 1);
        for (i, seed) in env.seeds().iter().enumerate() {
            if env.states()[i].turn == 0 && *seed != original[i] {
                assert!(!original.contains(seed), "a reset reused seed {seed}");
            }
        }
    }

    #[test]
    fn rollouts_are_deterministic_and_seed_addressable() {
        let g = game("usa", 2);
        let a = random_playouts(&g, 3, 0);
        let b = random_playouts(&g, 3, 0);
        assert_eq!(a, b);
        assert!(a.games == 3 && a.steps > 0);
        // Parallel and serial must agree on totals: the seeds are the same games.
        let p = random_playouts_parallel(&g, 3, 0, 2);
        assert_eq!(a, p, "parallel rollouts played different games");
    }
}
