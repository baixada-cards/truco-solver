//! Match-level strategy evaluation — plan 87 Phase 1.
//!
//! [`simulate`](crate::simulate) plays independent *hands*; a tournament needs
//! *matches* (first to 12), and it needs them cheap. This module adds the three
//! things that make a strategy comparison affordable:
//!
//! 1. **Match play** — [`play_match`], first-to-N with alternating dealer and a
//!    seeded deal stream.
//! 2. **Mirrored deals** — [`play_mirrored_pair`] replays the same deal
//!    sequence with the seats swapped, so card luck largely cancels within the
//!    pair instead of having to be averaged away across thousands of matches.
//! 3. **Sequential testing** — [`Sprt`] stops as soon as the evidence is
//!    decisive, which is most of the time. Lopsided matchups end in a handful
//!    of pairs; only genuine near-ties pay for a long run.
//!
//! Every decision can be recorded ([`DecisionRecord`]) for offline q-loss
//! scoring; see [`crate::q_loss`].
//!
//! Nothing here knows about LLMs. Anything implementing [`Strategy`] plays.

use rand::rngs::StdRng;
use rand::{Rng, RngExt, SeedableRng};
use truco_engine::{Player, Score};

use crate::abstraction::{enumerate_deals, AbstractDeal, TurnupClass};
use crate::game_tree::TraversalState;
use crate::info_set::{AbstractAction, InfoSetKey};
use crate::strategy::Strategy;

/// Standard truco target: first side to 12 points wins the match.
pub const DEFAULT_TARGET_POINTS: u8 = 12;

/// Safety limit on hands per match. A first-to-12 match runs ~10-15 hands;
/// this only fires if a strategy pair somehow stops scoring.
pub const DEFAULT_MAX_HANDS: u32 = 400;

/// Derives the play RNG seed from the deal seed so that mirrored matches share
/// deals without also sharing the strategies' sampling stream by accident.
const PLAY_SEED_SALT: u64 = 0x9E37_79B9_7F4A_7C15;

/// Match rules.
#[derive(Clone, Copy, Debug)]
pub struct MatchConfig {
    pub target_points: u8,
    pub max_hands: u32,
}

impl Default for MatchConfig {
    fn default() -> Self {
        Self {
            target_points: DEFAULT_TARGET_POINTS,
            max_hands: DEFAULT_MAX_HANDS,
        }
    }
}

/// Pre-enumerated deals, keyed by turnup class.
///
/// Enumeration is the expensive part of setting up a run, so build this once
/// and share it across every match in a tournament.
pub struct DealTable {
    classes: Vec<(TurnupClass, Vec<AbstractDeal>)>,
}

impl DealTable {
    pub fn new() -> Self {
        Self {
            classes: TurnupClass::all()
                .iter()
                .map(|tc| (*tc, enumerate_deals(tc)))
                .collect(),
        }
    }

    /// Draw a turnup class and deal, each weighted by its real frequency.
    fn draw(&self, rng: &mut impl Rng) -> (TurnupClass, &AbstractDeal) {
        let (tc, deals) = pick_weighted(rng, &self.classes, |(tc, _)| tc.weight());
        let deal = pick_weighted(rng, deals, |d| d.weight);
        (*tc, deal)
    }
}

impl Default for DealTable {
    fn default() -> Self {
        Self::new()
    }
}

/// Pick an element with probability proportional to `weight`. Falls back to the
/// last element, which absorbs floating-point drift in the weight sum.
fn pick_weighted<'a, T>(rng: &mut impl Rng, items: &'a [T], weight: impl Fn(&T) -> f64) -> &'a T {
    let r: f64 = rng.random();
    let mut cumulative = 0.0;
    for item in items {
        cumulative += weight(item);
        if r < cumulative {
            return item;
        }
    }
    items
        .last()
        .expect("weighted pick requires a non-empty set")
}

/// One decision by one player, in a form the q-loss scorer can consume without
/// re-simulating anything.
#[derive(Clone, Debug)]
pub struct DecisionRecord {
    /// 0-based hand index within the match.
    pub hand: u32,
    pub player: Player,
    pub info_set_key: InfoSetKey,
    pub legal_actions: Vec<AbstractAction>,
    pub chosen: AbstractAction,
}

/// How a match ended.
#[derive(Clone, Debug)]
pub struct MatchOutcome {
    /// `None` when the match hit `max_hands` without either side reaching the
    /// target, or when a hand could not be simulated.
    pub winner: Option<Player>,
    pub hands_played: u32,
    pub score: Score,
}

impl MatchOutcome {
    /// Did `player` win? Unfinished matches count as a win for nobody.
    pub fn won_by(&self, player: Player) -> bool {
        self.winner == Some(player)
    }
}

/// Play one match. `deal_rng` drives the cards, `play_rng` drives the
/// strategies' own randomization; keeping them separate is what lets a mirrored
/// replay reuse the deals without reusing the strategy sampling.
pub fn play_match(
    deals: &DealTable,
    seat_0: &dyn Strategy,
    seat_1: &dyn Strategy,
    first_dealer: Player,
    config: &MatchConfig,
    deal_rng: &mut impl Rng,
    play_rng: &mut impl Rng,
    mut recorder: Option<&mut Vec<DecisionRecord>>,
) -> MatchOutcome {
    let mut score = Score { zero: 0, one: 0 };
    let mut hands_played = 0;

    while hands_played < config.max_hands {
        if score.zero >= config.target_points {
            return MatchOutcome {
                winner: Some(0),
                hands_played,
                score,
            };
        }
        if score.one >= config.target_points {
            return MatchOutcome {
                winner: Some(1),
                hands_played,
                score,
            };
        }

        let (tc, deal) = deals.draw(deal_rng);
        let dealer = if hands_played % 2 == 0 {
            first_dealer
        } else {
            1 - first_dealer
        };

        let Ok(state) = TraversalState::from_deal(dealer, score.clone(), tc, deal) else {
            // A deal that cannot be played invalidates the match. Silently
            // resampling would change the paired deal stream.
            break;
        };

        let Some((winner, value)) = play_hand(
            seat_0,
            seat_1,
            &state,
            hands_played,
            play_rng,
            recorder.as_deref_mut(),
        ) else {
            break;
        };

        match winner {
            0 => score.zero = score.zero.saturating_add(value),
            _ => score.one = score.one.saturating_add(value),
        }
        hands_played += 1;
    }

    let winner = if score.zero >= config.target_points {
        Some(0)
    } else if score.one >= config.target_points {
        Some(1)
    } else {
        None
    };
    MatchOutcome {
        winner,
        hands_played,
        score,
    }
}

/// Play one hand, optionally recording every decision.
///
/// This mirrors [`crate::simulate::simulate_hand`] but threads a recorder
/// through; the sampled action is only known here, inside the loop, which is
/// why recording cannot live behind the [`Strategy`] trait.
fn play_hand(
    seat_0: &dyn Strategy,
    seat_1: &dyn Strategy,
    state: &TraversalState,
    hand: u32,
    rng: &mut impl Rng,
    mut recorder: Option<&mut Vec<DecisionRecord>>,
) -> Option<(Player, u8)> {
    let mut current = state.clone();
    let mut steps = 0;
    let max_steps = 100;

    while !current.is_terminal() {
        if steps > max_steps {
            return None;
        }
        steps += 1;

        let player = current.engine.current_player()?;
        let actions = current.abstract_legal_actions().ok()?;
        if actions.is_empty() {
            return None;
        }

        let info_set = current.current_info_set()?;
        let strategy: &dyn Strategy = if player == 0 { seat_0 } else { seat_1 };
        let action = strategy
            .action_probabilities(&info_set, &actions)
            .sample(rng);

        if let Some(records) = recorder.as_deref_mut() {
            records.push(DecisionRecord {
                hand,
                player,
                info_set_key: info_set.key(),
                legal_actions: actions.to_vec(),
                chosen: action,
            });
        }

        current = current.apply_abstract_action(action).ok()?;
    }

    Some((current.hand_winner()?, current.hand_value()))
}

/// A mirrored pair: the same deals played twice with the seats swapped.
#[derive(Clone, Debug)]
pub struct PairOutcome {
    pub match_a: MatchOutcome,
    pub match_b: MatchOutcome,
}

impl PairOutcome {
    /// Finished matches won by strategy A across the pair.
    pub fn a_match_wins(&self) -> u8 {
        u8::from(self.match_a.won_by(0)) + u8::from(self.match_b.won_by(1))
    }

    /// A's share of a complete pair in `[0, 1]`. An unfinished match means
    /// the whole pair is unavailable as an SPRT observation.
    pub fn a_score(&self) -> Option<f64> {
        if self.match_a.winner.is_none() || self.match_b.winner.is_none() {
            return None;
        }
        Some(f64::from(self.a_match_wins()) / 2.0)
    }
}

/// Play `strat_a` against `strat_b` twice on the same deals, swapping seats.
///
/// Both matches deal from `seed`, so the pair sees identical cards; each
/// strategy therefore holds each side of every deal exactly once, and the
/// dealer advantage cancels within the pair.
pub fn play_mirrored_pair(
    deals: &DealTable,
    strat_a: &dyn Strategy,
    strat_b: &dyn Strategy,
    seed: u64,
    config: &MatchConfig,
) -> PairOutcome {
    let match_a = play_match(
        deals,
        strat_a,
        strat_b,
        0,
        config,
        &mut StdRng::seed_from_u64(seed),
        &mut StdRng::seed_from_u64(seed ^ PLAY_SEED_SALT),
        None,
    );
    let match_b = play_match(
        deals,
        strat_b,
        strat_a,
        0,
        config,
        &mut StdRng::seed_from_u64(seed),
        &mut StdRng::seed_from_u64(seed ^ PLAY_SEED_SALT),
        None,
    );
    PairOutcome { match_a, match_b }
}

/// Sequential probability ratio test over bounded observations.
///
/// H0: the true mean is `p0`. H1: it is `p1`. Observations are pair scores in
/// `[0, 1]`, not raw match results, because the two matches inside a mirrored
/// pair share their deals and are therefore *not* independent — feeding them in
/// separately would understate the variance and stop too early.
///
/// The log-likelihood ratio uses the normal approximation for bounded variables
/// (the generalized SPRT used by chess engine testing), with the variance
/// estimated from the observations themselves:
///
/// ```text
/// LLR ≈ n · (p1 − p0) · (mean − (p0 + p1)/2) / variance
/// ```
///
/// A perfectly one-sided run has zero sample variance, which would make the LLR
/// infinite after a single pair. [`SprtConfig::min_observations`] and
/// [`MIN_VARIANCE`] together keep such a run honest while still letting it stop
/// quickly — which is the expected shape against the floor baseline.
#[derive(Clone, Copy, Debug)]
pub struct SprtConfig {
    /// Null hypothesis mean (typically 0.5 — no edge).
    pub p0: f64,
    /// Alternative hypothesis mean (the smallest edge worth detecting).
    pub p1: f64,
    /// Type I error rate.
    pub alpha: f64,
    /// Type II error rate.
    pub beta: f64,
    /// Never decide before this many observations, however lopsided.
    pub min_observations: u64,
}

/// Variance floor for the LLR. Keeps the stopping rule finite when all
/// observations are identical.
pub const MIN_VARIANCE: f64 = 1e-4;

impl Default for SprtConfig {
    /// 0.50 vs 0.55 at 5% error rates: "is this strategy at least a 55/45
    /// favorite?", the smallest edge the sample-size table calls affordable.
    fn default() -> Self {
        Self {
            p0: 0.5,
            p1: 0.55,
            alpha: 0.05,
            beta: 0.05,
            min_observations: 16,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SprtStatus {
    /// Not enough evidence yet.
    Continue,
    /// H0 accepted: no edge of the size we were looking for.
    AcceptH0,
    /// H1 accepted: the edge is real.
    AcceptH1,
    /// Comparison stopped because at least one match did not finish.
    Incomplete,
}

/// Running SPRT state.
#[derive(Clone, Debug)]
pub struct Sprt {
    config: SprtConfig,
    n: u64,
    sum: f64,
    sum_sq: f64,
}

impl Sprt {
    pub fn new(config: SprtConfig) -> Self {
        Self {
            config,
            n: 0,
            sum: 0.0,
            sum_sq: 0.0,
        }
    }

    pub fn observe(&mut self, score: f64) {
        self.n += 1;
        self.sum += score;
        self.sum_sq += score * score;
    }

    pub fn observations(&self) -> u64 {
        self.n
    }

    pub fn mean(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.sum / self.n as f64
        }
    }

    /// Observed sample variance, reported as zero with fewer than two samples.
    pub fn observed_variance(&self) -> f64 {
        if self.n < 2 {
            return 0.0;
        }
        let n = self.n as f64;
        let mean = self.mean();
        let var = (self.sum_sq - n * mean * mean) / (n - 1.0);
        var.max(0.0)
    }

    /// Variance used by the LLR, floored at [`MIN_VARIANCE`].
    pub fn variance(&self) -> f64 {
        self.observed_variance().max(MIN_VARIANCE)
    }

    /// Lower stopping boundary — cross it and H0 is accepted.
    pub fn lower_bound(&self) -> f64 {
        (self.config.beta / (1.0 - self.config.alpha)).ln()
    }

    /// Upper stopping boundary — cross it and H1 is accepted.
    pub fn upper_bound(&self) -> f64 {
        ((1.0 - self.config.beta) / self.config.alpha).ln()
    }

    pub fn llr(&self) -> f64 {
        if self.n == 0 {
            return 0.0;
        }
        let c = &self.config;
        let midpoint = (c.p0 + c.p1) / 2.0;
        self.n as f64 * (c.p1 - c.p0) * (self.mean() - midpoint) / self.variance()
    }

    pub fn status(&self) -> SprtStatus {
        if self.n < self.config.min_observations {
            return SprtStatus::Continue;
        }
        let llr = self.llr();
        if llr >= self.upper_bound() {
            SprtStatus::AcceptH1
        } else if llr <= self.lower_bound() {
            SprtStatus::AcceptH0
        } else {
            SprtStatus::Continue
        }
    }
}

/// Outcome of a sequential mirrored-deal comparison.
#[derive(Clone, Debug)]
pub struct SprtRun {
    /// All attempted pairs, including an incomplete final pair if any.
    pub pairs_played: u64,
    /// Complete paired observations included in the reported statistics.
    pub pairs_observed: u64,
    /// Wins from complete pairs only.
    pub a_match_wins: u64,
    pub b_match_wins: u64,
    /// Matches that failed to reach the target in the incomplete final pair.
    pub unfinished_matches: u64,
    pub status: SprtStatus,
    pub llr: f64,
    /// Mean of A's complete pair scores. Zero when no pair was observed.
    pub mean_pair_score: f64,
    /// Raw sample variance of the paired observations.
    pub pair_variance: f64,
    /// Floored variance used for the sequential stopping rule.
    pub stopping_variance: f64,
    /// Variance of the *unpaired* results from complete pairs. The ratio
    /// against `pair_variance` is the realized benefit of mirroring, measured
    /// rather than assumed.
    pub match_variance: f64,
}

impl SprtRun {
    /// Realized variance reduction from mirroring: unpaired variance divided by
    /// paired variance, both expressed per match. Above 1.0 means mirroring
    /// helped. `None` when the paired variance is degenerate.
    pub fn variance_reduction(&self) -> Option<f64> {
        // At N pairs, the paired mean has variance pair_variance / N.
        // The independent-match estimate uses 2N trials, so its variance
        // would be match_variance / (2N).
        let paired_per_match = self.pair_variance * 2.0;
        if paired_per_match <= 0.0 || self.match_variance <= 0.0 {
            // A perfectly one-sided run has no variance on either footing, so
            // the ratio is undefined rather than zero. Reporting 0.0 there
            // would read as "mirroring hurt", which is not what happened.
            return None;
        }
        Some(self.match_variance / paired_per_match)
    }
}

/// Run mirrored pairs until the SPRT decides, `max_pairs` is reached, or a
/// match cannot finish. Any incomplete pair is excluded from both paired and
/// unpaired statistics. The run stops without a verdict in that case because
/// selectively discarding such pairs could bias the comparison.
///
/// Seeds are derived from `base_seed` and the pair index, so a run is fully
/// reproducible and two competitors can be given *the same* deal stream.
pub fn run_mirrored_sprt(
    deals: &DealTable,
    strat_a: &dyn Strategy,
    strat_b: &dyn Strategy,
    sprt: SprtConfig,
    config: &MatchConfig,
    max_pairs: u64,
    base_seed: u64,
) -> SprtRun {
    let mut test = Sprt::new(sprt);
    let mut a_match_wins = 0;
    let mut b_match_wins = 0;
    let mut unfinished_matches = 0;
    let mut pairs_played = 0;
    // Unpaired per-match statistics, tracked purely to measure what mirroring
    // bought us.
    let mut match_n = 0u64;
    let mut match_sum = 0.0;
    let mut match_sum_sq = 0.0;

    for pair_index in 0..max_pairs {
        let outcome = play_mirrored_pair(
            deals,
            strat_a,
            strat_b,
            base_seed.wrapping_add(pair_index),
            config,
        );
        pairs_played += 1;

        let Some(pair_score) = outcome.a_score() else {
            unfinished_matches = u64::from(outcome.match_a.winner.is_none())
                + u64::from(outcome.match_b.winner.is_none());
            break;
        };

        for (m, a_seat) in [(&outcome.match_a, 0), (&outcome.match_b, 1)] {
            let a_won = m.won_by(a_seat);
            if a_won {
                a_match_wins += 1;
            } else {
                b_match_wins += 1;
            }
            let score = f64::from(u8::from(a_won));
            match_n += 1;
            match_sum += score;
            match_sum_sq += score * score;
        }

        test.observe(pair_score);
        if test.status() != SprtStatus::Continue {
            break;
        }
    }

    let match_variance = if match_n < 2 {
        0.0
    } else {
        let n = match_n as f64;
        let mean = match_sum / n;
        ((match_sum_sq - n * mean * mean) / (n - 1.0)).max(0.0)
    };

    SprtRun {
        pairs_played,
        pairs_observed: test.observations(),
        a_match_wins,
        b_match_wins,
        unfinished_matches,
        status: if unfinished_matches > 0 {
            SprtStatus::Incomplete
        } else {
            test.status()
        },
        llr: test.llr(),
        mean_pair_score: test.mean(),
        pair_variance: test.observed_variance(),
        stopping_variance: test.variance(),
        match_variance,
    }
}

/// Wilson score interval for a binomial proportion.
///
/// Preferred over the normal approximation because it stays inside `[0, 1]` and
/// behaves at the extremes — which is exactly where the floor baseline lives.
/// `z` is the standard normal quantile: 1.96 for 95%.
pub fn wilson_interval(successes: u64, trials: u64, z: f64) -> (f64, f64) {
    if trials == 0 {
        return (0.0, 1.0);
    }
    let n = trials as f64;
    let p = successes as f64 / n;
    let z2 = z * z;
    let denom = 1.0 + z2 / n;
    let center = p + z2 / (2.0 * n);
    let spread = z * ((p * (1.0 - p) / n) + z2 / (4.0 * n * n)).sqrt();
    (
        ((center - spread) / denom).max(0.0),
        ((center + spread) / denom).min(1.0),
    )
}

/// 95% Wilson interval.
pub fn wilson_interval_95(successes: u64, trials: u64) -> (f64, f64) {
    wilson_interval(successes, trials, 1.96)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strategy::{PureStrategy, UniformRandomStrategy};

    fn short_match() -> MatchConfig {
        // Shorter than a real first-to-12 so the suite stays quick; every
        // property under test is independent of the target.
        MatchConfig {
            target_points: 4,
            ..MatchConfig::default()
        }
    }

    /// The floor baseline's one exact invariant: it folds every raise, so
    /// against a relentless raiser it scores nothing, ever, from either seat.
    /// Any point here is a harness bug, not a lucky deal.
    #[test]
    fn floor_baseline_scores_zero_against_a_raiser() {
        let deals = DealTable::new();
        let floor = PureStrategy::hide_and_fold();
        let raiser = PureStrategy::always_raise();
        let config = short_match();

        for seed in 0..8 {
            let as_seat_0 = play_match(
                &deals,
                &floor,
                &raiser,
                0,
                &config,
                &mut StdRng::seed_from_u64(seed),
                &mut StdRng::seed_from_u64(seed + 1000),
                None,
            );
            assert_eq!(
                as_seat_0.score.zero, 0,
                "hide_and_fold scored {} against a raiser at seed {}",
                as_seat_0.score.zero, seed,
            );
            assert_eq!(as_seat_0.winner, Some(1));

            let as_seat_1 = play_match(
                &deals,
                &raiser,
                &floor,
                1,
                &config,
                &mut StdRng::seed_from_u64(seed),
                &mut StdRng::seed_from_u64(seed + 2000),
                None,
            );
            assert_eq!(as_seat_1.score.one, 0);
            assert_eq!(as_seat_1.winner, Some(0));
        }
    }

    /// Against an opponent that never raises the floor is crushed but *not*
    /// shut out: hiding is unavailable whenever it responds, so a retained
    /// strong card occasionally takes a hand. This test pins the real rate down
    /// so a future change to the abstraction's dominance pruning shows up here
    /// rather than silently shifting the floor of every comparison.
    #[test]
    fn floor_baseline_is_crushed_but_not_shut_out_by_open_play() {
        let deals = DealTable::new();
        let floor = PureStrategy::hide_and_fold();
        let open = PureStrategy::strongest_face_up();

        let mut floor_matches_won = 0;
        let total = 24;
        for seed in 0..total {
            let outcome = play_match(
                &deals,
                &floor,
                &open,
                0,
                &short_match(),
                &mut StdRng::seed_from_u64(seed),
                &mut StdRng::seed_from_u64(seed + 1000),
                None,
            );
            if outcome.won_by(0) {
                floor_matches_won += 1;
            }
        }
        assert_eq!(
            floor_matches_won, 0,
            "the floor should not win whole matches against open play",
        );

        let (_, hi) = wilson_interval_95(floor_matches_won, total);
        assert!(hi < 0.15, "upper bound on the floor's match rate: {hi}");
    }

    #[test]
    fn mirrored_self_play_always_splits_the_pair() {
        // Both seats hold the same deterministic strategy, so the mirrored
        // match is the identical game: whoever wins match A wins match B from
        // the other seat, and the pair must split exactly 1-1. This is the
        // invariant that proves the two matches really see the same deals.
        let deals = DealTable::new();
        let strat = PureStrategy::strongest_face_up();
        let config = short_match();

        for seed in 0..6 {
            let pair = play_mirrored_pair(&deals, &strat, &strat, seed, &config);
            assert_eq!(
                pair.a_match_wins(),
                1,
                "self-play pair at seed {} did not split: A={:?} B={:?}",
                seed,
                pair.match_a.winner,
                pair.match_b.winner,
            );
        }
    }

    #[test]
    fn mirrored_pair_is_reproducible() {
        let deals = DealTable::new();
        let a = PureStrategy::greedy();
        let b = UniformRandomStrategy;
        let config = short_match();

        let first = play_mirrored_pair(&deals, &a, &b, 42, &config);
        let second = play_mirrored_pair(&deals, &a, &b, 42, &config);
        assert_eq!(first.a_match_wins(), second.a_match_wins());
        assert_eq!(first.match_a.score, second.match_a.score);
        assert_eq!(first.match_b.score, second.match_b.score);
    }

    #[test]
    fn sprt_rejects_the_floor_baseline_quickly() {
        let deals = DealTable::new();
        let floor = PureStrategy::hide_and_fold();
        let raiser = PureStrategy::always_raise();
        let config = short_match();

        let run = run_mirrored_sprt(
            &deals,
            &floor,
            &raiser,
            SprtConfig::default(),
            &config,
            200,
            1,
        );
        assert_eq!(run.status, SprtStatus::AcceptH0);
        assert_eq!(run.a_match_wins, 0);
        assert_eq!(run.mean_pair_score, 0.0);
        assert_eq!(
            run.pairs_played,
            SprtConfig::default().min_observations,
            "a hopeless matchup should stop at the earliest permitted point",
        );
    }

    #[test]
    fn sprt_confirms_a_real_edge() {
        let deals = DealTable::new();
        let raiser = PureStrategy::always_raise();
        let floor = PureStrategy::hide_and_fold();
        let config = short_match();

        let run = run_mirrored_sprt(
            &deals,
            &raiser,
            &floor,
            SprtConfig::default(),
            &config,
            200,
            1,
        );
        assert_eq!(run.status, SprtStatus::AcceptH1);
        assert_eq!(run.mean_pair_score, 1.0);
    }

    #[test]
    fn decisions_are_recorded_for_both_players() {
        let deals = DealTable::new();
        let a = PureStrategy::greedy();
        let b = UniformRandomStrategy;
        let mut records = Vec::new();

        let outcome = play_match(
            &deals,
            &a,
            &b,
            0,
            &short_match(),
            &mut StdRng::seed_from_u64(3),
            &mut StdRng::seed_from_u64(4),
            Some(&mut records),
        );

        assert!(outcome.hands_played > 0);
        assert!(!records.is_empty());
        assert!(records.iter().any(|r| r.player == 0));
        assert!(records.iter().any(|r| r.player == 1));
        for record in &records {
            assert!(
                record.legal_actions.contains(&record.chosen),
                "recorded a choice outside the legal set",
            );
            assert!(record.hand < outcome.hands_played);
        }
    }

    #[test]
    fn variance_reduction_is_undefined_for_a_one_sided_run() {
        let deals = DealTable::new();
        let floor = PureStrategy::hide_and_fold();
        let raiser = PureStrategy::always_raise();
        let run = run_mirrored_sprt(
            &deals,
            &floor,
            &raiser,
            SprtConfig::default(),
            &short_match(),
            200,
            1,
        );
        // Every match went the same way, so neither footing has any variance;
        // the ratio is undefined, not zero.
        assert_eq!(run.match_variance, 0.0);
        assert_eq!(run.pair_variance, 0.0);
        assert_eq!(run.stopping_variance, MIN_VARIANCE);
        assert_eq!(run.variance_reduction(), None);
    }

    #[test]
    fn split_pairs_report_zero_observed_variance_without_changing_the_stopping_rule() {
        let deals = DealTable::new();
        let strategy = PureStrategy::strongest_face_up();
        let config = SprtConfig::default();
        let run = run_mirrored_sprt(&deals, &strategy, &strategy, config, &short_match(), 200, 1);

        assert_eq!(run.pairs_played, config.min_observations);
        assert_eq!(run.pairs_observed, run.pairs_played);
        assert_eq!(run.mean_pair_score, 0.5);
        assert_eq!(run.pair_variance, 0.0);
        assert_eq!(run.stopping_variance, MIN_VARIANCE);
        assert!(run.match_variance > 0.0);
        assert_eq!(run.variance_reduction(), None);
        assert_eq!(run.status, SprtStatus::AcceptH0);
    }

    #[test]
    fn an_incomplete_pair_has_no_observation_even_if_one_match_finished() {
        let pair = PairOutcome {
            match_a: MatchOutcome {
                winner: Some(0),
                hands_played: 4,
                score: Score { zero: 4, one: 2 },
            },
            match_b: MatchOutcome {
                winner: None,
                hands_played: 4,
                score: Score { zero: 2, one: 3 },
            },
        };
        assert_eq!(pair.a_match_wins(), 1);
        assert_eq!(pair.a_score(), None);
    }

    #[test]
    fn unfinished_matches_stop_the_run_without_counting_as_losses_or_draws() {
        let deals = DealTable::new();
        let strategy = PureStrategy::strongest_face_up();
        let config = MatchConfig {
            max_hands: 0,
            ..short_match()
        };
        let run = run_mirrored_sprt(
            &deals,
            &strategy,
            &strategy,
            SprtConfig::default(),
            &config,
            200,
            1,
        );

        assert_eq!(run.status, SprtStatus::Incomplete);
        assert_eq!(run.pairs_played, 1);
        assert_eq!(run.pairs_observed, 0);
        assert_eq!(run.unfinished_matches, 2);
        assert_eq!(run.a_match_wins, 0);
        assert_eq!(run.b_match_wins, 0);
        assert_eq!(run.match_variance, 0.0);
        assert_eq!(run.pair_variance, 0.0);
        assert_eq!(run.llr, 0.0);
    }

    #[test]
    fn sprt_boundaries_match_walds_formulas() {
        let sprt = Sprt::new(SprtConfig::default());
        // ln(0.05/0.95) and ln(0.95/0.05)
        assert!((sprt.lower_bound() - (0.05f64 / 0.95).ln()).abs() < 1e-12);
        assert!((sprt.upper_bound() - (0.95f64 / 0.05).ln()).abs() < 1e-12);
        assert!(sprt.lower_bound() < 0.0 && sprt.upper_bound() > 0.0);
    }

    #[test]
    fn sprt_waits_for_min_observations() {
        let config = SprtConfig::default();
        let mut sprt = Sprt::new(config);
        for _ in 0..config.min_observations - 1 {
            sprt.observe(1.0);
            assert_eq!(sprt.status(), SprtStatus::Continue);
        }
        sprt.observe(1.0);
        assert_eq!(sprt.status(), SprtStatus::AcceptH1);
    }

    #[test]
    fn sprt_stays_undecided_on_a_coin_flip() {
        let mut sprt = Sprt::new(SprtConfig::default());
        for i in 0..100 {
            sprt.observe(if i % 2 == 0 { 1.0 } else { 0.0 });
        }
        assert_eq!(sprt.status(), SprtStatus::Continue);
        assert!((sprt.mean() - 0.5).abs() < 1e-12);
    }

    #[test]
    fn wilson_interval_brackets_the_estimate() {
        let (lo, hi) = wilson_interval_95(50, 100);
        assert!(lo < 0.5 && hi > 0.5);
        assert!(lo > 0.39 && hi < 0.61);

        // The extremes stay inside [0, 1] and stay informative — the reason to
        // prefer Wilson over the normal approximation for the floor baseline.
        let (lo, hi) = wilson_interval_95(0, 200);
        assert_eq!(lo, 0.0);
        assert!(hi > 0.0 && hi < 0.03);

        let (lo, hi) = wilson_interval_95(200, 200);
        assert!(lo > 0.97 && lo < 1.0);
        assert_eq!(hi, 1.0);

        assert_eq!(wilson_interval_95(0, 0), (0.0, 1.0));
    }
}
