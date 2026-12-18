//! Per-decision q-loss scoring — plan 87 Phase 2.
//!
//! The chess "centipawn loss" analog. Given a converged checkpoint's q-values,
//! every decision a player made can be priced in match-equity percentage
//! points: how much worse was the action taken than the best one available?
//!
//! ```text
//! loss_pp = (best_q − chosen_q) · PP_PER_Q_UNIT
//! ```
//!
//! Why this matters for the tournament: each *decision* becomes a sample
//! instead of each *match*. A single match yields one Bernoulli bit but dozens
//! of scored decisions, which is orders of magnitude more statistical power per
//! LLM dollar — and unlike a winrate it says *why* a player is losing, broken
//! down by decision type.
//!
//! Two guards keep the numbers honest:
//!
//! - **Reach.** Off-path q-values in an unrepaired checkpoint can be frozen
//!   initialization garbage. [`QLossConfig::min_reach`] skips info sets the
//!   solve barely visited rather than scoring noise.
//! - **Coverage.** Decisions whose info set is absent from the checkpoint are
//!   counted, not silently dropped. A report with a large `missing` count is a
//!   band-mismatch bug, and [`QLossReport::coverage`] surfaces it.
//!
//! Scoring is offline: it consumes [`DecisionRecord`]s and never plays the
//! game, so an external decision source (an LLM in another repository, or a
//! human) is scored through exactly the same path as a local [`Strategy`].
//!
//! [`Strategy`]: crate::strategy::Strategy

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::bincode_v1;
use crate::evaluate::DecisionRecord;
use crate::info_set::{AbstractAction, InfoSet, InfoSetKey};
use crate::storage::StorageError;
use crate::teacher_export::{TeacherData, PP_PER_Q_UNIT};

/// What kind of decision a record represents. Blunders cluster very differently
/// across these, which is the diagnostic the raw mean hides.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DecisionKind {
    /// Playing a card face up.
    CardFaceUp,
    /// Playing a card face down.
    CardFaceDown,
    /// Calling truco or re-raising.
    Raise,
    /// Accepting a raise.
    AcceptRaise,
    /// Folding to a raise.
    Fold,
    /// Mão-de-onze accept or fold.
    Eleven,
}

impl DecisionKind {
    pub fn of(action: AbstractAction) -> Self {
        match action {
            AbstractAction::PlayFaceUp(_) => Self::CardFaceUp,
            // A recorded decision is always the acting player's own move, so
            // `OpponentPlayedHidden` cannot appear here; classify it with the
            // face-down plays rather than panicking on a malformed transcript.
            AbstractAction::PlayFaceDown(_) | AbstractAction::OpponentPlayedHidden => {
                Self::CardFaceDown
            }
            AbstractAction::Raise(_) => Self::Raise,
            AbstractAction::AcceptRaise => Self::AcceptRaise,
            AbstractAction::Fold => Self::Fold,
            AbstractAction::AcceptEleven | AbstractAction::FoldEleven => Self::Eleven,
        }
    }
}

/// A source of solver q-values, keyed by information set.
///
/// Behind a trait so the tournament can score against a full checkpoint band
/// while tests score against a hand-built table — and so a future repaired or
/// detrembled checkpoint can be swapped in without touching the scorer.
pub trait QSource {
    /// Actions and their q-values at `key`, plus the reach weights the solve
    /// accumulated there. `None` when the info set is not in this source.
    fn q_row(&self, key: InfoSetKey) -> Option<QRow<'_>>;
}

/// One information set's q-values as seen by the scorer.
#[derive(Clone, Copy, Debug)]
pub struct QRow<'a> {
    pub actions: &'a [AbstractAction],
    pub q_values: &'a [f32],
    /// The acting player's reach probability.
    pub own_reach: f32,
    /// The opponent's reach probability.
    pub opp_reach: f32,
}

impl QRow<'_> {
    /// Counterfactual weight — how much this info set actually mattered in the
    /// solve. This, not either reach alone, is what the reach guard thresholds.
    pub fn reach_weight(&self) -> f64 {
        f64::from(self.own_reach) * f64::from(self.opp_reach)
    }

    fn best_q(&self) -> Option<f64> {
        self.q_values
            .iter()
            .copied()
            .map(f64::from)
            .reduce(f64::max)
    }

    fn q_of(&self, action: AbstractAction) -> Option<f64> {
        self.actions
            .iter()
            .position(|a| *a == action)
            .and_then(|i| self.q_values.get(i))
            .copied()
            .map(f64::from)
    }
}

/// Scoring options.
#[derive(Clone, Copy, Debug)]
pub struct QLossConfig {
    /// Skip info sets whose counterfactual weight (own × opponent reach) falls
    /// below this. Zero scores everything, which is only safe on a repaired or
    /// detrembled checkpoint.
    pub min_reach: f64,
}

impl Default for QLossConfig {
    fn default() -> Self {
        Self { min_reach: 1e-6 }
    }
}

/// Running statistics for one decision kind.
#[derive(Clone, Copy, Debug, Default)]
pub struct KindStats {
    pub decisions: u64,
    pub total_loss_pp: f64,
    pub max_loss_pp: f64,
}

impl KindStats {
    pub fn mean_loss_pp(&self) -> f64 {
        if self.decisions == 0 {
            0.0
        } else {
            self.total_loss_pp / self.decisions as f64
        }
    }
}

/// The result of scoring a transcript.
#[derive(Clone, Debug, Default)]
pub struct QLossReport {
    /// Decisions actually priced.
    pub scored: u64,
    /// Skipped because the info set's reach was below the threshold.
    pub skipped_low_reach: u64,
    /// Skipped because the info set was not in the q source at all.
    pub missing: u64,
    /// Skipped because the chosen action was not among the source's actions for
    /// that info set — an abstraction mismatch, not a bad move.
    pub unmatched_action: u64,
    pub total_loss_pp: f64,
    pub max_loss_pp: f64,
    /// Per-decision-kind breakdown: the blunder profile.
    pub by_kind: HashMap<DecisionKind, KindStats>,
}

impl QLossReport {
    /// Mean match-equity loss per scored decision, in percentage points. This
    /// is the tournament's primary ranking statistic.
    pub fn mean_loss_pp(&self) -> f64 {
        if self.scored == 0 {
            0.0
        } else {
            self.total_loss_pp / self.scored as f64
        }
    }

    /// Fraction of submitted decisions that could be scored. A low value
    /// invalidates the mean — it means the transcript and the checkpoint do not
    /// describe the same game.
    pub fn coverage(&self) -> f64 {
        let total = self.submitted();
        if total == 0 {
            0.0
        } else {
            self.scored as f64 / total as f64
        }
    }

    pub fn submitted(&self) -> u64 {
        self.scored + self.skipped_low_reach + self.missing + self.unmatched_action
    }
}

/// Match-equity cost, in percentage points, of taking `chosen` instead of the
/// best action available. Never negative.
pub fn decision_loss_pp(row: &QRow<'_>, chosen: AbstractAction) -> Option<f64> {
    let best = row.best_q()?;
    let taken = row.q_of(chosen)?;
    Some((best - taken).max(0.0) * PP_PER_Q_UNIT)
}

/// Score a transcript. Pass `player` to score only one side of a match.
pub fn score_decisions(
    records: &[DecisionRecord],
    source: &dyn QSource,
    config: &QLossConfig,
    player: Option<truco_engine::Player>,
) -> QLossReport {
    let mut report = QLossReport::default();

    for record in records {
        if let Some(p) = player {
            if record.player != p {
                continue;
            }
        }

        let Some(row) = source.q_row(record.info_set_key) else {
            report.missing += 1;
            continue;
        };
        if row.reach_weight() < config.min_reach {
            report.skipped_low_reach += 1;
            continue;
        }
        let Some(loss_pp) = decision_loss_pp(&row, record.chosen) else {
            report.unmatched_action += 1;
            continue;
        };

        report.scored += 1;
        report.total_loss_pp += loss_pp;
        report.max_loss_pp = report.max_loss_pp.max(loss_pp);

        let stats = report
            .by_kind
            .entry(DecisionKind::of(record.chosen))
            .or_default();
        stats.decisions += 1;
        stats.total_loss_pp += loss_pp;
        stats.max_loss_pp = stats.max_loss_pp.max(loss_pp);
    }

    report
}

/// A [`QSource`] backed by one band's `.teach` tensors plus its info-set
/// metadata sidecar.
///
/// The two files must come from the same band: `.teach` is positional (indexed
/// by `table_idx`) and carries no keys of its own, so pairing it with the wrong
/// sidecar silently misattributes every q-value. [`Self::new`] rejects a length
/// mismatch, which catches the common case.
pub struct TeacherQSource {
    data: TeacherData,
    actions: Vec<Vec<AbstractAction>>,
    index: HashMap<InfoSetKey, usize>,
}

impl TeacherQSource {
    /// Pair loaded tensors with band metadata in `table_idx` order.
    pub fn new(
        data: TeacherData,
        meta: Vec<(InfoSetKey, InfoSet, Vec<AbstractAction>)>,
    ) -> Result<Self, StorageError> {
        if meta.len() != data.n_info_sets() {
            return Err(StorageError::Deserialize(format!(
                "band meta has {} info sets but .teach has {}; these are not the same band",
                meta.len(),
                data.n_info_sets(),
            )));
        }
        let mut actions = Vec::with_capacity(meta.len());
        let mut index = HashMap::with_capacity(meta.len());
        for (idx, (key, _info_set, band_actions)) in meta.into_iter().enumerate() {
            if band_actions.len() != data.q_of(idx).len() {
                return Err(StorageError::Deserialize(format!(
                    "info set {idx} has {} actions in meta but {} q-values",
                    band_actions.len(),
                    data.q_of(idx).len(),
                )));
            }
            index.insert(key, idx);
            actions.push(band_actions);
        }
        Ok(Self {
            data,
            actions,
            index,
        })
    }

    pub fn len(&self) -> usize {
        self.index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }
}

impl QSource for TeacherQSource {
    fn q_row(&self, key: InfoSetKey) -> Option<QRow<'_>> {
        let idx = *self.index.get(&key)?;
        Some(QRow {
            actions: &self.actions[idx],
            q_values: self.data.q_of(idx),
            own_reach: self.data.own_reach.get(idx).copied().unwrap_or(0.0),
            opp_reach: self.data.opp_reach.get(idx).copied().unwrap_or(0.0),
        })
    }
}

/// Read the info-set metadata sidecar written by
/// [`crate::teacher_export::save_band_meta`].
pub fn load_band_meta(
    path: &Path,
) -> Result<Vec<(InfoSetKey, InfoSet, Vec<AbstractAction>)>, StorageError> {
    let bytes = fs::read(path).map_err(|e| StorageError::Io(e.to_string()))?;
    let raw: Vec<(u64, InfoSet, Vec<AbstractAction>)> =
        bincode_v1::deserialize(&bytes).map_err(|e| StorageError::Deserialize(e.to_string()))?;
    Ok(raw
        .into_iter()
        .map(|(key, info_set, actions)| (InfoSetKey(key), info_set, actions))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abstraction::{AbstractCard, TurnupClass};
    use smallvec::smallvec;

    /// Checkpoint q-values are stored as `f32`, so a loss expressed in
    /// percentage points carries ~1e-6 of representation error. Tighter than
    /// this would be testing IEEE-754, not the scorer.
    const F32_TOL: f64 = 1e-5;

    /// A hand-built q source. Real checkpoints are multi-gigabyte private
    /// artifacts and building a tree locally is a 6 GB+ operation, so the unit
    /// tests pin the scoring arithmetic here and the acceptance test against a
    /// real band runs as a separate, deliberate step.
    #[derive(Default)]
    struct FakeQSource {
        rows: HashMap<InfoSetKey, (Vec<AbstractAction>, Vec<f32>, f32, f32)>,
    }

    impl FakeQSource {
        fn with(
            mut self,
            key: u64,
            actions: Vec<AbstractAction>,
            q: Vec<f32>,
            own: f32,
            opp: f32,
        ) -> Self {
            self.rows.insert(InfoSetKey(key), (actions, q, own, opp));
            self
        }
    }

    impl QSource for FakeQSource {
        fn q_row(&self, key: InfoSetKey) -> Option<QRow<'_>> {
            let (actions, q_values, own_reach, opp_reach) = self.rows.get(&key)?;
            Some(QRow {
                actions,
                q_values,
                own_reach: *own_reach,
                opp_reach: *opp_reach,
            })
        }
    }

    fn card(level: u8) -> AbstractAction {
        AbstractAction::PlayFaceUp(AbstractCard::Plain(level))
    }

    fn record(key: u64, chosen: AbstractAction) -> DecisionRecord {
        DecisionRecord {
            hand: 0,
            player: 0,
            info_set_key: InfoSetKey(key),
            legal_actions: vec![card(0), card(1)],
            chosen,
        }
    }

    #[test]
    fn best_action_costs_nothing() {
        let source =
            FakeQSource::default().with(1, vec![card(0), card(1)], vec![0.4, 0.1], 1.0, 1.0);
        let report = score_decisions(
            &[record(1, card(0))],
            &source,
            &QLossConfig::default(),
            None,
        );
        assert_eq!(report.scored, 1);
        assert_eq!(report.total_loss_pp, 0.0);
        assert_eq!(report.coverage(), 1.0);
    }

    #[test]
    fn loss_is_the_q_gap_in_match_equity_points() {
        let source =
            FakeQSource::default().with(1, vec![card(0), card(1)], vec![0.4, 0.1], 1.0, 1.0);
        let report = score_decisions(
            &[record(1, card(1))],
            &source,
            &QLossConfig::default(),
            None,
        );
        // (0.4 - 0.1) * 50 pp per q unit = 15 pp.
        assert_eq!(report.scored, 1);
        assert!((report.mean_loss_pp() - 15.0).abs() < F32_TOL);
        assert!((report.max_loss_pp - 15.0).abs() < F32_TOL);
    }

    #[test]
    fn a_perfect_player_scores_zero_and_a_worse_one_scores_more() {
        // The ordering property the acceptance test relies on, in miniature.
        let source = FakeQSource::default()
            .with(1, vec![card(0), card(1)], vec![0.5, 0.0], 1.0, 1.0)
            .with(2, vec![card(0), card(1)], vec![0.2, 0.0], 1.0, 1.0);

        let best = score_decisions(
            &[record(1, card(0)), record(2, card(0))],
            &source,
            &QLossConfig::default(),
            None,
        );
        let worst = score_decisions(
            &[record(1, card(1)), record(2, card(1))],
            &source,
            &QLossConfig::default(),
            None,
        );
        assert_eq!(best.mean_loss_pp(), 0.0);
        assert!(worst.mean_loss_pp() > best.mean_loss_pp());
        // (0.5 + 0.2) / 2 * 50 = 17.5
        assert!((worst.mean_loss_pp() - 17.5).abs() < F32_TOL);
    }

    #[test]
    fn low_reach_info_sets_are_skipped_not_scored() {
        // Off-path q can be frozen initialization garbage; scoring it would
        // invent blunders. The guard must exclude, not clamp.
        let source =
            FakeQSource::default().with(1, vec![card(0), card(1)], vec![9.0, -9.0], 1e-9, 1e-9);
        let report = score_decisions(
            &[record(1, card(1))],
            &source,
            &QLossConfig::default(),
            None,
        );
        assert_eq!(report.scored, 0);
        assert_eq!(report.skipped_low_reach, 1);
        assert_eq!(report.total_loss_pp, 0.0);
        assert_eq!(report.mean_loss_pp(), 0.0);
        assert_eq!(report.coverage(), 0.0);

        // With the guard disabled the same decision is scored.
        let report = score_decisions(
            &[record(1, card(1))],
            &source,
            &QLossConfig { min_reach: 0.0 },
            None,
        );
        assert_eq!(report.scored, 1);
    }

    #[test]
    fn missing_and_unmatched_decisions_are_counted_separately() {
        let source = FakeQSource::default().with(1, vec![card(0)], vec![0.4], 1.0, 1.0);
        let report = score_decisions(
            &[
                record(1, card(0)),
                // Info set absent from the source entirely.
                record(99, card(0)),
                // Present, but this action is not in the source's row.
                record(1, card(1)),
            ],
            &source,
            &QLossConfig::default(),
            None,
        );
        assert_eq!(report.scored, 1);
        assert_eq!(report.missing, 1);
        assert_eq!(report.unmatched_action, 1);
        assert_eq!(report.submitted(), 3);
        assert!((report.coverage() - 1.0 / 3.0).abs() < 1e-9);
    }

    #[test]
    fn player_filter_scores_one_side_only() {
        let source =
            FakeQSource::default().with(1, vec![card(0), card(1)], vec![0.4, 0.1], 1.0, 1.0);
        let mut theirs = record(1, card(1));
        theirs.player = 1;
        let records = vec![record(1, card(0)), theirs];

        let seat_0 = score_decisions(&records, &source, &QLossConfig::default(), Some(0));
        assert_eq!(seat_0.scored, 1);
        assert_eq!(seat_0.total_loss_pp, 0.0);

        let seat_1 = score_decisions(&records, &source, &QLossConfig::default(), Some(1));
        assert_eq!(seat_1.scored, 1);
        assert!((seat_1.total_loss_pp - 15.0).abs() < F32_TOL);
    }

    #[test]
    fn blunders_are_broken_down_by_decision_kind() {
        let source = FakeQSource::default()
            .with(1, vec![card(0), card(1)], vec![0.4, 0.1], 1.0, 1.0)
            .with(
                2,
                vec![AbstractAction::AcceptRaise, AbstractAction::Fold],
                vec![0.3, -0.3],
                1.0,
                1.0,
            );

        let mut folded = record(2, AbstractAction::Fold);
        folded.legal_actions = vec![AbstractAction::AcceptRaise, AbstractAction::Fold];
        let report = score_decisions(
            &[record(1, card(1)), folded],
            &source,
            &QLossConfig::default(),
            None,
        );

        assert_eq!(report.scored, 2);
        let cards = report.by_kind[&DecisionKind::CardFaceUp];
        let folds = report.by_kind[&DecisionKind::Fold];
        assert_eq!(cards.decisions, 1);
        assert!((cards.mean_loss_pp() - 15.0).abs() < F32_TOL);
        assert_eq!(folds.decisions, 1);
        // (0.3 - (-0.3)) * 50 = 30 pp: folding a hand worth accepting.
        assert!((folds.mean_loss_pp() - 30.0).abs() < F32_TOL);
        assert!((report.max_loss_pp - 30.0).abs() < F32_TOL);
    }

    #[test]
    fn decision_kinds_cover_the_action_space() {
        assert_eq!(DecisionKind::of(card(3)), DecisionKind::CardFaceUp);
        assert_eq!(
            DecisionKind::of(AbstractAction::PlayFaceDown(AbstractCard::Manilha(1))),
            DecisionKind::CardFaceDown
        );
        assert_eq!(
            DecisionKind::of(AbstractAction::Raise(6)),
            DecisionKind::Raise
        );
        assert_eq!(
            DecisionKind::of(AbstractAction::AcceptRaise),
            DecisionKind::AcceptRaise
        );
        assert_eq!(DecisionKind::of(AbstractAction::Fold), DecisionKind::Fold);
        assert_eq!(
            DecisionKind::of(AbstractAction::AcceptEleven),
            DecisionKind::Eleven
        );
        assert_eq!(
            DecisionKind::of(AbstractAction::FoldEleven),
            DecisionKind::Eleven
        );
    }

    #[test]
    fn empty_transcript_reports_nothing_rather_than_dividing_by_zero() {
        let source = FakeQSource::default();
        let report = score_decisions(&[], &source, &QLossConfig::default(), None);
        assert_eq!(report.submitted(), 0);
        assert_eq!(report.mean_loss_pp(), 0.0);
        assert_eq!(report.coverage(), 0.0);
    }

    #[test]
    fn band_meta_length_mismatch_is_rejected() {
        // Pairing a `.teach` with the wrong sidecar would misattribute every
        // q-value, so the constructor refuses rather than scoring nonsense.
        let data = TeacherData {
            offsets: vec![0, 2],
            probs: vec![0.5, 0.5],
            q_values: vec![0.1, 0.2],
            pts_values: vec![0.0, 0.0],
            own_reach: vec![1.0],
            opp_reach: vec![1.0],
        };
        assert_eq!(data.n_info_sets(), 1);

        let tc = TurnupClass {
            blocked_plain_level: 0,
        };
        let info_set = InfoSet::new(
            0,
            false,
            tc,
            smallvec![
                AbstractCard::Plain(1),
                AbstractCard::Plain(3),
                AbstractCard::Plain(7)
            ],
        );
        let meta = vec![
            (InfoSetKey(1), info_set.clone(), vec![card(0), card(1)]),
            (InfoSetKey(2), info_set, vec![card(0), card(1)]),
        ];
        assert!(TeacherQSource::new(data, meta).is_err());
    }
}
