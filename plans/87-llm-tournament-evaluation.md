# 87 — LLM tournament: winrate measurement and solver-anchored evaluation

Status: Phase 1 and Phase 2 implemented locally. The 1v1 pilot is approved,
and provider-backed tournaments have yet to begin.

Origin: user brainstorm 2026-07-24 (pre-migration monorepo session), preserved
and scoped into a pilot on 2026-07-31. Numbered 87 because plan 86 is compute
procurement for the exact 1v1 campaign; the two are related only through the
checkpoint that campaign produces, which is this plan's evaluation anchor.

## Goal

Measure, with defensible statistics and bounded LLM spend, how strong LLM
players are at 2-player truco — against each other (a tournament) and against
the CFR solver (an absolute anchor). First answer the prerequisite question:
**how many matches are needed to be confident of one strategy's winrate over
another**, and drive that number down with variance reduction before paying
for LLM inference at tournament scale.

**Pilot scope: 1v1 only.** 2v2 is deferred entirely (see the last section).

## Sample-size baseline (raw match wins)

Match wins are Bernoulli trials. Detecting a winrate edge δ over 50% at 95%
confidence / 80% power needs roughly `n ≈ 2/δ²` matches per pairing:

| True winrate | Matches needed |
| --- | --- |
| 60/40 | ~200 |
| 55/45 | ~780 |
| 52/48 | ~4,900 |

Equivalently: a ±5pp 95% CI costs ~385 matches; ±2pp costs ~2,400. A
first-to-12 match is ~10–15 hands at ~3–5 LLM decisions per hand per player,
so 780 matches ≈ 40k LLM calls per side per pairing — real money at frontier
prices, tolerable at mid-tier prices. Whether the tournament is "excessively
expensive" is therefore entirely a function of how close the models are.

## Variance reduction — three levers, in order of leverage (all three adopted)

1. **Sequential testing (SPRT), not fixed n.** The chess-engine-testing
   standard (fishtest): play until the log-likelihood ratio crosses an
   accept/reject boundary. Lopsided matchups terminate in tens of matches;
   only genuine near-ties run long. Expected cost drops 2–4× with no
   statistical downside.
2. **Mirrored deals.** Play each seeded deal twice with seats swapped and
   analyze pairs. Card strength explains a large share of truco hand outcomes,
   so pairing cancels much of it. Pairing is clean per-hand; full matches
   diverge after the first differing decision, which is why lever 3 matters —
   and, as the Phase 1 measurements below show, why match-level mirroring only
   returns ~1.5–2× rather than the order of magnitude first assumed here.
3. **Solver-anchored scoring — this repo's unfair advantage.** Converged CFR
   checkpoints provide per-infoset q-values and the `PP_PER_Q_UNIT = 50`
   match-equity conversion. Two uses:
   - **AIVAT-style luck correction**: subtract the solver's EV of the dealt
     cards from the observed result (in poker evaluations this cut variance
     enough to need ~10× fewer hands).
   - **Per-decision q-loss** — the chess "centipawn loss" analog: score every
     LLM decision against solver q in match-equity pp. Each *decision* becomes
     a sample instead of each *match* — orders of magnitude more statistical
     power per LLM dollar, plus diagnostic value (blunder distribution by
     decision type: truco calls vs card plays vs face-down plays).
   - Caveat (AGENTS.md solver-theory notes): off-path q can be frozen
     initialization garbage in unrepaired checkpoints. Restrict q-loss scoring
     to adequate-reach nodes or use repaired/detrembled checkpoints.

## Recommended tournament design (adopted)

- Mirrored-deal matches under SPRT for the headline win/loss table.
- Primary ranking by mean q-loss per decision vs the solver — tight after far
  fewer games, and explains *why* a model loses.
- Each LLM also plays the solver directly for an absolute anchor.
- Fit Bradley–Terry/Elo across all pairings instead of demanding pairwise
  significance everywhere; pooling needs far fewer games per pair.
- Self-play winrate is 50% by symmetry (modulo dealer advantage, which
  alternating deals inside mirrored pairs cancels). Treat self-play as a
  consistency/dealer-edge sanity check, not a result.

## Algorithmic baselines — a ladder, not a single floor

Baselines cost nothing to run, so all of Phase 1 and the Phase 2 acceptance
tests happen on them with zero LLM spend. Four rungs:

| Rung | Policy | Role |
| --- | --- | --- |
| `always-fold` | round 1: smallest card face up; rounds 2–3: face down; never raise; fold to any raise | hard invariant / smoke test |
| `random-legal` | uniform over legal actions | exercises every code path (raises, accepts, folds); the variance-heavy control |
| `greedy` | play the cheapest card that wins the round else the smallest; accept truco above a hand-strength threshold; never bluff | "competent beginner" — the interesting mid-rung |
| `solver` | CFR checkpoint policy | ceiling and absolute anchor |

**Correction (measured 2026-07-31): the floor policy is not an exact 0%, and
no policy can be against an opponent that never raises.** An earlier draft of
this plan claimed it was; implementing it disproved that. The engine facts were
right — face-down play is illegal in round 1 (`hidden_play_allowed` requires a
completed round) and a face-down card loses to any face-up card, even the
weakest (`truco-engine`, `crates/truco-engine/src/rules.rs`) — but the
inference was wrong twice over:

1. Winning a hand takes two of three rounds, so *losing* one takes two lost
   rounds, and hiding is available for at most some of them.
2. The solver abstraction prunes face-down play for the **responder** in any
   round after the first, as directly dominated (`game_tree.rs`,
   `responding_after_round_one`). A floor player therefore plays face up
   whenever it responds, and can take a round with a card it happened to keep
   back.

Measured: **4.9% of hands** against `strongest_face_up` (984/20000), while
still losing essentially every match.

The exact invariant lives elsewhere: against a **raiser** the floor folds every
raise and so wins exactly zero hands — measured 0/20000 against `always_raise`.
That is the assertion the harness carries
(`evaluate::tests::floor_baseline_scores_zero_against_a_raiser`), and it is
still a useless *calibration* point: no gradient, SPRT stops at the earliest
permitted observation. It remains the right red-flag detector for the LLM
layer: a model that fails to beat it decisively has a prompt/parse problem, not
a skill problem.

`greedy` is the rung that actually calibrates the harness, because it produces
a moderate, unknown-sign edge against `random-legal` and a large but finite
loss against the solver.

Face-down play is fully modeled in the solver abstraction
(`AbstractAction::PlayFaceDown`, `OpponentPlayedHidden`, action codes 13..=26
in `truco-policy-format/src/info_set.rs`), so every baseline above is inside
the solver's action space and is q-loss scorable.

**Acceptance test for the q-loss scorer (Phase 2):** mean q-loss must rank
`solver` ≈ 0 < `greedy` < `random-legal` < `hide_and_fold`. If that ordering
does not come out, the scorer is wrong — do not spend a cent on LLMs until it
does. This one cannot run as a unit test: it needs a real converged band, and
building a tree locally is a 6 GB+ operation. It runs deliberately, against a
downloaded band, as the gate on Phase 3.

## Effort levels and model configuration

Pilot model set: Opus 5, Fable 5, Sol 5.6. Two implementation prerequisites:
confirm each one's exact OpenRouter slug and its effort-parameter API, and
note that `truco-bots`' provider allowlist is restricted to `openai/`,
`anthropic/`, `google/`, `deepseek/`, `z-ai/` prefixes
(`crates/truco-bots/src/provider.rs`) — that is a *product* catalog
constraint; a research harness under `autoresearch/` is not bound by it.

Rules for effort, which is where most benchmark comparisons go wrong:

- **`(model, effort)` is the competitor identity.** Never pool results across
  effort levels or report a model without its effort setting.
- **One effort per model in the round-robin.** Pairings grow quadratically:
  3 models × 3 efforts = 9 competitors = 36 pairings. Fix the headline
  tournament at the medium/default tier — the setting a product would ship —
  and keep it at 3 LLM-vs-LLM pairings.
- **Effort is a separate one-dimensional experiment**, not a tournament axis:
  one model, every effort tier, against a *fixed* reference (solver anchor or
  `greedy`), scored by q-loss. Because q-loss samples per decision, a few
  hundred decisions per tier gives a tight estimate — this is the cheapest
  informative experiment in the whole plan and should run before the
  tournament, since it also tells us whether the headline tier is defensible.
- **Hold everything else constant**: prompt text, temperature, retry policy,
  and the same mirrored deal seeds for every competitor. Set `max_tokens`
  generously so high effort is never truncated.
- **Report cost next to score.** The benchmarking literature converges on
  Pareto-frontier reporting rather than raw score: cost/accuracy curves are
  roughly logarithmic with sharp diminishing returns, and many configurations
  are strictly dominated — both more expensive and weaker. A dominated effort
  tier is a result, not a failure.
- **Harness-artifact metrics are headline metrics**, not footnotes: per
  competitor, log parse-failure/fallback rate, truncation rate, mean output
  tokens, and $/decision. A "blunder" that was actually a truncated response
  or a fallback action would silently poison q-loss. Any competitor whose
  forced-fallback rate exceeds a small threshold is disqualified until the
  prompt is fixed.
- Nondeterminism at fixed temperature is expected and is *part of the strategy
  being measured*; mirrored deals control card luck, not model noise.

## What exists vs. what is missing (post-migration ownership)

Existing:

- `crates/truco-solver/src/simulate.rs` (`simulate_matchup`) — hand-level
  strategy-vs-strategy simulation with alternating dealers; no pairing, no
  CIs, no match-level (first-to-12) play.
- `truco-bots` repo — `LlmBot`, provider clients, request shaping.
- Solver checkpoints/exports with q-values (private artifacts, GCS).

Missing pieces (modest, harness-level):

- The four baseline policies above as `Strategy` implementations.
- Mirrored-deal pairing and paired analysis.
- Match-level (first-to-12) simulation rather than per-hand only.
- Confidence intervals / SPRT termination.
- Per-decision q-loss scorer against a loaded checkpoint.
- A decision-transcript format both sides agree on, so an external (LLM)
  decision source can be scored without any cross-repo runtime edge.

## Repository split (decided 2026-07-31)

Three-way, because no single existing repo can hold the experiment:
`truco-bots` must not depend on the solver, and `truco-solver` has no approved
edge to bots. A new repo sitting *above* both creates neither forbidden edge.

| Repo | Owns |
| --- | --- |
| `truco-solver` (this one) | evaluation primitives: baselines, mirrored pairing, match play, SPRT, intervals, decision transcripts, q-loss scorer. Plus this plan, as the research record. |
| `truco-bots` | provider-backed LLM play — `LlmBot`, prompt shaping, parsing. Unchanged. |
| `truco-arena` (new, private) | the experiment: model/effort configs, orchestration, cost accounting, results, Bradley–Terry fit. Depends on engine + bots + solver; nothing depends on it. |

The primitives stay here deliberately. They are general strategy-evaluation
machinery, not tournament-specific — plan 83's neural track and any distilled
student want the same scoring — and the q-loss math already half-exists in
`teacher_export.rs` as the `gap_pp` computation. Moving them into a private
single-experiment repo would cost the solver its own evaluation harness.

Why `truco-arena` is a Rust workspace rather than a Python harness: `truco-bots`
is library-only (no `[[bin]]` in any of its three crates), so a Python
orchestrator cannot reuse `LlmBot` and would re-implement prompt shaping and
parsing — benchmarking a prompt the product does not ship, which quietly
invalidates the headline result. Rust git-deps get the shipping prompt for
free. Python remains the right tool for stats and plots, fed from transcripts.

**The join is a transcript file, not a live call.** Whoever plays emits one
record per decision — deterministic info-set key, legal actions, chosen action,
plus cost/token/fallback metadata — and `truco-solver` scores that transcript
offline against a checkpoint. Consequences: no cross-repo runtime coupling is
required for scoring; the scorer is reusable for human transcripts later; and
re-scoring against a better checkpoint costs zero LLM dollars, which matters
because plan 86's campaign will produce a stronger anchor than whatever exists
when the tournament first runs.

`truco-arena` pins each dependency to an immutable revision the way the `truco`
integration repo's `stack.lock.json` does, rather than tracking branches. It is
private for API keys, cost data, and prompt IP; keys are never committed
regardless of repo visibility.

## Phases

### Phase 1 — statistics harness (no LLM spend) — DONE 2026-07-31

`crates/truco-solver/src/evaluate.rs`: `DealTable`, `play_match` (first-to-N,
alternating dealer, separate deal and play RNGs), `play_mirrored_pair`, `Sprt`,
`run_mirrored_sprt`, `wilson_interval`, plus `DecisionRecord` capture. Baselines
`hide_and_fold`, `greedy`, and `UniformRandomStrategy` join the existing
`strongest_face_up`, `always_raise`, `always_fold`, and `weakest_then_hide` in
`strategy.rs`.

Notes on what got built versus what this plan first specified:

- **Clopper–Pearson deferred.** Wilson is closed-form and behaves at the
  extremes, which is where the floor baseline lives; exact intervals would need
  an inverse incomplete beta and therefore a new dependency. Revisit only if a
  reviewer asks for exact coverage.
- **The SPRT observes mirrored *pairs*, not individual matches.** The two
  matches in a pair share their deals and are not independent, so feeding them
  in separately would understate variance and stop too early. The LLR uses the
  bounded-variable normal approximation with variance estimated from the
  observations, plus a variance floor and a `min_observations` gate so a
  perfectly one-sided run cannot decide on a single pair.
- **Realized variance reduction is reported, not assumed**:
  `SprtRun::variance_reduction` compares paired against unpaired per-match
  variance, so the budget forecast can be empirical as intended. It uses the
  raw sample variance, while the LLR uses a separately reported stopping
  variance with its existing floor. If either raw variance is zero the
  reduction ratio is undefined, including deterministic self-play that splits
  every pair exactly 1–1.
- **Unfinished matches invalidate a pair.** The strategy comparison stops
  with an incomplete status on the first pair containing an unfinished match.
  Neither member of that pair contributes evidence, even when one match
  finished. Report the attempted and observed pair counts plus the unfinished
  match count. This avoids attributing an evaluation failure to strategy B or
  selectively discarding failed pairs while continuing the sequential test.

**Measured baseline round robin (first to 12, SPRT 0.50 vs 0.55, α=β=0.05,
budget 400 pairs, `truco-arena`, 2026-07-31):**

| A | B | pairs | A rate | verdict |
| --- | --- | ---: | ---: | --- |
| hide_and_fold | random_legal | 20 | 0.225 | no edge for A |
| hide_and_fold | greedy | 16 | 0.125 | no edge for A |
| hide_and_fold | strongest_face_up | 16 | 0.000 | no edge for A |
| random_legal | greedy | 40 | 0.362 | no edge for A |
| random_legal | strongest_face_up | 19 | 0.211 | no edge for A |
| greedy | strongest_face_up | 400 | 0.526 | **undecided at budget** |

The ladder orders as designed and the lopsided pairings cost 16–40 pairs
apiece, which is SPRT doing exactly its job. The last row is the interesting
one: `greedy` and `strongest_face_up` are a genuine near-tie, still undecided
after 800 matches. That is the sample-size table's 52/48 row showing up in
practice, and it is the shape every LLM-vs-LLM pairing should be expected to
take.

**Correction — mirroring buys far less than this plan claimed.** The text above
says mirrored deals "remove most luck variance". Measured, the realized
reduction is **0.93×–1.14× on the lopsided pairings and 1.78× on the close
one** — useful, but nothing like an order of magnitude. The cause is the
caveat already written into lever 2: pairing is clean per *hand*, and full
matches diverge after the first differing decision, so most of the shared-deal
correlation is destroyed before the match ends. Two consequences:

1. Budget forecasts should assume roughly **1.5–2× savings from mirroring**,
   not "most of the variance".
2. This strengthens the case for q-loss as the *primary* statistic rather than
   a supporting one. Per-decision scoring does not depend on matches staying
   correlated, so it is the lever that actually changes the cost curve.

Worth trying before Phase 3: mirror at the *hand* level (replay the same deal
from a common score with seats swapped) rather than the match level. That keeps
the pairing intact where the correlation actually lives, at the cost of no
longer measuring match play directly.
- Self-play on a deterministic strategy must split its mirrored pair exactly
  1–1; that invariant is what proves both matches really see the same deals.

### Phase 2 — q-loss scorer (no LLM spend) — DONE 2026-07-31

`crates/truco-solver/src/q_loss.rs`: `decision_loss_pp` (the `gap_pp`
computation from `teacher_export.rs`, now shared via a public
`PP_PER_Q_UNIT`), `score_decisions`, the `QSource` trait, `TeacherQSource` over
a `.teach` band plus its metadata sidecar, and `load_band_meta` to complement
the existing `save_band_meta`.

Design notes: the reach guard thresholds the *counterfactual* weight (own ×
opponent reach), not either reach alone. Unscoreable decisions are counted in
three separate buckets — `missing`, `unmatched_action`, `skipped_low_reach` —
and surfaced through `QLossReport::coverage`, because a mean q-loss computed
over 20% of a transcript is not a measurement. `TeacherQSource::new` refuses a
band-meta/`.teach` length mismatch outright: `.teach` is positional and carries
no keys, so the wrong sidecar would misattribute every q-value silently.

### Phase 3 — effort ladder, then the tournament

One model across effort tiers vs a fixed reference (cheap, q-loss scored),
then the three-model round robin at the chosen tier plus solver anchors and
`greedy` control matches. SPRT budgeted per pairing with a hard dollar cap;
Bradley–Terry fit; report the win/loss table, the q-loss ranking with blunder
breakdowns, and the cost-Pareto view.

## Later — 2v2 truco (out of pilot scope)

The engine spec is explicitly 2-player (`truco-spec` rulesets), so 2v2 is an
engine/spec project before it is an experiment (partnership info sets,
señas/signaling, deal enumeration — see plan 84's "beyond 2-player" note; the
same warning applies: do not fold engine work into this plan). The scientific
draw is **communication ablation** — the same models with and without a
partner channel — but there is no solver anchor at 4p, so evaluation falls
back to raw match statistics and the sample-size table above becomes the
binding constraint. Note also that plan 86 gates any hardware purchase on a
2v2 feasibility benchmark; this plan does not create that demand.
