# 87 — LLM tournament: winrate measurement and solver-anchored evaluation

Status: SCOPED 2026-07-31 (1v1 pilot approved; nothing implemented yet).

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
   so this removes most luck variance. Pairing is clean per-hand; full matches
   diverge after the first differing decision, which is why lever 3 matters.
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

**On the proposed floor policy: it really is an exact 0%, and that is a
property to exploit rather than a datapoint.** Verified against the engine:
`Action::PlayFaceDown` (`truco-engine`, `crates/truco-engine/src/actions.rs`)
is rejected in round 1 (test `rejects_hidden_card_in_first_round` in
`tests/engine_behaviors.rs`), and a face-down card **loses to any face-up
card, even the weakest** (`crates/truco-engine/src/rules.rs`). So the
policy can win at most round 1 and then loses rounds 2 and 3 by construction;
it never raises, so it never wins by fold either. Against any opponent that
plays face up it wins exactly zero hands.

That makes it a superb **assertion** — the pilot's first CI check is "floor
baseline scores exactly 0; any win is a harness bug" — and useless as a
*calibration* point: no gradient, and SPRT terminates after one match. It is
also the right red-flag detector for the LLM layer: any model that fails to
beat it decisively has a prompt/parse problem, not a skill problem.

`greedy` is the rung that actually calibrates the harness, because it produces
a moderate, unknown-sign edge against `random-legal` and a large but finite
loss against the solver.

Face-down play is fully modeled in the solver abstraction
(`AbstractAction::PlayFaceDown`, `OpponentPlayedHidden`, action codes 13..=26
in `truco-policy-format/src/info_set.rs`), so every baseline above is inside
the solver's action space and is q-loss scorable.

**Acceptance test for the q-loss scorer (Phase 2):** mean q-loss must rank
`solver` ≈ 0 < `greedy` < `random-legal` < `always-fold`. If that ordering
does not come out, the scorer is wrong — do not spend a cent on LLMs until it
does.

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
- An adapter that lets an external (LLM) decision source play against a
  solver `Strategy`.

Repository boundaries (new topology): evaluation primitives (baselines,
pairing, SPRT, match play, q-loss scorer) belong **here** in `truco-solver`.
Provider-backed LLM play belongs to `truco-bots`, and bots must never depend
on the solver crate; there is also no approved solver→bots Cargo edge. The
orchestrator that combines both therefore lives either (a) in the `truco`
integration repo (owner of cross-repository E2E), driving LLMs via
`truco-server`/`truco-bots` and the solver via its CLI; or (b) as a Python
harness under `autoresearch/` (which already carries Anthropic/OpenAI clients)
talking to solver CLIs — no crate edge involved. Default to (b) for the pilot;
promote to (a) if it becomes a product surface.

## Phases

### Phase 1 — statistics harness (no LLM spend)

The four baselines, mirrored-deal match-level simulation, SPRT, and
Wilson/Clopper–Pearson CIs in `truco-solver`. Validate on the known-ordering
ladder; assert the floor baseline scores exactly 0. Measure the *realized*
variance reduction from mirroring so the LLM budget forecast is empirical
rather than theoretical.

### Phase 2 — q-loss scorer (no LLM spend)

Per-decision match-equity loss vs a checkpoint, with a reach threshold guard.
Gate on the baseline-ordering acceptance test above.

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
