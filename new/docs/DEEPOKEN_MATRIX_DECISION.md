# Qwen missing-eval-cells decision (recorded 2026-11-20; updated 2026-11-20 after re-reading manifests)

## What the manifests actually declare (verified 2026-11-20)

All three Qwen eval manifests now declare the SAME 7-variant set as TinyLlama's complete
g4-500 manifest — in the same canonical variant order and each with the correct canonical
field set (checkpoint + type; router_weights + always_keep_layers for token_dlr; always_keep_layers +
eval_seed + skip_prob for stochastic):

  dense, stochastic_30, token_dlr_30, stochastic_50, token_dlr_50, random_20, random_35

Manifests: configs/eval/qwen15b-00{1,2,3}-seed{42,43,44}.json
- qwen15b-001-seed42.json — always_keep_layers: 4 (matches its training run)
- qwen15b-002-seed43.json — always_keep_layers: 4 (matches its training run)
- qwen15b-003-seed44.json — always_keep_layers: 4 (matches its training run)

All checkpoint/router_weights paths use the relative form "new/artifacts/runs/...", which
evaluate.py's _resolve_path resolves correctly when run from the repo root (cwd = parent of new/).
Verified: every path in all three manifests resolves to a real on-disk tree when cwd is the repo root,
including the three token_dlr_50_sw1600_500_seed{42,43,44} directories, each of which contains
adapter_config.json, adapter_model.safetensors, manifest.json, router_weights.pt, summary.json,
train_log.json (the full run-tree shape). evaluate.py --manifest <manifest> --dry-run exits 0 for
all three.

Note on run directory: evaluate.py is intended to be invoked from the repo root
   python new/experiments/evaluate.py --manifest new/configs/eval/qwen15b-001-seed42.json
NOT from inside new/. From inside new/, the "new/" prefix on every artifact path is unresolved
   (evaluate.py MANIFEST_ROOT = parent of the experiments/ dir). Verified: from inside new/,
   none of the manifest artifact paths resolve; from the repo root, all of them do (and
   `python new/experiments/evaluate.py --manifest <manifest> --dry-run` exits 0 for each).
This is by construction, but it is a subtle gotcha worth stating explicitly so nobody tries
`cd new && python experiments/evaluate.py ...` and gets FileNotFoundError on every checkpoint.

## On-disk eval artifacts (eval_summary.csv) — the truth the prose must match

For ALL THREE seeds (qwen15b-00{1,2,3}-seed{42,43,44}/eval_summary.csv):
- dense + stochastic_30 + token_dlr_30 are on disk
- ALL FOUR metrics present (perplexity, arc_challenge, hellaswag, winogrande)
- DLR30 > stoch30 on all four metrics, on every seed
  - ppl: 16.90/16.89/15.74 vs 44.62/44.21/45.98  (2.64x/2.62x/2.92x, mean 2.72 +/- 0.13x)
  - ARC-C: 0.41/0.42/0.40 vs 0.24/0.23/0.23
  - Hella: 0.62/0.64/0.58 vs 0.47/0.48/0.46
  - Wino: 0.64/0.67/0.71 vs 0.55/0.56/0.56  (mean 0.67 +/- 0.03 vs 0.56 +/- 0.01)

Means (mean +/- SD over 3 seeds), token_dlr_30 vs stochastic_30:
  perplexity    16.51 +/- 0.55   vs  44.94 +/- 0.76
  arc_challenge  0.410 +/- 0.008  vs   0.233 +/- 0.005
  hellaswag     0.613 +/- 0.025  vs   0.470 +/- 0.008
  winogrande    0.673 +/- 0.029  vs   0.557 +/- 0.005

## What is NOT on disk yet (the eval cells that would complete the matrix)

Missing eval cells (all eval-only — the manifests already point at the right checkpoints;
NO new training needed). These are the cells whose eval_summary.csv rows are absent:
- token_dlr_50        — all 3 seeds (checkpoint tree exists, row absent)
- random_20           — all 3 seeds (uses dense checkpoint, row absent)
- random_35           — all 3 seeds (uses dense checkpoint, row absent)
- stochastic_50       — seed 42 only  (checkpoint tree EXISTS for seed 42, row absent)

Note: stochastic_50 checkpoint trees DO exist for all three seeds on disk
(qwen15b_stochastic_50_500_seed{42,43,44}); it is only seed 42 whose eval row is missing.
Seeds 43/44 already have a stochastic_50 eval row.

## Decision: LEAVE THE MATRIX PARTIAL. Do NOT run the missing cells in this session.

Reasoning:
1. The cross-family headline is ALREADY COMPLETE at 3 seeds x 4 metrics for Qwen. Adding
   DLR50, the two low-skip random controls (20%/35%), or seed-42 stoch50 would not
   strengthen the weakest part of the claim. The claim's weakest part is the cross-family
   generality, which is already supported by two 1B+ families both higher on all 4 reported
   metrics (TinyLlama 4.6x, Qwen 2.7x ppl; both also higher on ARC/Hella/Wino).
2. The manifests already declare the full 7-variant set, so the "partial matrix" story no longer
   describes a manifest-shape gap — it describes an on-disk eval-coverage gap only. The manifests
   are now airtight pointers into existing artifact trees; running them would add eval numbers,
   not fix any structural gap.
3. DLR50 for Qwen (3 eval cells): the paper already has DLR50 for TinyLlama (matched_random,
   wallclock, consolidation tables); DLR50 is the worse sparse variant and not where the
   comparative claim is weakest. Low marginal value.
4. stochastic_50 for seed 42 (1 eval cell): the seed-42 stochastic_50 checkpoint exists on disk;
   running it would add one eval row and complete the 30/50 x 3-seed grid for stochastic depth.
   But it does not touch the headline (DLR vs its matched stochastic control). Low value.
5. random_20 + random_35 for all 3 seeds (6 eval cells): populate matched_random-style rows for
   Qwen, but those are lower-skip controls not at the headline operating point; they add rows,
   not evidence for the weakest claim. Low value.
6. What a tier-2 auditor is actually most likely to push on (honest limits, already in prose):
   (a) Qwen seed 42 used skip_weight 400 while seeds 43/44 used 1600 — not a clean seed-variance
       estimate (seed-block caveat already stated in manuscript + table caption).
   (b) FlexiDepth audit is a coarse match (uniform last-16 @50% => expected 8/32, NOT the
       authors' token-type-dependent pattern) and 4-bit NF4 (already caveated in sec:audit).
   The missing Qwen edge cells are NOT in this list.

Honest framing to keep (already in manuscript + README + VALIDATION_GATE + experiment_ledger):
- "The full 3-seed x 7-variant matrix is not complete..." / "...the missing cells are eval-only,
  not training" / "reported as mean +/- SD over available seeds rather than as a complete table"
- Missing cells listed exactly as above, per seed, in experiment_ledger.md.
- README Qwen section states means +/- SD over available seeds with the caveat.

If someone later wants to complete the matrix, the manifests already exist and are airtight:
  new/configs/eval/qwen15b-00{1,2,3}-seed{42,43,44}.json
Run from the repo root (NOT from inside new/):
  python new/experiments/evaluate.py --manifest new/configs/eval/qwen15b-001-seed42.json
  python new/experiments/evaluate.py --manifest new/configs/eval/qwen15b-002-seed43.json
  python new/experiments/evaluate.py --manifest new/configs/eval/qwen15b-003-seed44.json
All three reference existing checkpoint/router_weights trees; completing the matrix is eval-only.

Record owner: Buffy / Codebuff. No new training or eval was run in this session.
