# Qwen replication plan, frozen before fitting seed 45

The sole primary estimate is profile-matched different-ID minus same-ID passage NLL summed over all scored targets and divided by their count. Average the three draw estimates equally within fit, then average equally over seeds 45–47, targets 30% and 50%, and Qwen2.5 base sizes 1.5B and 3B. Positive values favor same-ID donors. Require all 12 fits. No interim decisions or seed replacement.

Use all 1,328 qualifying WikiText test passages in the 44 articles outside the original 17. The earlier full-split shuffle study saw these articles. They are fresh for the profile comparison. Use only this pool for donors. Keep the original pinned snapshots, 500 BF16 updates, training batch four, math SDPA scoring at batch four for 1.5B and one for 3B, 128 tokens, common recipients and three-region matching in tmlr_review_profile, draws 20261205–07.

Use 50,000 paired crossed bootstrap replicates (NumPy default_rng seed 20261221), independently sampling 44 articles and three seed labels with replacement, sharing multiplicities across cells and recomputing token denominators. Hold draws and donors fixed. Call the pooled result replicated only if the percentile 95% interval lies wholly above zero. Report both sizes separately as descriptive checks. This local plan is not a public registration.

Secondary analyses use the original 500 passages, full 61 articles or 500 HellaSwag contexts separately. Add SmolLM2 seeds 45–46 and reuse Qwen3B seeds 45–46 for five-seed estimates. Report across-seed sample SD. On original Qwen fits test unique donor assignments and cross ID with prefix cosine similarity at fixed positive distance. Treat residual differences as associations. Frequency strata describe immediate next-token effects.
