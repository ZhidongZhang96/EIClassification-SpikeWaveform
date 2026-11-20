# Nested-CV permutation test implementation plan

**Goal:** Estimate chance performance by repeating the full nested-CV evaluation
after each label shuffle, as agreed in the November 17, 2026 discussion.

**Architecture:** Reuse the existing unfitted grid search and outer splitter for
observed and shuffled labels. A private helper evaluates all requested metrics
together per shuffle; the final full-data search runs once on original labels.

**Tech stack:** Existing scikit-learn, NumPy, pandas, and pytest dependencies.

## Contract and scope

- Add `n_permutations=0` to `train_and_evaluate`; reject negative/noninteger counts.
- Preserve existing outputs and add `permutation_results`, empty when disabled.
- Each metric maps to `observed_score` (float), `permutation_scores` (array of
  shape `(n_permutations,)`), `baseline_mean` (float), and `pvalue` (float).
- Each shuffled score is the mean outer-test score after fresh inner tuning.
- Use the existing `random_state` for reproducible CV and independent label
  draws, matching scikit-learn's permutation-test randomization convention.
- Compute one-sided p-values as `(1 + count(null >= observed)) / (B + 1)`.
- Reject non-finite observed or shuffled scores rather than reporting a
  misleading finite p-value for an undefined statistic.
- Keep estimator randomness in model builders. Use unrestricted permutations;
  grouped CV and restricted permutations remain outside the current API.
- Modify only training, its model tests/documentation, and this plan. Preserve
  unrelated changes in the current checkout. Do not create commits.

## Implementation steps

- [x] Add integration tests against scikit-learn's nested permutation test,
  including multiple metrics, repeatability, pandas labels, and p-value ties.
- [x] Run the new tests and confirm failure because the option is missing.
- [x] Add optional permutation evaluation and document every returned key.
- [x] Verify that only original labels receive a full-data fit, existing calls
  remain unchanged, and invalid counts fail before training.
- [x] Update the models README with an opt-in usage example and assumptions.
- [x] Run focused tests in the project's `ei-classification` environment, then
  the full suite; report any existing failures separately. Review the diff.

## Review focus

Retuning under each shuffle; scoring against shuffled test labels; preserving
input data; including ties and the plus-one correction; avoiding shuffled
full-data fits; default cost; reproducible label draws and CV settings.

## Verification and review

- In `ei-classification`, all 16 model tests pass. The permutation results match
  scikit-learn's nested permutation test for all three default metrics, including
  NumPy and pandas inputs. Custom scoring, input preservation, ties, invalid
  counts, and the single full-data fit are also checked.
- Independent review found that undefined ROC AUC scores could produce finite
  p-values because comparisons against NaN are false. Reproduced with two
  minority-class samples and three outer folds; added regression tests for
  both observed and shuffled undefined scores, watched both fail, and fixed
  both to raise clear errors. No other actionable review findings were reported.
- The final full suite reports 133 passed and three existing Faraut failures:
  `test_shared_loader_returns_classification_dataframe` imports the missing
  `load_proceed_data`; `test_prepared_archive_preserves_original_arrays` and
  `test_full_results_cover_every_unit_and_phase` encounter stored `data/Human`
  paths instead of `data/raw/Human`. Their tests and loader code are unchanged.
- The changed training, README, and model-test files pass `git diff --check`.
  The full-suite warning about physical-core detection also occurs in the
  pre-change focused run. No commits were created.
