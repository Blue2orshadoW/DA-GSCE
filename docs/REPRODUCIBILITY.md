# Reproducing the model and its verification

## Model identity

DA-GSCE keeps five encoded source slots in the order T, A, V, GA and GV. Each slot contributes 64 dimensions to the 320-dimensional input of the 77-unit ReLU readout. The output is a dataset-scaled tanh score. The historical receiver name for this five-slot predictor is plain_concat; the older full receiver branch is a different architecture.

DAF is the prediction component. EGR and CCV operate on formed evidence from a fixed predictor. Legacy SCD/CCE symbol names remain in source to preserve implementation and checkpoint compatibility.

## Which profile belongs to which result?

| Profile | Dataset | Role | BERT scope | Receiver / BERT LR |
|---|---|---|---|---|
| final | CH-SIMS, CH-Simsv2 | Final prediction and frozen Reference verification | Last 4 blocks | 5e-4 / 2e-5 |
| final | MOSI | Final R12 prediction | All 12 blocks | 1.25e-4 / 2e-5 |
| matched-r4 | MOSI | Paired control for R12 | Last 4 blocks | 1.25e-4 / 2e-5 |
| reference-r4 | MOSI | Older frozen diagnosis Reference | Last 4 blocks | 5e-4 / 2e-5 |

Common settings: seeds 2026/2027/2028, native L1, maximum 32 epochs, patience 6, microbatch 4, accumulation 8 and full-VALID MAE selection with min-delta 1e-6. BERT embeddings/pooler and cached descriptions are fixed. The registered Torch environments are listed in the root README.

MOSI R12 changes the trainable BERT encoder scope; it does not add another encoder or a new fusion head. The Reference certificates must not be attributed to those R12 weights.

## Validation and final evaluation

The MOSI development sequence was exploratory. Previously observed Reference TEST performance informed the benchmarking goals. The documented learning-rate comparison and subsequent candidate screening used the repeatedly evaluated VALID split. The R12 multi-seed follow-up examined VALID MAE/Corr improvements even though the original balanced-metric criterion had not been met.

Within each final run, a single checkpoint was selected by VALID MAE. The six R4/R12 checkpoints were fixed before their final TEST evaluation. This is a fixed follow-up evaluation, not an untouched benchmark claim.

Use one selected checkpoint for every metric; do not combine per-metric best epochs. Report the equal mean and sample standard deviation of per-seed metrics when following the three-seed protocol. This differs from averaging seed predictions into an ensemble.

## Metrics

- MAE and Pearson correlation use native continuous scores.
- MOSI Non0 Acc-2 and weighted F1 exclude records with true label zero, and use prediction > 0 for the positive class.
- MOSI Acc-7 clips scores to [-3, 3] and rounds with NumPy's ties-to-even rule.
- Chinese class metrics use their registered boundaries; they are not MOSI Acc-7.

Use the public score-csv entry on your own prediction file. No manuscript prediction CSVs or per-example labels are shipped in this package.

## Levels of verification

| Check | What it establishes |
|---|---|
| Source verification | Included-file identity, syntax and packaging / source-only entry checks |
| A supplied numerical trace | Properties of the frozen finite function represented by that trace |
| Saved native scores vs a new trace | Agreement at the actual saved matching masks |
| An independently run original head | Agreement between original-head inference and EGR on the same masks |
| Re-encoding raw input | A different intervention scope that needs the original encoders and assets |

These levels are distinct. A trace compared with itself cannot validate original-head fidelity. Training or source-packaging success does not regenerate the manuscript's native-head witnesses.

## Single-case trace entry

The diagnose-trace command consumes a local NPZ containing the frozen numerical trace arrays: c with shape [units, hidden], b and w with shape [hidden], scalar o, the available-unit mask, and scalar native scale. Consult the entry's help for exact names and checks.

The trace represents the scaled-tanh nonlinear readout after forming source evidence. A supplied trace can be checked without re-encoding its original video. Export it from the checkpoint that is actually being studied, and retain its model, split, ID and preprocessing provenance outside the public Git repository.

The public package does not include real-case traces or derived features. This is intentional: they are experimental data, not source files.

## EGR/CCV scope

- S is point sufficiency with all other available gates closed. The returned S is checked for single-deletion local irreducibility, not global minimum size.
- K is robust sufficiency across registered binary completions. The returned core is not guaranteed to be globally smallest.
- D searches minimum cardinality among admissible class-changing joint deletions, with nonempty retained evidence. Multiple minimum sets may exist.
- Numerical guards, score tolerance, availability and search budgets are part of the protocol. Unknown outcomes remain unknown; they are not successful certificates.
- The recorded floating-point protocol is not a claim of directed-rounding real-arithmetic verification.
- Formed-evidence masking does not remove every semantic route related to that source from the raw sample.

Advanced whole-model Reference replay needs the matching intact historical deployment, checkpoint registration, source/bank identities and frozen weights. The generic source release excludes the private manifests, sealed results and original datasets. Its advanced entry therefore requires explicit external roots; it does not silently substitute new R12 weights.

## What has been checked for this release?

The release preparation performs code-only checks and documents the external asset requirements. It does not rerun manuscript training, TEST inference or all original-head witnesses. Read the local release-preparation receipt for the checks actually performed.

For a new reproduction, retain configurations, source/cache identities, selected epochs and per-example predictions locally. Keep all exploratory candidates and distinguish repeated-VALID development from final fixed evaluation.
