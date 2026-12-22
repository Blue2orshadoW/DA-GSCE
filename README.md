# DA-GSCE
### Description-augmented multimodal sentiment analysis with compositional evidence verification

DA-GSCE studies how generated descriptions participate in multimodal sentiment prediction. **Description-augmented fusion (DAF)** keeps the transcript, acoustic features, visual features, acoustic-associated description and visual-associated description in five separate source slots. **Evidence-gated replay (EGR)** recovers the trained nonlinear response to joint evidence masks. **Constraint-based compositional verification (CCV)** evaluates sufficient evidence, robust sufficiency across backgrounds and minimum class-changing deletions.

This repository contains the model and verification source code for the manuscript. Datasets, generated descriptions, pretrained models, trained checkpoints and per-sample experimental outputs are obtained or produced separately.

[Environment](#environment-setup) · [Data](#data-and-checkpoints) · [Training](#training) · [Evaluation](#evaluation) · [Verification](#evidence-verification) · [Reproduction guide](docs/REPRODUCIBILITY.md)

## Environment setup

The reported experiments used two recorded environments:

| Protocol | Python | PyTorch | Transformers | NumPy |
|---|---|---|---|---|
| Chinese datasets and frozen Reference verification | 3.8.10 | 1.9.0+cu111 | 4.30.2 | 1.24.4 |
| Final and matched MOSI training | 3.9.13 | 2.8.0+cu128 | 4.57.6 | 2.0.2 |

Use separate environments for the two protocols. Install the matching PyTorch/CUDA build first, then install the remaining dependencies:

~~~bash
# Chinese / Reference environment
python -m pip install -r requirements_reference.txt

# Alternatively, in the MOSI environment
python -m pip install -r requirements_mosi_local.txt
~~~

The requirements files do not install or replace PyTorch. A different runtime is a new reproduction environment, not a claim of numerical equivalence to the recorded runs.

The public entry point supports a source check without loading datasets, weights or PyTorch:

~~~bash
python -B da_gsce.py --help
python -B da_gsce.py inventory
python -B da_gsce.py verify
~~~

## Data and checkpoints

| Dataset | TRAIN | VALID | TEST | Original data |
|---|---:|---:|---:|---|
| CH-SIMS | 1,368 | 456 | 457 | [CH-SIMS / MMSA](https://github.com/thuiar/MMSA) |
| CH-SIMSv2 | 2,722 | 647 | 1,034 | [CH-SIMSv2](https://thuiar.github.io/sims.github.io/chsims) |
| CMU-MOSI | 1,284 | 229 | 686 | [MMSA](https://github.com/thuiar/MMSA) |

Generated description inputs are derived from the prepared data supplied by [TEXT](https://github.com/fip-lab/TEXT). Training expects the matching **pure GA/GV description banks**, not just a raw MMSA PKL. The data formats, provenance and required external assets are documented in [Data preparation](docs/DATA.md).

No dataset or pretrained/trained weight is distributed here. Place local assets outside the repository or in ignored directories, and provide paths explicitly. See [Checkpoints](checkpoints/README.md).

## Training

The final predictor uses the five 64-dimensional source slots, a 320-dimensional concatenation and a 77-unit ReLU readout followed by a scaled tanh output. Legacy names in the original project code are retained for compatibility; the manuscript five-slot receiver is the **plain_concat** branch.

| Dataset / profile | Trainable BERT encoder layers | Receiver LR | BERT LR |
|---|---|---:|---:|
| CH-SIMS, final | Last 4 | 5e-4 | 2e-5 |
| CH-SIMSv2, final | Last 4 | 5e-4 | 2e-5 |
| MOSI, final (R12) | All 12 | 1.25e-4 | 2e-5 |
| MOSI, matched-r4 | Last 4 | 1.25e-4 | 2e-5 |
| MOSI, reference-r4 | Last 4 | 5e-4 | 2e-5 |

All profiles use native-scale L1, a 32-epoch maximum, patience 6, microbatch size 4 and gradient accumulation 8. The seeds are 2026, 2027 and 2028. Checkpoints are selected by full-VALID MAE; all metrics use that same checkpoint.

### Chinese datasets

Provide the original PKL, Chinese BERT and matching description-bank directory:

~~~bash
python -B da_gsce.py train   --dataset CH_SIMS --profile final --seed 2026   --data /path/to/CH-SIMS/unaligned_39.pkl   --bert /path/to/bert-base-chinese   --descriptions /path/to/CH-SIMS/descriptions   --cache ./work/cache   --output ./outputs/CH_SIMS/seed2026   --print-command
~~~

The command above prints the resolved training command. Remove the final option to start training. For CH-Simsv2 use dataset identifier **CH_SIMSV2**, its original unaligned PKL and its corresponding description banks. Do not substitute TEXT's reason-prepared PKL for the original frontend PKL.

### MOSI

MOSI training consumes the matched full TRAIN/VALID cache. Build the public-version TRAIN/VALID cache from the original PKL and matching description banks, and register the local English BERT:

~~~bash
python -B da_gsce.py prepare-mosi-resources   --cache /path/to/MOSI/full_trainvalid_cache   --bert /path/to/bert-base-uncased   --output .local/mosi-resources.json

python -B da_gsce.py train   --dataset MOSI --profile final --seed 2026   --resources .local/mosi-resources.json   --output ./outputs/MOSI/R12_seed2026   --print-command
~~~

Remove the final option to train. Change the profile to **matched-r4** for the paired R4 control. Repeat the fixed recipe for seeds 2027 and 2028. The preparation command builds TRAIN/VALID memmaps and validates the original data, description-bank and BERT identities. It does not generate descriptions or download data. To register an already compatible cache instead, replace the data/descriptions/cache-root options with --cache /path/to/full_trainvalid_cache; historical private caches with a different preprocessing-source fingerprint must not be accepted by bypassing validation.

## Evaluation

To rescore a locally produced prediction CSV:

~~~bash
python -B da_gsce.py score-csv   --dataset MOSI   --csv /path/to/your/predictions.csv
~~~

The CSV must contain the columns id, y and prediction, with unique IDs and finite numeric target/prediction values. MOSI MAE/Corr/Acc-7 use the full split. Non0 Acc-2 and weighted F1 exclude zero-label records. These are single-predictor metrics, not an ensemble of seed predictions.

A checkpoint-based TEST evaluation also needs its matching preprocessing assets and fixed checkpoint registration. The historical evaluation source is retained in the project trees; historical sealed outputs and machine-specific registrations are not part of this public package. See [Reproduction guide](docs/REPRODUCIBILITY.md) before using those advanced entries.

## Evidence verification

The verification procedure answers three different questions about an encoded predictor:

| Output | Question |
|---|---|
| Point-sufficient set S | Does retaining this set and closing all other evidence gates preserve the prediction condition? |
| Robustly sufficient core K | Does the condition hold for every binary completion of the remaining available gates? |
| Minimum deletion D | What is the smallest admissible joint removal that changes the class? |

For a locally exported single-case numerical trace:

~~~bash
python -B da_gsce.py diagnose-trace   --dataset CH_SIMSV2   --trace /path/to/case_trace.npz   --output ./outputs/case_diagnosis.json
~~~

This entry checks the supplied frozen trace. It does not re-encode video or independently run the original prediction head. Full Reference replay additionally requires the intact matching deployment, weights and registered external assets.

**Evidence sets belong to the predictor that produced them.** The reported Reference diagnostics use the frozen Chinese predictors and the older MOSI Reference R4 weights. They do not automatically transfer to the newer MOSI R12 weights. Interventions act on formed evidence, not on every occurrence of the same information in the raw input.

## Repository layout

~~~text
.
├── da_gsce.py                 # Public command-line entry
├── configs/                   # Portable configuration examples
├── projects/                  # Model, training and verification source
├── tools/                     # Source checks, scoring and resource tools
├── scripts/                   # Convenience wrappers
├── docs/                      # Data and reproduction documentation
├── data/                      # Instructions only; no dataset payloads
├── checkpoints/               # Instructions only; no model weights
├── figures/                   # Figure documentation / public assets
├── requirements_reference.txt
└── requirements_mosi_local.txt
~~~

The original project-directory names remain in place to preserve imports and pinned source relationships. Follow the root entry point rather than running an arbitrary historical orchestration script.

## Reproducibility notes

- The source-only checks validate packaging and entry points; they are not new training or full-model numerical replay.
- The MOSI refinement is exploratory: earlier Reference TEST performance motivated its goals, while the documented candidate comparisons and checkpoint selection used the repeatedly evaluated VALID set.
- The work reuses TEXT's pre-generated descriptions. The downstream encoding and training paths are documented; version-matched original generation/refinement inputs have not been recovered, so upstream label exclusion is not asserted as independently verified.
- The reported numerical verification is limited to the specified binary formed-evidence domain, predictor, tolerance and guard.

See [Reproduction guide](docs/REPRODUCIBILITY.md) for the exact profile and certificate boundaries.

## Citation

Manuscript title:

**DA-GSCE: Description-augmented multimodal sentiment analysis with compositional evidence verification**

Author, venue and persistent-identifier metadata will be supplied by the maintainers. See [Citation information](docs/CITATION.md).

## Acknowledgements and licensing

We acknowledge [TEXT](https://github.com/fip-lab/TEXT) for its prepared description data and encoding resources, [MMSA](https://github.com/thuiar/MMSA) for the dataset infrastructure, and the PyTorch and Hugging Face Transformers projects.

The documentation layout is inspired by [ERV](https://github.com/Rhatanii/ERV); no ERV model or dataset is included. Third-party assets retain their own terms. See [Third-party notices](THIRD_PARTY_NOTICES.md). Original DA-GSCE code is released under the [MIT License](LICENSE). External datasets, weights and other separately obtained materials retain their own terms.
