# External data and asset preparation

The public repository is source-only. Obtain datasets, generated descriptions, BERT files and checkpoints from their original providers, and keep them outside the Git checkout or under ignored local directories.

## Required assets

| Asset | Purpose | Included? |
|---|---|---|
| Original CH-SIMS / CH-Simsv2 / MOSI PKL | Raw frontend features, IDs, splits and evaluation targets | No |
| TEXT reason-prepared data | Stored generated descriptions and token inputs | No |
| Matched pure GA/GV banks | Two fixed 128-dimensional description representations per example | No |
| BERT-base-Chinese / BERT-base-uncased | Transcript encoding | No |
| Full TRAIN/VALID cache and its manifest | Exact preprocessing inputs consumed by the recorded trainers | No |
| Frozen predictor checkpoints | Checkpoint replay or fixed-model diagnosis | No |
| Prediction or trace files | Local evaluation / verification outputs | No |

Original datasets: [MMSA](https://github.com/thuiar/MMSA), [CH-SIMSv2](https://thuiar.github.io/sims.github.io/chsims). Prepared descriptions: follow the data instructions in [TEXT](https://github.com/fip-lab/TEXT). Dataset and model terms apply separately from this source repository.

## Three inputs that must not be confused

1. **Original frontend PKL.** This contains the original multimodal features. The Chinese frontend expects Chinese tokenized text, not TEXT's English reason-prepared representation.
2. **Reason-prepared PKL.** This is the source of pre-generated descriptions and their stored token inputs. It is not interchangeable with the original frontend PKL.
3. **Pure description bank.** The trained downstream predictor receives separately encoded GA and GV vectors. A complete TEXT joint representation is not a substitute for these two banks.

The historical bank export used matched TEXT encoder checkpoints. This repository does not re-run the MLLM generation/refinement process. Raw dataset downloads alone do not create the matching bank. Independent reproduction requires a compatible bank-export pipeline or a provider-supplied bank whose data, model and ID provenance can be checked.

## Expected splits

| Dataset identifier | TRAIN | VALID | TEST |
|---|---:|---:|---:|
| CH_SIMS | 1368 | 456 | 457 |
| CH_SIMSV2 | 2722 | 647 | 1034 |
| MOSI | 1284 | 229 | 686 |

Use IDs to align features, descriptions and labels. Compare the registered file/checkpoint hashes before reusing a cache. A file with the same name is not sufficient evidence of matching content.

Chinese source-video grouping and speaker-disjointness are different properties. Preserve the provider's registered splits; a video-group bootstrap within TEST does not establish TRAIN/TEST speaker or source independence.

## Chinese training

Pass the original PKL, a local BERT directory and the corresponding description-bank directory to the public train command. The bank directory supplies TRAIN and VALID files with matching IDs and availability masks. The training code checks its registered schema and identities.

Paths in example configuration files are placeholders. Replace them locally; do not commit your populated resource files or newly generated caches.

## MOSI training

The recorded MOSI trainer reads the full TRAIN/VALID cache and a locally registered BERT model. Use the public prepare-mosi-resources command to build fresh TRAIN/VALID memmaps from the original PKL and matched pure description banks, then register the local BERT directory. Alternatively, pass an existing compatible full cache with --cache.

This preprocessing step does not fetch the dataset, infer missing source information or manufacture a description bank. Its inputs must be obtained first. Existing-cache registration validates what is already present; it does not repair mismatched or missing arrays.

The source release may use portable path defaults rather than the author's machine-specific defaults. A historical cache manifest that fingerprints preprocessing source bytes must not be accepted by merely editing its hash. Use the appropriate matching source/cache version, or rebuild a fresh cache and retain the resulting manifest as a new reproduction record.

## TEST and target handling

Training uses TRAIN targets; checkpoint selection uses VALID targets. TEST labels may be read by an explicit scorer after predictions are fixed. Do not put TEST targets into generated-description prompts, features or candidate selection.

The prepared descriptions used in the manuscript were supplied by the TEXT data producer. Current downstream code and label-free caches do not independently establish which fields that producer supplied to its historical generation and refinement stages. This source release does not claim that those upstream stages have been independently audited.

## Safe local layout

~~~text
/path/to/private-assets/
├── CH_SIMS/
│   ├── original.pkl
│   └── descriptions/
│       ├── train.npz
│       └── valid.npz
├── CH_SIMSV2/
├── MOSI/
│   └── full_trainvalid_cache/
└── pretrained/
    ├── bert-base-chinese/
    └── bert-base-uncased/
~~~

This is a suggested local organization, not a distributable dataset. Do not upload this directory, its arrays, generated text, original media or private download credentials to the code repository.
