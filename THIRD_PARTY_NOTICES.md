# Third-party acknowledgements and distribution scope

## Research and data sources

| Source | Use in this work | Distributed here |
|---|---|---|
| [TEXT](https://github.com/fip-lab/TEXT) | Pre-generated descriptions and matched encoding resources used to form GA/GV banks | No prepared datasets, TEXT encoder weights or original TEXT network source |
| [MMSA](https://github.com/thuiar/MMSA) | Multimodal dataset infrastructure and original data access | No datasets, labels or original media |
| [CH-SIMSv2](https://thuiar.github.io/sims.github.io/chsims) | Dataset release and protocol information | No dataset payloads |
| [ERV](https://github.com/Rhatanii/ERV) | Reference for the documentation organization | No ERV source, weights, data or figures |

Descriptions and other external assets remain subject to their original terms. A citation or a public download link does not itself grant redistribution rights.

## Software dependencies

The project imports PyTorch, Hugging Face Transformers, NumPy and related packages through the recorded environment requirements. These dependencies are installed separately; their own licenses and notices apply. No dependency installation tree or pretrained BERT weight is included in this code-only candidate.

Project directories named vendor/gscd_core contain the GSCE-family diagnostic implementation used by this project. Their path name alone should not be read as a claim that they belong to TEXT or ERV. The maintainer should verify the authorship and license of any copied contribution before finalizing the repository license.

## Repository license

The supplied research source archive did not contain a root LICENSE file. The maintainer selected the MIT License for this original-code release during preparation; see [LICENSE](LICENSE). This grant applies to contributions that the maintainers are authorized to license.

The root license does not relicense datasets, model weights or any third-party material that is obtained separately.
