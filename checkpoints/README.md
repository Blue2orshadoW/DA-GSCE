# External checkpoints

Trained DA-GSCE weights, BERT files and TEXT encoder checkpoints are not distributed in this source repository.

Use the exact checkpoint matching the dataset, seed, trainable-layer profile and preprocessing assets being evaluated. Record its SHA256 in the local resource registration. Do not place model binaries in Git.

The final MOSI R12 checkpoints are different from the older MOSI Reference R4 checkpoints used for EGR/CCV evidence. A certificate belongs to its frozen predictor and cannot be transferred by changing a filename.

The maintainers may later add authorized external checkpoint links here. No download link or public weight release is promised by this candidate.
