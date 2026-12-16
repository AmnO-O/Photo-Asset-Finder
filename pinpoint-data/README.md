# PinPoint data used by the gallery builder

These files come from the PinPoint dataset (CVPR 2026):

- Paper: "PinPoint: Evaluation of Composed Image Retrieval with Explicit Negatives, Multi-Image Queries, and Paraphrase Testing" (CVPR 2026, https://arxiv.org/abs/2603.04598)

Files:

- `index_signatures.txt`: the 109,600 gallery image signatures of the PinPoint corpus, one per line.
- `pinpoint_licensed.parquet`: the 7,635 queries (instructions, reference image signatures, positive and negative candidate signatures, categories).
- `sample_dataset/`: the 37-image sample used by the web app examples (`samples.json` and the downloaded images).
- `DATA_LICENSE.TXT`: the dataset data licence, Creative Commons Attribution 4.0 International (CC BY 4.0).

Licence and attribution: the PinPoint data is redistributed here under CC BY 4.0. Credit: the PinPoint dataset authors (PinPoint-Dataset/PinPoint). The images are not stored in this repo or on the Space; the builders download them from their public Pinterest CDN URLs (`https://i.pinimg.com/736x/aa/bb/cc/<signature>.jpg`).

`hf-space/build_index.py` uses this folder automatically when the local Python project folder (`pinpoint-dataset/`, `sample_dataset/`) is not present.
