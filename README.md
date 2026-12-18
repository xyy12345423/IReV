# MIntRec baselines for IReV

This repository contains the **TEXT, MAG-BERT, MulT and MISA baselines** for
the MIntRec experiments associated with [IReV: End-to-end intent recognition
from raw video based on a sequence-level visual pipeline](https://doi.org/10.1016/j.knosys.2026.116992)
(Xiao et al., *Knowledge-Based Systems*, 2026).

The multimodal baselines consume precomputed audio and video features.
The full IReV model, raw-video processing pipeline and feature extraction
scripts are outside the scope of this release.

## Setup

Use Python 3.10 in a fresh environment. Install a PyTorch build compatible
with your GPU if needed. CPU execution is supported.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --help
```

The default encoder is `bert-base-uncased`. For offline use, add
`--bert /path/to/bert-base-uncased` with a local Hugging Face model directory
containing the vocabulary, configuration and weights.

## Data

Obtain the annotations and standard features from the
[MIntRec project](https://github.com/thuiar/MIntRec). Pass the directory
containing the three TSV files to `--data`. The default layout is

```text
MIA-datasets/MIntRec/
├── train.tsv
├── dev.tsv
├── test.tsv
├── audio_data/audio_feats.pkl
└── video_data/original_video_feats.pkl
```

Each TSV has the columns `season`, `episode`, `clip`, `text` and `label`.
TEXT only needs the TSV files. For multimodal runs, use trusted pickle
dictionaries keyed by `season_episode_clip` (e.g. `S05_E16_329`).
Audio has 768 channels and is padded or truncated to 480 steps.
Video arrays may have shape `[T, D]` or `[T, 1, D]`.

| Video option | File under video_data/ | Steps | Channels |
| --- | --- | ---: | ---: |
| original | original_video_feats.pkl | 230 | 256 |
| STSEoriginal (default) | STSEoriginal_video_feats.pkl | 8 | 2048 |
| STSEfintune | STSEfintune_video_feats.pkl | 8 | 2048 |

STSE stands for **Sparse Temporal-Spatial Encoder**. In the paper, it
samples eight frames at equal intervals and shifts channels in both
temporal directions within a ResNet-50 backbone. The two STSE options
load precomputed features with 2,048 channels per frame.

If your feature file has a different name, pass its path with
`--video-file /path/to/features.pkl`. Keep `--video` set to the matching
variant so the loader uses the correct sequence length and channel count.

## Train and evaluate

Training selects the best validation macro-F1 and evaluates on the test split.
The examples below use the 20-class task and standard features.

```bash
python run.py --method text --save_results
python run.py --method mag_bert --video original --save_results
python run.py --method mult --video original --save_results
python run.py --method misa --video original --save_model --save_results
```

For binary classification (Emotion vs. Goal), add `--binary`. To reload a
checkpoint, repeat the same model, task, video and seed options with `--eval`.

```bash
python run.py --method misa --video original --eval
python run.py --method mult --binary --video STSEfintune --seed 1 --gpu_id 0
```

Use `--batch-size` and `--epochs` to override the defaults in `config.py`.
The default seed is 0. Reduce the batch size if GPU memory is limited.

Under `outputs/<model-and-task>_seed<seed>/`, `--save_model` writes
`pytorch_model.bin` and `--save_results` writes `results.csv`,
`y_true.npy` and `y_pred.npy`. Metrics are accuracy, macro-F1,
macro-precision and macro-recall on a 0–1 scale. Use a different
`--output` directory to keep repeated runs with the same settings.

## Attribution

Adapted from [THUIAR/MIntRec](https://github.com/thuiar/MIntRec) under
the [MIT license](LICENSE). This edition consolidates the launch scripts
and configuration, supports local BERT paths, and caps MISA packed video
lengths at the available sequence length for short STSE inputs.
Datasets, pretrained weights and experimental outputs are excluded.
