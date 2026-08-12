# GSI-Net

## Spectro-temporal Structural Modeling for Non-intrusive Speech Intelligibility Prediction under Adverse Conditions

Official PyTorch implementation of **GSI-Net**, a non-intrusive speech intelligibility prediction framework for estimating utterance-level STOI scores directly from degraded speech without requiring a clean reference signal.

GSI-Net combines a **phase-aware STFT representation**, a **learnable Gabor-based spectro-temporal representation**, and pretrained **self-supervised learning (SSL) representations**. The acoustic representations are locally fused in the time-frequency domain and subsequently integrated with SSL features before Conformer-based temporal modeling and attention-based utterance-level prediction.

---

## Overview

The overall processing pipeline of GSI-Net is:

```text
                         ┌─ Phase-aware STFT ─┐
Input waveform ──────────┤                    ├─ Local 2-D Fusion ─ Acoustic Sequence (512-D)
                         └─ Learnable Gabor ──┘                         │
                                                                       │
Pre-extracted SSL Representation ─ Projection (512-D) ─────────────────┤
                                                                       ↓
                                                    Protected Acoustic-SSL Fusion
                                                                       ↓
                                                               Conformer Encoder
                                                                       ↓
                                                         Frame-level STOI Scores
                                                                       ↓
                                                             Attention Pooling
                                                                       ↓
                                                           Utterance-level STOI
```

The acoustic encoder explicitly models complementary speech information from two domains:

- **Phase-aware STFT:** short-time spectral energy and normalized phase information.
- **Learnable Gabor representation:** multi-resolution subband energy, residual phase, and learnable spectro-temporal modulation patterns.
- **Local STFT-Gabor fusion:** aligns the STFT representation with the learnable Gabor frequency grid and performs content-dependent local time-frequency fusion.
- **SSL representation:** provides complementary phonetic and contextual information.
- **Protected acoustic-SSL fusion:** preserves the SSL representation as an identity path while introducing acoustic information through a gated residual correction.
- **Conformer + attention pooling:** models temporal context and aggregates frame-level intelligibility evidence into an utterance-level STOI prediction.

---

## Supported Input Configurations

The implementation supports five controlled feature configurations:

| `feature_type` | Input representation | SSL features required |
|---|---|---|
| `stft` | Phase-aware STFT | No |
| `gabor` | Learnable Gabor | No |
| `combined` | STFT + Gabor | No |
| `ssl` | SSL only | Yes |
| `full` | STFT + Gabor + SSL | Yes |

The **`full`** configuration corresponds to the complete GSI-Net model.

---

## Repository Structure

A minimal repository can be organized as:

```text
GSI-Net/
├── GSI-Net.py
├── README.md
├── LICENSE
├── requirements.txt
└── examples/
    ├── train_list.txt
    ├── val_list.txt
    └── test_list.txt
```

Pre-extracted SSL features and speech datasets are not required to be stored inside the repository.

---

## Requirements

The implementation requires Python and PyTorch with the following main dependencies:

```text
torch
torchaudio
numpy
scipy
tqdm
```

Install PyTorch and torchaudio according to your CUDA environment, and install the remaining packages with:

```bash
pip install numpy scipy tqdm
```

---

# Data Preparation

## 1. Audio and STOI Labels

Training, validation, and test samples are specified using text files.

Each line must follow the format:

```text
<wav_path> <STOI_score>
```

where the STOI score is represented on the **0–100 scale**.

Example:

```text
/data/speech/sample_001.wav 92.47
/data/speech/sample_002.wav 71.35
/data/speech/sample_003.wav 38.62
```

Therefore, three list files can be prepared as:

```text
train_list.txt
val_list.txt
test_list.txt
```

During loading, audio signals are automatically converted to mono and resampled to **16 kHz** when necessary.

---

## 2. Pre-extracted SSL Features

The `ssl` and `full` configurations require pre-extracted frame-level SSL representations.

GSI-Net supports SSL representations extracted from models such as:

- HuBERT
- wav2vec 2.0
- Whisper

Each SSL feature must be stored as a NumPy `.npy` file with shape:

```text
[T, D]
```

where:

- `T` is the number of SSL frames.
- `D` is the SSL feature dimension.

The SSL feature file must have the **same basename as the corresponding waveform**.

For example:

```text
Audio:
/data/speech/sample_001.wav

SSL feature:
/data/ssl/sample_001.npy
```

The SSL directory can therefore be organized as:

```text
ssl_features/
├── sample_001.npy
├── sample_002.npy
├── sample_003.npy
└── ...
```

Use `--ssl_dim` to specify the dimension of the extracted SSL representation.

For example, if the SSL features have dimension 768:

```bash
--ssl_dim 768
```

---

# Quick Check

Before training, a synthetic forward/backward smoke test can be used to verify that the model and environment are working correctly:

```bash
python3 GSI-Net.py \
  --mode smoke \
  --feature_type full \
  --ssl_dim 768 \
  --gpus 0
```

A successful run should print:

```text
smoke_test_ok
```

---

# Training

## Full GSI-Net

The following example trains the complete **STFT + Gabor + SSL** model using HuBERT features:

```bash
python3 GSI-Net.py \
  --mode train \
  --gpus 0 \
  --feature_type full \
  --train_list /path/to/train_list.txt \
  --val_list /path/to/val_list.txt \
  --ssl_dir /path/to/HubertSSL_train \
  --ssl_dim 768 \
  --acoustic_dim 512 \
  --ssl_projected_dim 512 \
  --conformer_dim 512 \
  --conformer_layers 4 \
  --conformer_heads 8 \
  --temporal_model conformer \
  --pooling attention \
  --epochs 15 \
  --learning_rate 5e-5 \
  --weight_decay 1e-4 \
  --grad_clip 1.0 \
  --batch_size 4 \
  --num_workers 8 \
  --seed 3407 \
  --no-amp \
  --best_checkpoint ./checkpoints/GSI-Net_full_best.pt \
  --last_checkpoint ./checkpoints/GSI-Net_full_last.pt
```

`--best_checkpoint` stores the checkpoint achieving the highest mean validation LCC/SRCC, whereas `--last_checkpoint` stores the checkpoint from the latest training epoch.

> `--no-amp` is used in the example above for numerical stability. AMP can be enabled by replacing it with `--amp` if mixed-precision training is stable in the target environment.

---

## Training Different Input Configurations

The acoustic and SSL representations can be evaluated independently using `--feature_type`.

### STFT only

```bash
python3 GSI-Net.py \
  --mode train \
  --feature_type stft \
  --train_list /path/to/train_list.txt \
  --val_list /path/to/val_list.txt \
  --gpus 0 \
  --best_checkpoint ./checkpoints/GSI-Net_stft_best.pt
```

### Gabor only

```bash
python3 GSI-Net.py \
  --mode train \
  --feature_type gabor \
  --train_list /path/to/train_list.txt \
  --val_list /path/to/val_list.txt \
  --gpus 0 \
  --best_checkpoint ./checkpoints/GSI-Net_gabor_best.pt
```

### STFT + Gabor

```bash
python3 GSI-Net.py \
  --mode train \
  --feature_type combined \
  --train_list /path/to/train_list.txt \
  --val_list /path/to/val_list.txt \
  --gpus 0 \
  --best_checkpoint ./checkpoints/GSI-Net_stft_gabor_best.pt
```

### SSL only

```bash
python3 GSI-Net.py \
  --mode train \
  --feature_type ssl \
  --train_list /path/to/train_list.txt \
  --val_list /path/to/val_list.txt \
  --ssl_dir /path/to/SSL_train \
  --ssl_dim 768 \
  --gpus 0 \
  --best_checkpoint ./checkpoints/GSI-Net_ssl_best.pt
```

### Complete GSI-Net

```bash
--feature_type full
```

The `ssl` and `full` configurations require `--ssl_dir`, whereas `stft`, `gabor`, and `combined` do not use SSL features.

---

# Resume Training

Training can be resumed from a previous checkpoint using:

```bash
python3 GSI-Net.py \
  --mode train \
  --feature_type full \
  --train_list /path/to/train_list.txt \
  --val_list /path/to/val_list.txt \
  --ssl_dir /path/to/SSL_train \
  --ssl_dim 768 \
  --resume ./checkpoints/GSI-Net_full_last.pt \
  --gpus 0
```

The model configuration used when resuming training must be consistent with the configuration stored in the checkpoint.

---

# Testing

## Test the Complete Model

After training, evaluate the best checkpoint with:

```bash
python3 GSI-Net.py \
  --mode test \
  --gpus 0 \
  --test_list /path/to/test_list.txt \
  --ssl_dir /path/to/HubertSSL_test \
  --checkpoint ./checkpoints/GSI-Net_full_best.pt \
  --prediction_csv ./results/GSI-Net_predictions.csv \
  --batch_size 4 \
  --num_workers 8 \
  --no-amp
```

The architecture configuration is automatically restored from the checkpoint during testing.

Therefore, the model architecture does not need to be manually reconstructed using command-line arguments.

For checkpoints trained with `ssl` or `full`, the corresponding test SSL directory must be supplied using:

```bash
--ssl_dir /path/to/SSL_test
```

For acoustic-only checkpoints (`stft`, `gabor`, or `combined`), `--ssl_dir` should not be supplied.

---

## Test a Limited Number of Samples

By default,

```bash
--test_limit 0
```

evaluates all samples in `test_list.txt`.

For debugging, a deterministic subset can be evaluated using:

```bash
--test_limit 100
```

---

# Test Output

The test script reports three utterance-level prediction metrics:

- **LCC** — Pearson linear correlation coefficient
- **SRCC** — Spearman rank correlation coefficient
- **MSE** — mean squared error

Example console output:

```text
test_n=2500 mse=0.004697 lcc=0.9427 srcc=0.9520
```

In addition, the prediction results for every test utterance are automatically saved to a CSV file.

The CSV contains:

```text
wav_path,target_stoi_0_100,predicted_stoi_0_100
```

Example:

```text
/data/test/sample_001.wav,84.53,82.91
/data/test/sample_002.wav,47.26,49.04
/data/test/sample_003.wav,95.31,94.72
```

This file can be used for further statistical analysis, scatter plots, condition-based evaluation, or paired statistical testing.

---

# Main Command-Line Arguments

| Argument | Description |
|---|---|
| `--mode` | `train`, `test`, or `smoke` |
| `--gpus` | GPU ID |
| `--feature_type` | `stft`, `gabor`, `combined`, `ssl`, or `full` |
| `--train_list` | Training file list |
| `--val_list` | Validation file list |
| `--test_list` | Test file list |
| `--ssl_dir` | Directory containing pre-extracted SSL `.npy` files |
| `--ssl_dim` | Dimension of the original SSL representation |
| `--batch_size` | Batch size |
| `--epochs` | Number of training epochs |
| `--learning_rate` | AdamW learning rate |
| `--weight_decay` | AdamW weight decay |
| `--grad_clip` | Maximum gradient norm |
| `--acoustic_dim` | Acoustic sequence dimension; GSI-Net uses 512 |
| `--ssl_projected_dim` | Projected SSL dimension; GSI-Net uses 512 |
| `--conformer_dim` | Conformer hidden dimension |
| `--conformer_layers` | Number of Conformer blocks |
| `--conformer_heads` | Number of attention heads |
| `--temporal_model` | `none`, `conformer`, or `bilstm` |
| `--pooling` | `mean` or `attention` |
| `--best_checkpoint` | Output path for the best validation checkpoint |
| `--last_checkpoint` | Output path for the most recent checkpoint |
| `--resume` | Checkpoint used to resume training |
| `--checkpoint` | Checkpoint used for testing |
| `--prediction_csv` | Output CSV containing utterance-level predictions |
| `--test_limit` | Number of test samples; `0` uses the complete test set |
| `--amp / --no-amp` | Enable or disable automatic mixed precision |

---

# Experimental Results

The following results are reported for the GSI-Net variants in the manuscript.

| Model | Overall LCC | Overall SRCC | Overall MSE |
|---|---:|---:|---:|
| GSI-Net-HuBERT | 0.9430 | 0.9516 | 0.0046 |
| GSI-Net-wav2vec 2.0 | 0.9335 | 0.9461 | 0.0048 |
| **GSI-Net-Whisper** | **0.9556** | **0.9658** | **0.0029** |

For GSI-Net-Whisper:

| Evaluation condition | LCC | SRCC | MSE |
|---|---:|---:|---:|
| Overall | **0.9556** | **0.9658** | **0.0029** |
| Low SNR (≤ 0 dB) | **0.9536** | **0.9598** | **0.0025** |
| Unseen degradation | **0.9209** | **0.9465** | **0.0045** |

These results demonstrate that the proposed combination of structured acoustic representations and SSL representations remains effective under severe acoustic interference and degradation conditions not observed during training.

---

# Citation

If you find this repository useful in your research, please cite our work:

**Bofan Pan, Weiqing Huang, Siye Wang, Guangxuan Bai, Shuai Wang, and Min Li,  
“Spectro-temporal Structural Modeling for Non-intrusive Speech Intelligibility Prediction under Adverse Conditions.”**

The complete BibTeX entry will be updated after publication.

---

# License

This project is released under the **Apache License 2.0**.

---

# Contact

For questions regarding the implementation, experiments, or reproduction of GSI-Net, please open an issue in this repository.
