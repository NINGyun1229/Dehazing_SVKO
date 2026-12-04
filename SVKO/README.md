# Spatially Variant Koopman Operator for Image Dehazing (SVKO)

This repository contains the training and inference code for the revised
spatially variant Koopman dehazing model.

## Repository structure

```text
SVKO/
├── train.py         # training, validation, checkpointing, and final testing
├── model.py         # State Lifter, U-Net backbone, Koopman operator, residual branch, decoder
├── metrics.py       # PSNR and SSIM
├── evaluator.py     # validation and paired test loop
├── data_loader.py   # paired datasets and data augmentation
├── test.py          # independent inference and paired evaluation
├── requirements.txt
└── README.md
```

## Model configuration

The current model contains:

- a zero-padded bijective State Lifter;
- a lightweight U-Net condition backbone;
- a spatially varying Cayley spectral Koopman operator;
- bounded spectral rates;
- a latent residual compensation branch;
- a linear RGB decoder.

The training objective is

```text
L_total = L_restore + L_SSIM + 0.2 L_frequency + 0.01 L_dyn
```

where `L_restore` is an L1 image loss and `L_dyn` is the MSE between the
pure Koopman-evolved latent state and the clear-image latent state.

## Environment

The experiments use:

- Python 3.10
- PyTorch 2.0.1
- CUDA 11.7
- FP32
- one NVIDIA GeForce RTX 4090

Install the dependencies with:

```bash
cd /data/HDD/ny2026/SVKO
python -m pip install -r requirements.txt
```

Use the CUDA-enabled PyTorch build appropriate for the local CUDA environment.

## Dataset layout

Each paired dataset must use the following directory structure:

```text
DATASET_ROOT/
├── Train/
│   ├── low/        # hazy images (the name hazy/ is also accepted)
│   └── GT/         # clear images
├── Val/
│   ├── low/
│   └── GT/
└── Test/
    ├── low/
    └── GT/
```

Hazy and clear images in each split must have identical filenames.

## Training

The following command trains on RRSHID-Thin with GPU 0:

```bash
CUDA_VISIBLE_DEVICES=0 python /data/HDD/ny2026/SVKO/train.py \
  --data-path /data/HDD/ny2026/thin_fog \
  --latent-dim 16 \
  --bases 8 \
  --epochs 1000 \
  --batch-size 2 \
  --image-size 256 \
  --lr 0.0001 \
  --workers 2 \
  --cpu-threads 2 \
  --seed 42 \
  --selection-split Val \
  --output-root /data/HDD/ny2026/SVKO/outputs \
  --name rrshid_thin_seed42
```

Recommended epoch and crop settings are:

| Dataset | Epochs | Crop size |
|---|---:|---:|
| RRSHID | 1000 | 256 |
| StateHaze1K | 1000 | 512 |
| Dense-Haze | 5000 | 512 |
| NH-HAZE | 5000 | 512 |
| DHID | 100 | 512 |

For rigorous evaluation, use `--selection-split Val`. The legacy experiment
that reported 24.2798 dB / 0.7100 selected checkpoints using the Test split;
this behavior remains available through `--selection-split Test` only for
reproducing that historical result.

Each run produces:

```text
RUN_DIRECTORY/
├── run_config.json
├── model_stats.json
├── training.csv
├── latest.pth
├── best_psnr.pth
├── best_ssim.pth
├── final_test.json
├── train_source.py
├── model_source.py
├── metrics.py
├── evaluator.py
└── data_loader.py
```

The training script automatically evaluates `best_psnr.pth` on the Test split
after the final epoch.

## Independent test-set evaluation

Evaluate a trained checkpoint and save all restored images:

```bash
CUDA_VISIBLE_DEVICES=0 python /data/HDD/ny2026/SVKO/test.py \
  --checkpoint /data/HDD/ny2026/SVKO/outputs/rrshid_thin_seed42/best_psnr.pth \
  --input /data/HDD/ny2026/thin_fog/Test/low \
  --target /data/HDD/ny2026/thin_fog/Test/GT \
  --output /data/HDD/ny2026/SVKO/test_results/rrshid_thin
```

The command prints the mean PSNR and SSIM over the paired Test set. Restored
PNG images are written to the directory specified by `--output`.

For unpaired real-world inference, omit `--target`:

```bash
CUDA_VISIBLE_DEVICES=0 python /data/HDD/ny2026/SVKO/test.py \
  --checkpoint CHECKPOINT_PATH \
  --input HAZY_IMAGE_DIRECTORY \
  --output RESTORED_IMAGE_DIRECTORY
```

## Optimization and augmentation

- AdamW: learning rate `1e-4`, weight decay `1e-6`, betas `(0.9, 0.999)`;
- cosine-annealing learning-rate schedule over the full training budget;
- gradient clipping with maximum L2 norm 0.5;
- paired random crop;
- paired horizontal and vertical flips;
- paired random 90/180/270-degree rotations;
- images converted to `[0,1]` tensors without mean/std normalization;
- deterministic initialization and data ordering controlled by `--seed`.

## Checkpoint format

Each checkpoint contains the model state, epoch, saved configuration, parameter
statistics, current selection metrics, and best selection metrics. Optimizer
and scheduler states are intentionally not saved, keeping release checkpoints
smaller.

## Notes

Model weights and datasets are not included in this source-only repository.
Please obtain each benchmark from its dataset owner and follow its license and
usage conditions.
