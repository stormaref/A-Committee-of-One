# A Committee of One: Detecting and Correcting Label Noise with Test-Time Augmentation

Aref Azizian, Kimia Norouzi, Mostafa Shamsi, and Rouhollah Ahmadian

Accepted at the **International Conference on Learning Representations (ICLR 2027)**. [BibTeX](#citation)

**TTACleaner** trains one Siamese network on noisy labels, freezes it, and predicts a class for
12 augmented views of each training image. If enough views disagree with the recorded label,
the cleaner replaces it when the views agree on an alternative and removes the image otherwise.
A fresh classifier then trains on the cleaned data.

![TTACleaner scores augmented views of a cat labeled as a dog. Disagreement with the recorded label and votes for the most common prediction determine whether to keep, relabel, or remove the image.](docs/ttacleaner.png)

*The paper's scoring diagram shows four of the twelve views. The colored votes illustrate the decision rule.*

## Installation

Use Python 3.9 or later and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/stormaref/A-Committee-of-One.git
cd A-Committee-of-One
uv sync
```

For plotting, use `uv sync --extra plots`. The runner selects CUDA when available and otherwise
uses the CPU. The first run downloads the dataset and ImageNet weights for the ResNet-34 detector.
Animal-10N requires [manual setup](#datasets-and-noise).

## Quickstart

Check the pipeline on CIFAR-10N with a short training schedule.

```bash
uv run python run_pipeline.py --dataset cifar10n --quick
uv run python run_pipeline.py --report --quick
```

Quick mode trains the detector for two epochs with 10,000 pairs per epoch, scores the **entire**
training set, then trains the downstream classifier for three epochs with one seed.
On a CPU, scoring all 50,000 images can still take a while.

To run the paper's CIFAR-10 experiment with 20% instance-dependent noise (IDN), use the full schedule.

```bash
uv run python run_pipeline.py --dataset cifar10-idn20
uv run python run_pipeline.py --report
```

This runs an ImageNet-pretrained ResNet-34 detector with CIFAR-10 normalization for up to
20 epochs (120,000 pairs per epoch). After cleaning at `td=10` and `tr=6`, it trains a
PreActResNet-34 from scratch for 100 epochs per seed (42, 43, 44). The [reported results](#results)
use one cleaned training set across those seeds.

### Outputs and reuse

| Mode | Default directory | Report |
|---|---|---|
| Full | `runs/<dataset>/` | `--report` includes both modes |
| Quick | `runs/quick/<dataset>/` | `--report --quick` shows only quick runs |

Each directory holds the per-image predictions (`tta_results.csv`), their detector settings and
checksum (`tta_metadata.json`), checkpoints, and the latest `summary.json`. Choose a different
`--out-dir` to keep multiple runs of the same dataset and mode. A report compares completed
runs with the paper and marks quick runs with `[quick]`.

To try another detection threshold after the full CIFAR-10 run, reuse its scores.

```bash
uv run python run_pipeline.py --dataset cifar10-idn20 --reuse-tta --td 9 --tr 6 --skip-downstream
```

This updates the run summary with cleaning metrics only. `--reuse-tta` checks the dataset,
mode, detector settings, CSV checksum and replayed labels. If the CSV is missing, the runner
trains the detector. If the CSV is incompatible or predates the metadata file, rerun without
`--reuse-tta` to regenerate it. To reuse a quick run, also pass `--quick`.

- `--td` and `--tr` override the detection and relabeling thresholds.
- `--seeds` sets the downstream seeds. `--skip-downstream` stops after cleaning.
- `--device` selects the training device. `--workers` sets the data loader worker count.
- On one NVIDIA T4, the paper's detector training and scoring took 1.6–3.0 hours for
  32×32 datasets and 8.8 hours for Animal-10N. Downstream training adds time per seed.

### Python API

After the full run, you can compare detection thresholds directly from the CSV.

```python
from siamesetta import CleanerConfig, TTACleaner

cleaner = TTACleaner(CleanerConfig(
    num_classes=10,
    results_save_path="runs/cifar10-idn20/tta_results.csv",
))
print(cleaner.sweep_thresholds([6, 8, 10, 12]))
print(cleaner.cleaning_composition(threshold=10, relabel_threshold=6))
```

<details>
<summary>Train and clean CIFAR-10 in Python with the paper's settings</summary>

Run this example from the repository root. It shares the runner's training recipes and
uses zero worker processes for interactive use. The dataset must return PIL images and labels and expose a mutable
`.targets` list. Synthetic noise changes the labels in place.

```python
from pathlib import Path

import torch
from torchvision.datasets import CIFAR10

from run_pipeline import DATASETS, SIAMESE_PARAMS
from siamesetta import (
    GLOBAL_SEED, CleanerConfig, DownstreamConfig, FinalModelTester,
    NoiseConfig, TTACleaner, set_global_seed,
)

set_global_seed(GLOBAL_SEED)
spec = DATASETS["cifar10-idn20"]
output = Path("runs/python/cifar10-idn20")
output.mkdir(parents=True, exist_ok=True)
train = CIFAR10("data", train=True, download=True)
settings = dict(
    num_classes=spec["num_classes"],
    normalize_mean=spec["mean"],
    normalize_std=spec["std"],
    device="cuda" if torch.cuda.is_available() else "cpu",
    num_workers=0,
)

cleaner = TTACleaner(CleanerConfig(
    **settings,
    **SIAMESE_PARAMS,
    epochs=spec["epochs"],
    num_pairs=spec["pairs"],
    noise=NoiseConfig(*spec["noise"]),
    checkpoint_path=str(output / "siamese.pth"),
    results_save_path=str(output / "tta_results.csv"),
))
cleaner.train_model(train, plot_progress=False)
cleaner.evaluate_with_tta(train)
cleaned, keep, scores = cleaner.calc_relabeling_report(
    spec["td"], spec["tr"], apply_to_dataset=train,
)

for seed in (42, 43, 44):
    config = DownstreamConfig(
        **settings,
        **spec["recipe"],
        test=spec["family"],
        arch=spec["arch"],
        total_epochs=100,
        patience=None,
        seed=seed,
        checkpoint_path=str(output / f"downstream_s{seed}.pth"),
    )
    history = FinalModelTester(config, train_dataset=cleaned).train(plot_progress=False)
    print(seed, history["test_accuracy"])
```

The Python example writes its own CSV and checkpoints. Use the CLI for cache verification
and aggregated reports.

</details>

## Method

The detector learns a normalized embedding with contrastive and cross-entropy losses. Its
classifier reads that embedding. In the comparison using the original ImageNet stem
(Appendix F.1), a separate classifier head on the backbone features reduced detection F1 by
1–5 points and increased the memorization ratio by a factor of 2.5–3.3.

For the main experiments, a 3×3 stride-1 convolution replaces the original stem convolution,
and the stem max-pool is removed. This preserves a 4×4 feature map at the last residual block
for 32×32 inputs. The [12 views](src/siamesetta/data/augmentations.py) come from a pool of
60 augmentations. Each image's views are scored in one batch.

### Choosing the thresholds

For each image, `mistakes` counts predictions that disagree with the recorded label.
`label_pred` is the most frequent prediction, and `mode_count` counts its votes.

| Condition | Action |
|---|---|
| `mistakes < td` | Keep the original label |
| `mistakes >= td` and `mode_count >= tr` | Replace the label with `label_pred` |
| `mistakes >= td` and `mode_count < tr` | Remove the image |

In the paper, we tried threshold pairs with both values at least 6 (half of the 12 views).
For each dataset and noise setting, we briefly trained a downstream classifier on each
candidate cleaned set and selected the pair with the highest accuracy on the noisy
validation split. Selection required no clean labels. The table reports detection F1
at that pair. The runner uses the selected pairs directly. A separate
[histogram-based selector](src/siamesetta/thresholds/) implements the alternative in the appendix.

## Datasets and noise

| Dataset | Runner argument | Noise | Input |
|---|---|---|---|
| CIFAR-10 | `cifar10-idn20`, `cifar10-idn30`, `cifar10-idn40` | Synthetic IDN | 32×32 |
| CIFAR-100 | `cifar100-idn20`, `cifar100-idn30`, `cifar100-idn40` | Synthetic IDN | 32×32 |
| Fashion-MNIST | `fmnist-idn20`, `fmnist-idn30`, `fmnist-idn40` | Synthetic IDN | 28×28 → 32×32 RGB |
| CIFAR-10N | `cifar10n` | Human annotations (`aggre_label`) | 32×32 |
| CIFAR-100N | `cifar100n` | Human annotations (`noisy_label`) | 32×32 |
| Animal-10N | `animal10n` | Web labels (~8% noise) | 64×64 |

The runner downloads CIFAR and Fashion-MNIST under `data/` by default. It saves the
[CIFAR-N annotations](https://github.com/UCSC-REAL/cifar-10-100n/tree/main/data)
as `data/cifar10n/data.pt` and `data/cifar100n/data.pt`. Use `--data-dir` to change that root.

For Animal-10N, obtain the dataset from its authors and pass `--animal-root DIR`, where
`DIR` contains `training/` and `testing/`. Use the native 64×64 images. The cleaner rescales
the spatial parameters of the augmentations for that resolution.

For custom experiments, `NoiseConfig(type, level)` supports `idn` (instance-dependent),
`iin` (uniform), `cifar10n`, `cifar100n`, and `none` for datasets with existing noisy labels.

## Results

These are the paper's results at the selected thresholds. F1 treats a wrong label as the
positive class. Test accuracy is the mean ± sample standard deviation in percent across
three downstream seeds. GPU nondeterminism can cause small differences between runs.

| Dataset | Noise | td/tr | F1 | Noise before → after | Correct labels Δ | Kept | Test acc. (%) |
|---|---|---|---|---|---|---|---|
| CIFAR-10 | IDN 20% | 10/6 | 0.9391 | 20.47% → 2.93% | +8,498 | 99.45% | 93.93 ± 0.39 |
| CIFAR-10 | IDN 30% | 10/6 | 0.9491 | 29.92% → 4.11% | +12,501 | 99.16% | 93.28 ± 0.06 |
| CIFAR-10 | IDN 40% | 9/6 | 0.9421 | 40.02% → 5.77% | +16,263 | 98.17% | 91.95 ± 0.46 |
| CIFAR-100 | IDN 20% | 12/6 | 0.7888 | 20.78% → 8.63% | +4,287 | 96.09% | 73.23 ± 0.19 |
| CIFAR-100 | IDN 30% | 12/6 | 0.7888 | 30.25% → 13.10% | +5,785 | 93.58% | 70.39 ± 0.21 |
| CIFAR-100 | IDN 40% | 11/6 | 0.8009 | 40.25% → 17.02% | +6,646 | 88.02% | 67.15 ± 0.32 |
| Fashion-MNIST | IDN 20% | 10/6 | 0.9564 | 20.63% → 2.46% | +10,748 | 99.74% | 94.80 ± 0.06 |
| Fashion-MNIST | IDN 30% | 9/6 | 0.9557 | 30.01% → 3.33% | +15,629 | 99.35% | 93.90 ± 0.12 |
| Fashion-MNIST | IDN 40% | 9/6 | 0.9403 | 40.02% → 6.56% | +19,541 | 99.05% | 91.69 ± 0.20 |
| CIFAR-10N | human (aggre) | 9/6 | 0.7238 | 9.01% → 4.60% | +1,964 | 99.49% | 93.90 ± 0.11 |
| CIFAR-100N | human (noisy) | 10/6 | 0.6756 | 40.20% → 28.42% | +1,121 | 86.68% | 60.52 ± 0.38 |
| Animal-10N | real web (~8%) | 7/10 | n/a | n/a | n/a | 88.95% | 87.11 ± 0.44 |

**Correct labels Δ** counts the change in the number of retained, correctly labeled examples
relative to the original training set. **Kept** is the fraction of images retained after cleaning.
Animal-10N has no clean training labels, so F1 and label correctness cannot be measured.
At `td=7` and `tr=10`, the method retained 44,477 of 50,000 images (88.95%).

## Repository layout

```text
run_pipeline.py       Run one benchmark at the reported thresholds or compare saved summaries
src/siamesetta/
  config.py           Detector, noise, and downstream configuration
  seed.py             Random seeds and data loader initialization
  losses.py           Contrastive loss
  tuning.py           Optuna searches for detector and downstream recipes
  nets/               Siamese network and downstream classifiers
  data/               Dataset loaders, noise injection, and augmentations
  training/           Training and evaluation
  pipeline/           TTACleaner and FinalModelTester
  thresholds/         Histogram-based threshold selection
```

Each CSV row contains `index`, `noisy_label`, `is_noisy`, `real_label`, `mistakes`, `label_pred`,
`mode_count`, and `preds`. Use the same backbone and architecture settings when loading a
checkpoint. The runner covers the 12 benchmark configurations above. The paper's ablations
and threshold search are separate experiments.

## Citation

```bibtex
@inproceedings{azizian2027committee,
  title     = {{A Committee of One: Detecting and Correcting Label Noise with Test-Time Augmentation}},
  author    = {Azizian, Aref and Norouzi, Kimia and Shamsi, Mostafa and Ahmadian, Rouhollah},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  note      = {Accepted}
}
```

## License

[MIT](LICENSE)
