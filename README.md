# A Committee of One: Detecting and Correcting Label Noise with Test-Time Augmentation

Aref Azizian, Kimia Norouzi, Mostafa Shamsi, and Rouhollah Ahmadian

Accepted at the International Conference on Learning Representations (ICLR 2027).

Code for **TTACleaner**, which detects and cleans noisy labels using a Siamese network and
test-time augmentation (TTA) consistency.

The idea: if a network trained on noisy data keeps predicting a class other than the stored
label across many augmented views of an image, that label is probably wrong. TTACleaner flags
those samples, relabels the ones the views agree on, and removes the rest. A separate
classifier trained on the cleaned set measures what the cleaning is worth.

## Method

```
noisy training set
      │
      ▼
① Siamese training ── ResNet backbone, contrastive + cross-entropy loss.
      │               The classifier head reads the L2-normalised embedding.
      ▼
② TTA scoring ─────── each sample is classified under k = 12 augmented views
      │               → mistakes    views disagreeing with the stored label
      │               → label_pred  the modal predicted class
      │               → mode_count  how many views chose label_pred
      ▼
③ Detection ───────── mistakes ≥ td            ⇒ flagged as noisy
      ▼
④ Cleaning ────────── flagged and mode_count ≥ tr ⇒ relabel to label_pred
      │               flagged and mode_count < tr ⇒ remove
      ▼
⑤ Downstream ──────── train a fresh classifier (PreActResNet by default) on the cleaned set
```

Two thresholds, not to be confused:

- **`td`** (detection) decides *which* samples are noisy.
- **`tr`** (relabel) decides *what to do* with a flagged sample.

Both are floored at `ceil(k/2)`. Below that, a sample would be flagged when only a minority of
views doubted it, or relabelled to a class most views rejected.

Design choices worth knowing about:

- **The classifier reads the L2-normalised contrastive embedding.** Appendix F.1 of the paper
  compares this with a separate normalised classifier head on the backbone features. In two
  matched comparisons using an earlier stem, the separate head cost 1.5 and 5.1 points of
  detection F1 and raised the memorisation ratio 3.4 to 6.1×.
- **The backbone is fully adapted to 32×32 inputs**: a 3×3 stride-1 `conv1` and no stem
  max-pool, so `layer4` pools a 4×4 map rather than 2×2.
- **The 12 voting views (`BEST_12`) were selected empirically** from a pool of 60 candidate
  augmentations (`siamesetta/data/augmentations.py`). Spatial parameters are rescaled when a
  dataset runs at a resolution other than 32×32.
- **TTA inference is one forward pass per sample**: all *k* views are batched together.
- **Everything is seeded** from a single `GLOBAL_SEED`, which covers the noise realisation,
  the splits, pair sampling, the augmentations and weight initialisation.

## Datasets and noise

| dataset | noise | resolution | classes |
|---|---|---|---|
| CIFAR-10 | synthetic instance-dependent (IDN) 20 / 30 / 40% | 32×32 | 10 |
| CIFAR-100 | synthetic IDN 20 / 30 / 40% | 32×32 | 100 |
| Fashion-MNIST | synthetic IDN 20 / 30 / 40% | 28×28 → 32×32 RGB | 10 |
| CIFAR-10N | real human annotation (`aggre_label`, 9.01%) | 32×32 | 10 |
| CIFAR-100N | real human annotation (`noisy_label`, 40.20%) | 32×32 | 100 |
| Animal-10N | real web noise (~8%), no clean labels | 64×64 (native) | 10 |

The synthetic and CIFAR-N datasets ship with clean labels, so detection is scored as binary
noisy-vs-clean F1. Animal-10N has no clean training labels, so on that dataset only the
downstream accuracy can be measured.

Noise is set with `NoiseConfig(type, level)`:

- `"idn"`: instance-dependent noise
- `"iin"`: uniform noise
- `"cifar10n"` / `"cifar100n"`: real annotator labels
- `"none"`: data that is already noisy

The CIFAR-N label files are not included in the repository. `run_pipeline.py` fetches them
from the official release (<http://noisylabels.com>) into `data/cifar10n/data.pt` and
`data/cifar100n/data.pt`.

## Results

Every dataset runs at a fixed operating point `td/tr`, hardcoded in `run_pipeline.py`.
Downstream accuracy is the mean ± std of test accuracy over seeds 42, 43 and 44, for a
classifier trained on the cleaned set.

| dataset | noise | td/tr | detection F1 | noise before → after | correct labels Δ | kept | downstream test acc. |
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
| Animal-10N | real web (~8%) | 7/10 | n/a | n/a | n/a | — | 87.11 ± 0.44 |

- *Correct labels Δ* is the change in the number of training samples whose label, after any
  relabelling, matches the true class, compared with not cleaning at all.
- *Kept* is the share of the training set that survives cleaning.
- Animal-10N has no clean training labels, so detection and label-accounting columns cannot
  be computed. It runs at its native 64×64 resolution; everything else runs at 32×32.

## Installation

Requires Python ≥ 3.9 and PyTorch.

```bash
pip install -e .            # core: torch, torchvision, optuna, scikit-learn, pandas, ...
pip install -e ".[plots]"   # optional: matplotlib/seaborn for the plotting helpers
```

On first construction, `SiameseNetwork` downloads ImageNet ResNet weights through torchvision.

## Quickstart

```python
import torchvision
from siamesetta import (TTACleaner, CleanerConfig, NoiseConfig,
                        FinalModelTester, DownstreamConfig)

# Training data must yield (PIL_image, label) and expose a mutable .targets list.
# Do not pre-apply ToTensor: TTACleaner applies its own transforms.
train = torchvision.datasets.CIFAR10("data", train=True, download=True)

cfg = CleanerConfig(num_classes=10, device="cuda", epochs=20, k_variants=12,
                    noise=NoiseConfig("idn", 0.2),        # injects noise in place
                    results_save_path="results/tta.csv")
cleaner = TTACleaner(cfg)

cleaner.train_model(train)                 # ① Siamese training (stratified 90/10 split)
cleaner.evaluate_with_tta(train)           # ② per-sample TTA scoring -> CSV

print(cleaner.sweep_thresholds([6, 8, 10, 12]))            # ③ detection F1 per td
print(cleaner.calc_cleaning_report(threshold=10))          #    precision / recall / F1

cleaned, keep, score = cleaner.calc_relabeling_report(     # ④ relabel or remove
    10, 6, apply_to_dataset=train)

tester = FinalModelTester(DownstreamConfig(num_classes=10, test="cifar10"),
                          train_dataset=cleaned)            # ⑤ downstream classifier
tester.train()
```

Every report (`sweep_thresholds`, `calc_cleaning_report`, `calc_relabeling_report`, and the
plotting helpers) reads the per-sample CSV written by `evaluate_with_tta`. Once that CSV
exists, you can re-run threshold selection and cleaning analysis without retraining: point
`CleanerConfig.results_save_path` at the file and call the report methods directly.

Fashion-MNIST and Animal-10N need their dataset classes (`FashionMNISTDataset`,
`Animal10NDataset`), which handle resizing and grayscale-to-RGB conversion at load time.

## Running an experiment

`run_pipeline.py` runs one dataset end to end with the paper's settings: Siamese training,
TTA scoring, detection, cleaning, then the downstream classifier over three seeds. It ends
by printing a results table.

```bash
python run_pipeline.py --dataset cifar10-idn20        # full run
python run_pipeline.py --dataset cifar10n --quick     # smoke test: tiny schedule, one seed
python run_pipeline.py --report                       # one table over every finished run
```

Datasets: `cifar10-idn{20,30,40}`, `cifar100-idn{20,30,40}`, `fmnist-idn{20,30,40}`,
`cifar10n`, `cifar100n`, `animal10n`.

- **Data.** CIFAR-10/100 and Fashion-MNIST download into `data/` automatically, and so do the
  CIFAR-N label files. Animal-10N has to be obtained from its authors: pass
  `--animal-root DIR`, where `DIR` holds its `training/` and `testing/` folders.
- **Outputs.** These go to `runs/<dataset>/`: the per-sample TTA CSV (`tta_results.csv`), the
  checkpoints, and `summary.json`. `--report` reads the summaries and prints your numbers
  next to the paper's.
- **Useful flags.**
  - `--reuse-tta` skips Siamese training when that dataset's CSV already exists, and
    replays the identical noisy labels.
  - `--skip-downstream` stops after cleaning.
  - `--td`/`--tr` override the operating point.
  - `--seeds` changes the downstream seeds.
  - `--device` defaults to CUDA when available.
- **Cost.** A single GPU was used throughout. On a T4, a 32×32 dataset takes roughly 2–3 h
  for detection and about 1.5 h per downstream seed. Animal-10N at 64×64 costs about 4× that.
- **Reproducibility.** Everything is seeded from `GLOBAL_SEED = 42`, so the injected noise is
  identical run to run. GPU non-determinism still leaves a small spread.

## Repository layout

```
src/siamesetta/
  config.py          CleanerConfig, DownstreamConfig, NoiseConfig, normalisation constants
  seed.py            GLOBAL_SEED and seeding helpers
  losses.py          ContrastiveLoss
  tuning.py          Optuna search for the Siamese phase and the downstream classifier
  nets/              Siamese network + backbones; PreActResNet, WideResNet and the
                     downstream classifier registry
  data/              datasets, noise injectors, transforms, the 60-view TTA pool / BEST_12
  training/          Siamese trainer and evaluation
  pipeline/          TTACleaner (detection + cleaning), FinalModelTester (downstream)
  thresholds/        label-free td selection (mixture model, selection rule, premise check)
run_pipeline.py      one-command reproduction of every experiment
```

## Notes

- **Per-sample CSV columns:** `index, noisy_label, is_noisy, real_label, mistakes,
  label_pred, mode_count, preds`. `is_noisy` round-trips through CSV as a string, so coerce
  it before boolean masking.
- **Checkpoints are not portable** across backbones, downstream architectures, or the
  `stem_maxpool` / `final_bn` / `resnet_d` switches.
- Some code comments refer to internal experiment logs that are not part of this release.

## License

MIT. See [LICENSE](LICENSE).
