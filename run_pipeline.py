#!/usr/bin/env python
"""Run the TTACleaner pipeline end to end on one dataset, at the paper's settings."""

import argparse
import copy
import glob
import json
import os
import statistics
import urllib.request
from dataclasses import replace

import pandas as pd
import torch
from torchvision import datasets

from siamesetta import (
    CIFAR10_MEAN, CIFAR10_STD, CIFAR100_MEAN, CIFAR100_STD, FMNIST_MEAN, FMNIST_STD,
    GLOBAL_SEED, Animal10NDataset, CleanerConfig, DownstreamConfig, FashionMNISTDataset,
    FinalModelTester, NoiseConfig, TTACleaner, set_global_seed,
)

SIAMESE_PARAMS = dict(lr=3.968872475521535e-04, weight_decay=5.784316049472408e-04,
                      embedding_dim=128, backbone="resnet34")

T3 = dict(lr=7.47599299995651e-04, weight_decay=2.3423849847112912e-04,
          label_smoothing=0.05, warmup_epochs=3)
T1 = dict(lr=1.5958573588141277e-03, weight_decay=1.2087541473056965e-06,
          label_smoothing=0.0, warmup_epochs=5)
T10 = dict(lr=4.394733725793008e-03, weight_decay=1.0567900894501647e-06,
           label_smoothing=0.05, warmup_epochs=5)
SGD_FMNIST = dict(optimizer="sgd", lr=0.13066631830958034, weight_decay=3.2447665928510646e-04,
                  momentum=0.9, lr_schedule="cosine", label_smoothing=0.1, warmup_epochs=3)

CIFAR10 = dict(family="cifar10", num_classes=10, mean=CIFAR10_MEAN, std=CIFAR10_STD)
CIFAR100 = dict(family="cifar100", num_classes=100, mean=CIFAR100_MEAN, std=CIFAR100_STD)
FMNIST = dict(family="fmnist", num_classes=10, mean=FMNIST_MEAN, std=FMNIST_STD)
ANIMAL = dict(family="animal", num_classes=10, mean=CIFAR10_MEAN, std=CIFAR10_STD)

DATASETS = {
    "cifar10-idn20":  dict(CIFAR10,  noise=("idn", 0.2), epochs=20, pairs=120_000, td=10, tr=6,
                           arch="preactresnet34", recipe=T3, paper=(93.93, 0.39)),
    "cifar10-idn30":  dict(CIFAR10,  noise=("idn", 0.3), epochs=20, pairs=120_000, td=10, tr=6,
                           arch="preactresnet34", recipe=T3, paper=(93.28, 0.06)),
    "cifar10-idn40":  dict(CIFAR10,  noise=("idn", 0.4), epochs=20, pairs=120_000, td=9,  tr=6,
                           arch="preactresnet34", recipe=T3, paper=(91.95, 0.46)),
    "cifar100-idn20": dict(CIFAR100, noise=("idn", 0.2), epochs=25, pairs=150_000, td=12, tr=6,
                           arch="preactresnet34", recipe=T3, paper=(73.23, 0.19)),
    "cifar100-idn30": dict(CIFAR100, noise=("idn", 0.3), epochs=25, pairs=150_000, td=12, tr=6,
                           arch="preactresnet34", recipe=T3, paper=(70.39, 0.21)),
    "cifar100-idn40": dict(CIFAR100, noise=("idn", 0.4), epochs=25, pairs=150_000, td=11, tr=6,
                           arch="preactresnet34", recipe=T3, paper=(67.15, 0.32)),
    "fmnist-idn20":   dict(FMNIST,   noise=("idn", 0.2), epochs=20, pairs=144_000, td=10, tr=6,
                           arch="preactresnet18", recipe=SGD_FMNIST, paper=(94.80, 0.06)),
    "fmnist-idn30":   dict(FMNIST,   noise=("idn", 0.3), epochs=20, pairs=144_000, td=9,  tr=6,
                           arch="preactresnet18", recipe=T3, paper=(93.90, 0.12)),
    "fmnist-idn40":   dict(FMNIST,   noise=("idn", 0.4), epochs=20, pairs=144_000, td=9,  tr=6,
                           arch="preactresnet18", recipe=T1, paper=(91.69, 0.20)),
    "cifar10n":       dict(CIFAR10,  noise=("cifar10n",), epochs=20, pairs=120_000, td=9, tr=6,
                           arch="preactresnet34", recipe=T10, paper=(93.90, 0.11)),
    "cifar100n":      dict(CIFAR100, noise=("cifar100n",), epochs=30, pairs=200_000, td=10, tr=6,
                           arch="preactresnet34", recipe=T3, paper=(60.52, 0.38)),
    "animal10n":      dict(ANIMAL,   noise=("none",), epochs=30, pairs=200_000, td=7, tr=10,
                           arch="preactresnet34", recipe=T1, image_size=64, paper=(87.11, 0.44)),
}

HUMAN_LABELS = {
    "cifar10n": "https://raw.githubusercontent.com/UCSC-REAL/cifar-10-100n/main/data/CIFAR-10_human.pt",
    "cifar100n": "https://raw.githubusercontent.com/UCSC-REAL/cifar-10-100n/main/data/CIFAR-100_human.pt",
}


def _pct(x):
    """Accuracies come back as fractions in some places and percents in others."""
    return 100.0 * x if x is not None and x <= 1.0 else x


def load_splits(name, spec, args):
    """(train, test) as untransformed (PIL, label) datasets at the working resolution."""
    fam, root = spec["family"], args.data_dir
    if fam == "cifar10":
        return (datasets.CIFAR10(root, train=True, download=True),
                datasets.CIFAR10(root, train=False, download=True))
    if fam == "cifar100":
        return (datasets.CIFAR100(root, train=True, download=True),
                datasets.CIFAR100(root, train=False, download=True))
    if fam == "fmnist":
        return (FashionMNISTDataset(root, train=True, download=True),
                FashionMNISTDataset(root, train=False, download=True))
    size = spec.get("image_size", 32)
    for split in ("training", "testing"):
        if not os.path.isdir(os.path.join(args.animal_root, split)):
            raise SystemExit(f"Animal-10N not found: expected {args.animal_root}/{split}/ "
                             "(download it from the dataset authors, then pass --animal-root).")
    return (Animal10NDataset(os.path.join(args.animal_root, "training"), image_size=size),
            Animal10NDataset(os.path.join(args.animal_root, "testing"), image_size=size))


def noise_config(name, spec, args):
    kind, *level = spec["noise"]
    if kind in HUMAN_LABELS:
        path = os.path.join(args.data_dir, kind, "data.pt")
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            print(f"downloading {kind} labels -> {path}")
            urllib.request.urlretrieve(HUMAN_LABELS[kind], path)
        return NoiseConfig(kind, human_path=path)
    return NoiseConfig(kind, *level)


def cleaning_stats(csv_path, td, tr, labelled):
    df = pd.read_csv(csv_path)
    flagged = df["mistakes"] >= td
    relabel = flagged & (df["mode_count"] >= tr)
    remove = flagged & ~relabel
    out = dict(n=len(df), flagged=int(flagged.sum()), relabeled=int(relabel.sum()),
               removed=int(remove.sum()), kept=int(len(df) - remove.sum()))
    if labelled:
        final = df["noisy_label"].where(~relabel, df["label_pred"])
        correct_before = int((df["noisy_label"] == df["real_label"]).sum())
        correct_after = int(((final == df["real_label"]) & ~remove).sum())
        out.update(noise_before=1 - correct_before / len(df),
                   noise_after=1 - correct_after / out["kept"],
                   correct_delta=correct_after - correct_before)
    return out


def run(name, args):
    spec = DATASETS[name]
    td, tr = args.td or spec["td"], args.tr or spec["tr"]
    size = spec.get("image_size", 32)
    scale = (size // 32) ** 2
    batch, accum = 256 // scale, scale
    labelled = spec["noise"][0] != "none"
    out_dir = os.path.join(args.out_dir, name)
    os.makedirs(out_dir, exist_ok=True)
    tta_csv = os.path.join(out_dir, "tta_results.csv")

    epochs, pairs = spec["epochs"], spec["pairs"]
    ds_epochs, seeds = args.downstream_epochs, args.seeds
    if args.quick:
        epochs, pairs, ds_epochs, seeds = 2, 10_000, 3, seeds[:1]

    set_global_seed(GLOBAL_SEED)
    train_ds, test_ds = load_splits(name, spec, args)
    noisy_ds = copy.deepcopy(train_ds)
    cfg = CleanerConfig(
        num_classes=spec["num_classes"], device=args.device, epochs=epochs, num_pairs=pairs,
        batch_size=batch, grad_accum_steps=accum, num_workers=args.workers, patience=10,
        k_variants=12, image_size=size, noise=noise_config(name, spec, args),
        results_save_path=tta_csv, checkpoint_path=os.path.join(out_dir, "siamese.pth"),
        normalize_mean=spec["mean"], normalize_std=spec["std"], **SIAMESE_PARAMS)
    cleaner = TTACleaner(cfg)

    summary = dict(dataset=name, td=td, tr=tr, quick=args.quick)
    if args.reuse_tta and os.path.exists(tta_csv):
        print(f"[1-2/5] reusing {tta_csv}; replaying the identical noisy labels")
        cleaner._setup_noise_adder(noisy_ds)
    else:
        print(f"[1/5] Siamese training ({epochs} epochs, {pairs:,} pairs/epoch)")
        cleaner.train_model(noisy_ds, use_validation=True, plot_progress=False)
        summary["siamese_test_acc"] = _pct(cleaner.test_model(test_ds)[0])
        print(f"[2/5] TTA scoring over k=12 views -> {tta_csv}")
        cleaner.evaluate_with_tta(noisy_ds)

    if labelled:
        det = cleaner.calc_cleaning_report(threshold=td)
        summary.update(f1=det["f1"], precision=det["precision"], recall=det["recall"])
        print(f"[3/5] detection at td={td}: F1 {det['f1']:.4f}  "
              f"P {det['precision']:.4f}  R {det['recall']:.4f}")
    else:
        print("[3/5] no clean labels for this dataset -- detection F1 is not computable")
    summary.update(cleaning_stats(tta_csv, td, tr, labelled))

    cleaned_ds, _, _ = cleaner.calc_relabeling_report(td, tr, apply_to_dataset=noisy_ds)
    print(f"[4/5] cleaning at td/tr={td}/{tr}: relabeled {summary['relabeled']:,}, "
          f"removed {summary['removed']:,}, kept {summary['kept']:,}/{summary['n']:,}")

    if not args.skip_downstream:
        base = DownstreamConfig(
            num_classes=spec["num_classes"], test=spec["family"], test_root=(
                os.path.join(args.animal_root, "testing") if spec["family"] == "animal" else None),
            device=args.device, arch=spec["arch"], total_epochs=ds_epochs, patience=None,
            num_workers=args.workers, train_batch_size=batch, grad_accum_steps=accum,
            image_size=size, normalize_mean=spec["mean"], normalize_std=spec["std"],
            **spec["recipe"])
        accs = []
        for seed in seeds:
            print(f"[5/5] downstream {spec['arch']}, {ds_epochs} epochs, seed {seed}")
            cfg_s = replace(base, seed=seed, label=f"CLEANED seed={seed}",
                            checkpoint_path=os.path.join(out_dir, f"downstream_s{seed}.pth"))
            hist = FinalModelTester(cfg_s, train_dataset=cleaned_ds).train(plot_progress=False)
            accs.append(_pct(hist["test_accuracy"]))
        summary.update(acc_mean=statistics.mean(accs),
                       acc_std=statistics.stdev(accs) if len(accs) > 1 else 0.0,
                       acc_seeds=accs)

    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print_table([summary])


def print_table(rows):
    head = ("dataset", "td/tr", "F1", "noise before -> after", "correct Δ", "kept",
            "test acc (yours)", "test acc (paper)")
    lines = [head]
    for s in rows:
        spec = DATASETS[s["dataset"]]
        noise = (f"{s['noise_before']:.2%} -> {s['noise_after']:.2%}"
                 if "noise_before" in s else "n/a (no clean labels)")
        acc = (f"{s['acc_mean']:.2f} ± {s['acc_std']:.2f} (n={len(s['acc_seeds'])})"
               if "acc_mean" in s else "—")
        if s.get("quick"):
            acc += "  [quick]"
        lines.append((s["dataset"], f"{s['td']}/{s['tr']}",
                      f"{s['f1']:.4f}" if "f1" in s else "n/a",
                      noise, f"{s['correct_delta']:+,}" if "correct_delta" in s else "n/a",
                      f"{s['kept'] / s['n']:.2%}", acc,
                      "{:.2f} ± {:.2f}".format(*spec["paper"])))
    widths = [max(len(str(r[i])) for r in lines) for i in range(len(head))]
    fmt = lambda r: "| " + " | ".join(str(c).ljust(w) for c, w in zip(r, widths)) + " |"
    print("\n" + fmt(lines[0]))
    print("|" + "|".join("-" * (w + 2) for w in widths) + "|")
    for r in lines[1:]:
        print(fmt(r))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=sorted(DATASETS), help="which experiment to run")
    p.add_argument("--report", action="store_true",
                   help="print the results table over every finished run and exit")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44],
                   help="downstream seeds (default: 42 43 44, as in the paper)")
    p.add_argument("--downstream-epochs", type=int, default=100)
    p.add_argument("--td", type=int, help="override the paper's detection threshold")
    p.add_argument("--tr", type=int, help="override the paper's relabel threshold")
    p.add_argument("--reuse-tta", action="store_true",
                   help="skip Siamese training + TTA if runs/<dataset>/tta_results.csv exists")
    p.add_argument("--skip-downstream", action="store_true",
                   help="stop after cleaning (detection and cleaning numbers only)")
    p.add_argument("--quick", action="store_true",
                   help="tiny schedule and one seed: checks the pipeline runs, not the numbers")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--animal-root", default="data/Animal10N",
                   help="directory holding Animal-10N's training/ and testing/")
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()

    if args.report:
        rows = [json.load(open(f)) for f in sorted(glob.glob(
            os.path.join(args.out_dir, "*", "summary.json")))]
        if not rows:
            raise SystemExit(f"no finished runs under {args.out_dir}/")
        order = list(DATASETS)
        print_table(sorted(rows, key=lambda s: order.index(s["dataset"])))
    elif args.dataset:
        run(args.dataset, args)
    else:
        p.error("pass --dataset NAME or --report")


if __name__ == "__main__":
    main()
