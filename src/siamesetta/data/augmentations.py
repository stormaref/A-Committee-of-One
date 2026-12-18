"""The named pool of TTA views, and the set the pipeline votes with."""
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import torch
from torchvision import transforms

try:
    from torchvision.transforms import v2
except ImportError:
    v2 = None

Stats = Tuple[float, ...]

BEST_12: List[str] = [
    "hflip", "crop", "crop+hflip", "affine", "combo",
    "sharpen-2", "sharpen-8", "highpass-1.0", "highpass-2.0",
    "invert", "rot-30", "zoom-22",
]


def _kernel(sigma: float) -> int:
    """Odd Gaussian kernel size wide enough not to truncate the Gaussian."""
    return int(min(31, max(3, 2 * round(2 * sigma) + 1)))


def _highpass(sigma: float):
    """Keep edges, discard low-frequency content — the complement of blur."""
    k = _kernel(sigma)

    def op(t: torch.Tensor) -> torch.Tensor:
        return (t - transforms.functional.gaussian_blur(t, k, sigma) + 0.5).clamp(0.0, 1.0)
    return op


def _patch_shuffle(n: int):
    """Destroy global layout, keep local texture — forces a texture-only decision."""
    def op(t: torch.Tensor) -> torch.Tensor:
        c, h, w = t.shape
        s = h // n
        blocks = t.reshape(c, n, s, n, s).permute(1, 3, 0, 2, 4).reshape(n * n, c, s, s)
        blocks = blocks[torch.randperm(n * n)]
        return blocks.reshape(n, n, c, s, s).permute(2, 0, 3, 1, 4).reshape(c, h, w)
    return op


def _px(extent: float, image_size: int) -> int:
    """A 32x32-relative pixel extent, rescaled to `image_size` (>=1)."""
    return max(1, int(round(extent * image_size / 32.0)))


def _sig(sigma: float, image_size: int) -> float:
    """A 32x32-relative spatial sigma, rescaled to `image_size`."""
    return sigma * image_size / 32.0


def _build_specs(image_size: int = 32) -> "OrderedDict[str, Tuple[str, list, list]]":
    """The full candidate pool, with spatial parameters rescaled to `image_size`."""
    px, sig = (lambda e: _px(e, image_size)), (lambda g: _sig(g, image_size))
    pad = max(1, image_size // 8)

    specs: "OrderedDict[str, Tuple[str, list, list]]" = OrderedDict([
        ("hflip",         ("geometry", [transforms.RandomHorizontalFlip(p=1.0)], [])),
        ("crop",          ("geometry", [transforms.RandomCrop(image_size, padding=pad)], [])),
        ("crop+hflip",    ("geometry", [transforms.RandomCrop(image_size, padding=pad),
                                        transforms.RandomHorizontalFlip(p=1.0)], [])),
        ("affine",        ("geometry", [transforms.RandomAffine(degrees=15, translate=(0.1, 0.1),
                                                                shear=10)], [])),
        ("combo",         ("geometry", [transforms.RandomCrop(image_size, padding=pad),
                                        transforms.RandomHorizontalFlip(p=1.0),
                                        transforms.ColorJitter(brightness=0.3, contrast=0.3,
                                                               saturation=0.2),
                                        transforms.RandomAffine(degrees=10,
                                                                translate=(0.05, 0.05))], [])),

        ("sharpen-1.5",   ("frequency", [transforms.RandomAdjustSharpness(1.5, p=1.0)], [])),
        ("sharpen-2",     ("frequency", [transforms.RandomAdjustSharpness(2.0, p=1.0)], [])),
        ("sharpen-3",     ("frequency", [transforms.RandomAdjustSharpness(3.0, p=1.0)], [])),
        ("sharpen-5",     ("frequency", [transforms.RandomAdjustSharpness(5.0, p=1.0)], [])),
        ("sharpen-8",     ("frequency", [transforms.RandomAdjustSharpness(8.0, p=1.0)], [])),
        ("blur-1.0",      ("frequency", [transforms.GaussianBlur(_kernel(sig(1.0)),
                                                                 (sig(1.0), sig(1.0)))], [])),
        ("blur-1.8",      ("frequency", [transforms.GaussianBlur(_kernel(sig(1.8)),
                                                                 (sig(1.8), sig(1.8)))], [])),
        ("highpass-1.0",  ("frequency", [], [transforms.Lambda(_highpass(sig(1.0)))])),
        ("highpass-1.5",  ("frequency", [], [transforms.Lambda(_highpass(sig(1.5)))])),
        ("highpass-2.0",  ("frequency", [], [transforms.Lambda(_highpass(sig(2.0)))])),
        ("highpass-3.0",  ("frequency", [], [transforms.Lambda(_highpass(sig(3.0)))])),
        ("highpass-4.0",  ("frequency", [], [transforms.Lambda(_highpass(sig(4.0)))])),

        ("equalize",      ("colour", [transforms.RandomEqualize(p=1.0)], [])),
        ("autocontrast",  ("colour", [transforms.RandomAutocontrast(p=1.0)], [])),
        ("invert",        ("colour", [transforms.RandomInvert(p=1.0)], [])),
        ("solarize-128",  ("colour", [transforms.RandomSolarize(128, p=1.0)], [])),
        ("solarize-160",  ("colour", [transforms.RandomSolarize(160, p=1.0)], [])),
        ("solarize-200",  ("colour", [transforms.RandomSolarize(200, p=1.0)], [])),
        ("posterize-2",   ("colour", [transforms.RandomPosterize(2, p=1.0)], [])),
        ("posterize-3",   ("colour", [transforms.RandomPosterize(3, p=1.0)], [])),
        ("posterize-4",   ("colour", [transforms.RandomPosterize(4, p=1.0)], [])),
        ("hue-0.10",      ("colour", [transforms.ColorJitter(hue=(0.10, 0.10))], [])),
        ("hue-0.15",      ("colour", [transforms.ColorJitter(hue=(0.15, 0.15))], [])),
        ("hue-quarter",   ("colour", [transforms.ColorJitter(hue=(0.25, 0.25))], [])),
        ("hue-0.35",      ("colour", [transforms.ColorJitter(hue=(0.35, 0.35))], [])),
        ("hue-neg0.25",   ("colour", [transforms.ColorJitter(hue=(-0.25, -0.25))], [])),
        ("desaturate-0.3", ("colour", [transforms.ColorJitter(saturation=(0.3, 0.3))], [])),
        ("contrast-0.5",  ("contrast", [transforms.ColorJitter(contrast=(0.5, 0.5))], [])),
        ("contrast-0.65", ("contrast", [transforms.ColorJitter(contrast=(0.65, 0.65))], [])),
        ("brightness-0.6", ("contrast", [transforms.ColorJitter(brightness=(0.6, 0.6))], [])),

        ("downsample-16", ("resolution", [transforms.Resize(px(16)),
                                          transforms.Resize(image_size)], [])),
        ("downsample-12", ("resolution", [transforms.Resize(px(12)),
                                          transforms.Resize(image_size)], [])),
        ("downsample-8",  ("resolution", [transforms.Resize(px(8)),
                                          transforms.Resize(image_size)], [])),

        ("cutout-6",      ("occlusion", [], [transforms.RandomErasing(
            p=1.0, scale=((6 / 32) ** 2,) * 2, ratio=(1.0, 1.0), value=0)])),
        ("cutout-10",     ("occlusion", [], [transforms.RandomErasing(
            p=1.0, scale=((10 / 32) ** 2,) * 2, ratio=(1.0, 1.0), value=0)])),
        ("cutout-12",     ("occlusion", [], [transforms.RandomErasing(
            p=1.0, scale=((12 / 32) ** 2,) * 2, ratio=(1.0, 1.0), value=0)])),
        ("cutout-16",     ("occlusion", [], [transforms.RandomErasing(
            p=1.0, scale=((16 / 32) ** 2,) * 2, ratio=(1.0, 1.0), value=0)])),
        ("multi-cutout-4x6", ("occlusion", [], [transforms.RandomErasing(
            p=1.0, scale=((6 / 32) ** 2,) * 2, ratio=(1.0, 1.0), value=0) for _ in range(4)])),

        ("patch-shuffle-2", ("layout", [], [transforms.Lambda(_patch_shuffle(2))])),
        ("patch-shuffle-4", ("layout", [], [transforms.Lambda(_patch_shuffle(4))])),

        ("rot-15",        ("geometry", [transforms.RandomRotation((15, 15))], [])),
        ("rot-30",        ("geometry", [transforms.RandomRotation((30, 30))], [])),
        ("rot-90",        ("geometry", [transforms.RandomRotation((90, 90))], [])),
        ("rot-180",       ("geometry", [transforms.RandomRotation((180, 180))], [])),
        ("vflip",         ("geometry", [transforms.RandomVerticalFlip(p=1.0)], [])),
        ("zoom-22",       ("geometry", [transforms.CenterCrop(px(22)),
                                        transforms.Resize(image_size)], [])),
        ("zoom-16",       ("geometry", [transforms.CenterCrop(px(16)),
                                        transforms.Resize(image_size)], [])),
        ("elastic-mild",  ("geometry", [transforms.ElasticTransform(alpha=sig(20.0),
                                                                    sigma=sig(4.0))], [])),
        ("elastic-strong", ("geometry", [transforms.ElasticTransform(alpha=sig(45.0),
                                                                     sigma=sig(4.0))], [])),
    ])

    if v2 is not None:
        for _n, _sigma in (("noise-8", 8), ("noise-16", 16), ("noise-32", 32)):
            specs[_n] = ("noise", [], [v2.GaussianNoise(sigma=_sigma / 255)])
        for _q in (10, 25, 50):
            specs[f"jpeg-{_q}"] = ("noise", [v2.JPEG(quality=_q)], [])
    return specs


_SPECS = _build_specs(32)


AXES: Dict[str, str] = {n: spec[0] for n, spec in _SPECS.items()}


def build_pool(mean: Optional[Stats] = None, std: Optional[Stats] = None,
               image_size: int = 32) -> "OrderedDict[str, transforms.Compose]":
    """Every view in the pool, by name."""
    if (mean is None) != (std is None):
        raise ValueError("pass both mean and std, or neither")
    tail = [transforms.Normalize(mean, std)] if mean is not None else []
    pool: "OrderedDict[str, transforms.Compose]" = OrderedDict()
    for name, (_, pre, post) in _build_specs(image_size).items():
        pool[name] = transforms.Compose([*pre, transforms.ToTensor(), *post, *tail])
    return pool


def select(names: List[str], mean: Optional[Stats] = None,
           std: Optional[Stats] = None, image_size: int = 32) -> List[transforms.Compose]:
    """The Composes for `names`, in the given order — assign straight onto `TTACleaner.tta_transforms` (and set `k_variants` to match)."""
    pool = build_pool(mean, std, image_size)
    missing = [n for n in names if n not in pool]
    if missing:
        raise KeyError(f"unknown view(s): {missing}")
    return [pool[n] for n in names]
