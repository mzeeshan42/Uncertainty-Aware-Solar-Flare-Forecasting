"""Dataset assembly.

Phase 0 only needs `make_synthetic_dataset` to exercise the pipeline end to end before
any real data is touched. Phase 1 adds the real SWAN-SF (Cycle 24) and self-built Cycle 25
loaders in this same module, behind the same `Dataset` shape, so nothing downstream
(models, calibration, conformal, metrics) has to change.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Dataset:
    X: np.ndarray            # (n_windows, seq_len, n_features)
    y: np.ndarray            # (n_windows,) in {0, 1}
    region_id: np.ndarray    # (n_windows,) str/int, one active region per window


def make_synthetic_dataset(
    n_regions: int = 60,
    windows_per_region: int = 20,
    seq_len: int = 12,
    n_features: int = 9,
    flare_rate: float = 0.3,
    seed: int = 0,
) -> Dataset:
    """Fabricates a SWAN-SF-shaped dataset: per-region multivariate windows with a
    region-level propensity to flare, so that region-disjoint splitting is meaningful
    (regions, not windows, carry the signal) -- mirrors the real benchmark's structure
    (Ahmadzadeh et al. 2021's "temporal coherence" point).
    """
    rng = np.random.default_rng(seed)
    region_flare_propensity = rng.beta(2.0, 2.0 / flare_rate - 2.0, size=n_regions)

    X_list, y_list, region_list = [], [], []
    for r in range(n_regions):
        base = rng.normal(0.0, 1.0, size=n_features)
        p_flare = region_flare_propensity[r]
        labels = rng.binomial(1, p_flare, size=windows_per_region)
        for w in range(windows_per_region):
            drift = 0.5 * labels[w]  # flaring windows run slightly "hotter"
            window = base[None, :] + drift + rng.normal(0.0, 0.3, size=(seq_len, n_features))
            X_list.append(window)
            y_list.append(labels[w])
            region_list.append(r)

    return Dataset(
        X=np.stack(X_list).astype(np.float32),
        y=np.array(y_list, dtype=np.int64),
        region_id=np.array(region_list),
    )


def region_safe_split(
    ds: Dataset,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 0,
) -> tuple[Dataset, Dataset, Dataset]:
    """Splits by active region (never by window), per Ahmadzadeh et al. (2021): no region
    appears in more than one of train/val/test.
    """
    rng = np.random.default_rng(seed)
    regions = np.unique(ds.region_id)
    rng.shuffle(regions)

    def n_for(frac: float) -> int:
        return max(1, int(round(len(regions) * frac))) if frac > 0 else 0

    n_test = n_for(test_frac)
    n_val = n_for(val_frac)
    test_regions = set(regions[:n_test])
    val_regions = set(regions[n_test : n_test + n_val])
    train_regions = set(regions[n_test + n_val :])

    assert not (train_regions & val_regions) and not (train_regions & test_regions) and not (
        val_regions & test_regions
    ), "region leakage across splits"

    def subset(region_set: set) -> Dataset:
        mask = np.isin(ds.region_id, list(region_set))
        return Dataset(X=ds.X[mask], y=ds.y[mask], region_id=ds.region_id[mask])

    return subset(train_regions), subset(val_regions), subset(test_regions)


def four_way_split(
    ds: Dataset,
    val_frac: float = 0.15,
    cal_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 0,
) -> tuple[Dataset, Dataset, Dataset, Dataset]:
    """train / val / conformal-calibration / test, region-disjoint throughout."""
    rng = np.random.default_rng(seed)
    regions = np.unique(ds.region_id)
    rng.shuffle(regions)

    def n_for(frac: float) -> int:
        return max(1, int(round(len(regions) * frac))) if frac > 0 else 0

    n_test, n_val, n_cal = n_for(test_frac), n_for(val_frac), n_for(cal_frac)
    test_r = set(regions[:n_test])
    val_r = set(regions[n_test : n_test + n_val])
    cal_r = set(regions[n_test + n_val : n_test + n_val + n_cal])
    train_r = set(regions[n_test + n_val + n_cal :])

    def subset(region_set: set) -> Dataset:
        mask = np.isin(ds.region_id, list(region_set))
        return Dataset(X=ds.X[mask], y=ds.y[mask], region_id=ds.region_id[mask])

    return subset(train_r), subset(val_r), subset(cal_r), subset(test_r)


def standardize(train: Dataset, *others: Dataset) -> tuple[Dataset, ...]:
    """Fits mean/std on the train split only, applies to all splits, clips to +-10 sd."""
    mean = train.X.reshape(-1, train.X.shape[-1]).mean(axis=0)
    std = train.X.reshape(-1, train.X.shape[-1]).std(axis=0)
    std[std == 0] = 1.0

    def apply(ds: Dataset) -> Dataset:
        Xs = np.clip((ds.X - mean) / std, -10, 10).astype(np.float32)
        return Dataset(X=Xs, y=ds.y, region_id=ds.region_id)

    return tuple(apply(d) for d in (train, *others))
