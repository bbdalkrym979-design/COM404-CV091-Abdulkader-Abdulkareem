"""Hand-crafted texture feature extractors: HOG, LBP, and Histogram Statistics."""

from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.stats import kurtosis, skew
from skimage.feature import hog, local_binary_pattern


FEATURE_SET_NAMES = ("hog", "lbp", "hist_stats", "combined")


def extract_hog_features(images: np.ndarray) -> np.ndarray:
    """Extract Histogram of Oriented Gradients (HOG) features for a batch of images.

    Uses 9 orientations, 7x7 pixel cells, and 2x2 cell blocks with L2-Hys
    normalization, yielding a 324-dimensional descriptor for 28x28 images.
    """
    feats = [
        hog(
            img,
            orientations=9,
            pixels_per_cell=(7, 7),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            feature_vector=True,
        )
        for img in images
    ]
    return np.asarray(feats, dtype=np.float32)


def _uniform_lbp_hist(lbp_map: np.ndarray, n_bins: int) -> np.ndarray:
    """Compute an L1-normalized histogram over uniform LBP codes."""
    hist, _ = np.histogram(lbp_map.ravel(), bins=n_bins, range=(0, n_bins))
    hist = hist.astype(np.float32)
    total = hist.sum()
    return hist / total if total > 0 else hist


def extract_lbp_features(images: np.ndarray) -> np.ndarray:
    """Extract multi-scale + spatial-grid uniform Local Binary Pattern (LBP) features.

    Combines:
      - Global uniform LBP at (P=8, R=1) -> 10 bins
      - 2x2 spatial grid uniform LBP at (P=8, R=1) -> 4 * 10 = 40 bins
      - Global uniform LBP at (P=16, R=2) -> 18 bins
    Total: 68 features per image.
    """
    feats = []
    for img in images:
        lbp_r1 = local_binary_pattern(img, P=8, R=1, method="uniform")
        global_r1 = _uniform_lbp_hist(lbp_r1, n_bins=10)

        h, w = img.shape
        mh, mw = h // 2, w // 2
        quadrants = [
            lbp_r1[:mh, :mw],
            lbp_r1[:mh, mw:],
            lbp_r1[mh:, :mw],
            lbp_r1[mh:, mw:],
        ]
        spatial_r1 = np.concatenate([_uniform_lbp_hist(q, n_bins=10) for q in quadrants])

        lbp_r2 = local_binary_pattern(img, P=16, R=2, method="uniform")
        global_r2 = _uniform_lbp_hist(lbp_r2, n_bins=18)

        feats.append(np.concatenate([global_r1, spatial_r1, global_r2]))
    return np.asarray(feats, dtype=np.float32)


def extract_histogram_stats(images: np.ndarray, n_bins: int = 16) -> np.ndarray:
    """Extract intensity histogram and first-order statistical features.

    Combines a normalized 16-bin intensity histogram with 12 summary statistics:
    mean, std, variance, skewness, kurtosis, entropy, energy, min, max,
    Q25, median (Q50), and Q75. Total: 28 features per image.
    """
    feats = []
    for img in images:
        flat = img.astype(np.float32).ravel()
        hist, _ = np.histogram(flat, bins=n_bins, range=(0, 256))
        prob = hist.astype(np.float32)
        total = prob.sum()
        if total > 0:
            prob /= total

        nonzero = prob[prob > 0]
        entropy = float(-np.sum(nonzero * np.log2(nonzero)))
        energy = float(np.sum(prob**2))

        mean_val = float(np.mean(flat))
        std_val = float(np.std(flat))
        var_val = float(np.var(flat))
        skew_val = float(skew(flat)) if std_val > 1e-8 else 0.0
        kurt_val = float(kurtosis(flat)) if std_val > 1e-8 else 0.0
        min_val = float(np.min(flat))
        max_val = float(np.max(flat))
        q25, q50, q75 = [float(v) for v in np.percentile(flat, [25, 50, 75])]

        stats = np.array(
            [
                mean_val,
                std_val,
                var_val,
                skew_val,
                kurt_val,
                entropy,
                energy,
                min_val,
                max_val,
                q25,
                q50,
                q75,
            ],
            dtype=np.float32,
        )
        feats.append(np.concatenate([prob, stats]))
    return np.asarray(feats, dtype=np.float32)


def extract_all_feature_sets(images: np.ndarray) -> Dict[str, np.ndarray]:
    """Extract HOG, LBP, Histogram Statistics, and their concatenation."""
    hog_feats = extract_hog_features(images)
    lbp_feats = extract_lbp_features(images)
    hist_feats = extract_histogram_stats(images)
    combined_feats = np.hstack([hog_feats, lbp_feats, hist_feats])

    return {
        "hog": hog_feats,
        "lbp": lbp_feats,
        "hist_stats": hist_feats,
        "combined": combined_feats,
    }
