"""Psychoacoustic feature extraction + linear probes from encoder embeddings.

What this is for: explaining *why* one encoder transfers to taste better than
another. We compute a panel of well-understood psychoacoustic descriptors
(spectral centroid, brightness, roughness, tempo, harmonicity, ...) on the
raw audio, then train a small Ridge probe from each encoder's cached embedding
to each descriptor. R² per (encoder, feature) cell is the probe's verdict on
"how recoverable is this acoustic axis from this representation?"

The audio descriptors are cached once at
``<cache_root>/_psychoacoustic/features.pt`` so per-encoder probing never
re-reads waveforms.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

FEATURE_NAMES: tuple[str, ...] = (
    "spectral_centroid",
    "spectral_rolloff",
    "spectral_bandwidth",
    "spectral_flatness",
    "zero_crossing_rate",
    "rms",
    "tempo",
    "harmonic_to_noise_ratio",
    "spectral_contrast_mean",
)

PSYCHOACOUSTIC_SUBDIR = "_psychoacoustic"


@dataclass
class FeatureCache:
    feature_names: tuple[str, ...]
    features: dict[str, np.ndarray]   # id -> (F,) float32
    sample_rate: int
    created_at: str


def _safe_mean(arr: np.ndarray) -> float:
    if arr.size == 0:
        return float("nan")
    return float(np.mean(arr))


def extract_features(waveform: np.ndarray, sr: int) -> np.ndarray:
    """Compute the panel of psychoacoustic features on a (T,) mono waveform.

    Returns a (len(FEATURE_NAMES),) float32 vector aligned with FEATURE_NAMES.
    """
    import librosa

    if waveform.ndim != 1:
        raise ValueError(f"expected mono waveform, got shape {waveform.shape}")
    y = waveform.astype(np.float32)
    if y.size < sr // 4:
        # Too short to estimate frame-level features reliably; pad to ~0.5 s.
        y = np.pad(y, (0, max(0, sr // 2 - y.size)))

    centroid = _safe_mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    rolloff = _safe_mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
    bandwidth = _safe_mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    flatness = _safe_mean(librosa.feature.spectral_flatness(y=y))
    zcr = _safe_mean(librosa.feature.zero_crossing_rate(y))
    rms = _safe_mean(librosa.feature.rms(y=y))

    try:
        tempo = float(librosa.feature.tempo(y=y, sr=sr).item())
    except Exception:
        tempo = float("nan")

    # Harmonic-to-noise ratio proxy: energy of harmonic component / energy of residual.
    try:
        harm = librosa.effects.harmonic(y)
        residual = y - harm
        h_energy = float(np.sum(harm ** 2))
        r_energy = float(np.sum(residual ** 2)) + 1e-9
        hnr = float(np.log10(h_energy / r_energy + 1e-9))
    except Exception:
        hnr = float("nan")

    # Spectral contrast: mean over bands and frames; dissonance proxy.
    try:
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        contrast_mean = _safe_mean(contrast)
    except Exception:
        contrast_mean = float("nan")

    out = np.array(
        [centroid, rolloff, bandwidth, flatness, zcr, rms, tempo, hnr, contrast_mean],
        dtype=np.float32,
    )
    return out


def build_feature_cache(
    cache_root: Path,
    sample_rate: int = 16000,
    max_seconds: float | None = 15.0,
    dataset_id: str | None = None,
) -> FeatureCache:
    """Compute features over the whole HF dataset, save to disk, return in-memory."""
    import torch

    from sonic_taste_regressor.constants import DATASET_ID
    from sonic_taste_regressor.data import TasteDataset

    out_dir = Path(cache_root) / PSYCHOACOUSTIC_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    feat_path = out_dir / "features.pt"
    meta_path = out_dir / "meta.json"

    features: dict[str, np.ndarray] = {}
    for split in ("train", "val", "test"):
        ds = TasteDataset(
            split=split,
            target_sr=sample_rate,
            max_seconds=max_seconds,
            dataset_id=dataset_id or DATASET_ID,
        )
        for i in range(len(ds)):
            sample = ds[i]
            wav = sample.audio.numpy().astype(np.float32)
            features[sample.id] = extract_features(wav, sample_rate)

    torch.save(features, feat_path)
    cache = FeatureCache(
        feature_names=FEATURE_NAMES,
        features=features,
        sample_rate=sample_rate,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    meta_path.write_text(
        json.dumps(
            {
                "feature_names": list(FEATURE_NAMES),
                "n_items": len(features),
                "sample_rate": sample_rate,
                "max_seconds": max_seconds,
                "created_at": cache.created_at,
            },
            indent=2,
        )
    )
    log.info("cached %d psychoacoustic feature vectors to %s", len(features), feat_path)
    return cache


def load_feature_cache(cache_root: Path) -> FeatureCache:
    import torch

    out_dir = Path(cache_root) / PSYCHOACOUSTIC_SUBDIR
    feat_path = out_dir / "features.pt"
    meta_path = out_dir / "meta.json"
    if not feat_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"no psychoacoustic feature cache at {out_dir}; build it first."
        )
    features = torch.load(feat_path, weights_only=False)
    meta = json.loads(meta_path.read_text())
    return FeatureCache(
        feature_names=tuple(meta["feature_names"]),
        features=features,
        sample_rate=int(meta["sample_rate"]),
        created_at=meta["created_at"],
    )


def fit_probe(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float = 1.0,
    n_splits: int = 5,
    random_state: int = 0,
) -> dict[str, float]:
    """Fit a Ridge regressor with k-fold CV; return mean R² and a sanity baseline."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler

    finite = np.isfinite(y)
    if finite.sum() < n_splits + 1:
        return {"r2_mean": float("nan"), "r2_std": float("nan"), "n": int(finite.sum())}
    Xf, yf = X[finite], y[finite]

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_r2: list[float] = []
    for tr, va in kf.split(Xf):
        scaler = StandardScaler().fit(Xf[tr])
        Xtr = scaler.transform(Xf[tr])
        Xva = scaler.transform(Xf[va])
        model = Ridge(alpha=alpha)
        model.fit(Xtr, yf[tr])
        pred = model.predict(Xva)
        ss_res = float(np.sum((yf[va] - pred) ** 2))
        ss_tot = float(np.sum((yf[va] - yf[tr].mean()) ** 2)) + 1e-12
        fold_r2.append(1.0 - ss_res / ss_tot)

    return {
        "r2_mean": float(np.mean(fold_r2)),
        "r2_std": float(np.std(fold_r2)),
        "n": int(finite.sum()),
    }


def probe_encoder(
    encoder_embeddings: dict[str, np.ndarray],
    feature_cache: FeatureCache,
    item_ids: Iterable[str] | None = None,
    alpha: float = 1.0,
    n_splits: int = 5,
) -> dict[str, dict[str, float]]:
    """Probe one encoder's embedding space against every feature.

    Returns {feature_name: {r2_mean, r2_std, n}}. Items missing from either
    side are skipped.
    """
    common_ids = (
        set(encoder_embeddings) & set(feature_cache.features)
        if item_ids is None
        else set(item_ids) & set(encoder_embeddings) & set(feature_cache.features)
    )
    common_ids = sorted(common_ids)
    if not common_ids:
        raise RuntimeError("no overlapping ids between embedding cache and feature cache")

    X = np.stack([np.asarray(encoder_embeddings[i]) for i in common_ids]).astype(np.float64)
    Y = np.stack([feature_cache.features[i] for i in common_ids]).astype(np.float64)

    out: dict[str, dict[str, float]] = {}
    for j, fname in enumerate(feature_cache.feature_names):
        out[fname] = fit_probe(X, Y[:, j], alpha=alpha, n_splits=n_splits)
    return out
