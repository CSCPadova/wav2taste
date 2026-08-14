"""Synthetic stimuli for cross-modal correspondence verification.

Five families of controlled audio stimuli, each with explicit literature-based
predictions about how taste ratings should respond to a single varying
parameter:

  1. Pure-tone pitch sweep — Crisinel & Spence (2010): higher pitch → sweet ↑,
     bitter ↓.
  2. Two-tone consonance/dissonance — Spence (2011): consonant intervals
     (octave, fifth, third) → sweet ↑; dissonant (tritone, minor 2nd) → bitter ↑.
  3. Click-track tempo — Knöferle & Spence (2012): faster tempos → spicy ↑,
     sour ↑.
  4. Inharmonicity (piano-string model) — Spence (2019 review): inharmonicity ↑
     → sour ↑.
  5. Spectral centroid sweep (pink↔white noise) — Spence (2011):
     brighter spectra → salty ↑, sour ↑.

All stimuli are 5-second mono float32 waveforms at 16 kHz with 50 ms cosine
fades and normalized to roughly −20 dBFS. The functions return a list of
(waveform, parameter_value) pairs.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

DEFAULT_SR = 16000
DEFAULT_DURATION = 5.0
DEFAULT_FADE = 0.05
TARGET_RMS = 0.1   # ~ −20 dBFS


def _fade(y: np.ndarray, sr: int, fade_s: float) -> np.ndarray:
    n = int(round(fade_s * sr))
    if n <= 0 or 2 * n >= y.size:
        return y
    ramp = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n, dtype=np.float32)))
    y = y.copy()
    y[:n] *= ramp
    y[-n:] *= ramp[::-1]
    return y


def _normalize(y: np.ndarray, target_rms: float = TARGET_RMS) -> np.ndarray:
    cur = float(np.sqrt(np.mean(y ** 2))) + 1e-9
    return (y * (target_rms / cur)).astype(np.float32)


def _finalize(y: np.ndarray, sr: int) -> np.ndarray:
    return _normalize(_fade(y.astype(np.float32), sr, DEFAULT_FADE))


def pure_tone(
    freq_hz: float,
    sr: int = DEFAULT_SR,
    duration: float = DEFAULT_DURATION,
) -> np.ndarray:
    t = np.arange(int(sr * duration), dtype=np.float32) / sr
    return _finalize(np.sin(2 * np.pi * freq_hz * t), sr)


def two_tone(
    base_hz: float,
    ratio: float,
    sr: int = DEFAULT_SR,
    duration: float = DEFAULT_DURATION,
) -> np.ndarray:
    t = np.arange(int(sr * duration), dtype=np.float32) / sr
    y = 0.5 * np.sin(2 * np.pi * base_hz * t) + 0.5 * np.sin(2 * np.pi * base_hz * ratio * t)
    return _finalize(y, sr)


def click_track(
    bpm: float,
    sr: int = DEFAULT_SR,
    duration: float = DEFAULT_DURATION,
    click_ms: float = 5.0,
) -> np.ndarray:
    n = int(sr * duration)
    y = np.zeros(n, dtype=np.float32)
    interval = int(round(60.0 / bpm * sr))
    click_len = max(1, int(round(click_ms / 1000.0 * sr)))
    # short percussive burst with exponential decay
    decay = np.exp(-np.linspace(0, 5, click_len, dtype=np.float32))
    noise = np.random.default_rng(0).standard_normal(click_len).astype(np.float32)
    click = decay * noise
    for start in range(0, n - click_len, interval):
        y[start : start + click_len] += click
    return _finalize(y, sr)


def inharmonic_stack(
    f0_hz: float,
    beta: float,
    n_partials: int = 8,
    sr: int = DEFAULT_SR,
    duration: float = DEFAULT_DURATION,
) -> np.ndarray:
    """Piano-string inharmonicity model: f_n = n·f0·sqrt(1 + β·n²).

    β = 0 reproduces a perfectly harmonic stack; β > 0 introduces inharmonicity.
    """
    t = np.arange(int(sr * duration), dtype=np.float32) / sr
    y = np.zeros_like(t)
    for n in range(1, n_partials + 1):
        f_n = n * f0_hz * float(np.sqrt(1 + beta * n * n))
        if f_n >= sr / 2:
            break
        amp = 1.0 / n  # geometric rolloff
        y += amp * np.sin(2 * np.pi * f_n * t)
    return _finalize(y, sr)


def colored_noise(
    alpha: float,
    sr: int = DEFAULT_SR,
    duration: float = DEFAULT_DURATION,
    seed: int = 0,
) -> np.ndarray:
    """Mixture of pink (α=0) and white (α=1) noise with monotone-rising centroid.

    Implementation: sample white noise, then weight each FFT bin by f^(−p/2)
    where p = 1 − α. p=1 → pink (1/f power), p=0 → white.
    """
    n = int(sr * duration)
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    p = 1.0 - alpha
    weights = np.ones_like(freqs)
    nonzero = freqs > 0
    weights[nonzero] = freqs[nonzero] ** (-p / 2.0)
    shaped = np.fft.irfft(spec * weights, n=n).astype(np.float32)
    return _finalize(shaped, sr)


# ---- families ----------------------------------------------------------------

PITCH_HZ: tuple[float, ...] = (110.0, 220.0, 440.0, 880.0, 1760.0, 3520.0)
TWO_TONE_RATIOS: tuple[tuple[str, float], ...] = (
    ("unison", 1.0),
    ("octave", 2.0),
    ("perfect_fifth", 3.0 / 2.0),
    ("perfect_fourth", 4.0 / 3.0),
    ("major_third", 5.0 / 4.0),
    ("minor_third", 6.0 / 5.0),
    ("major_second", 9.0 / 8.0),
    ("minor_second", 16.0 / 15.0),
    ("tritone", float(np.sqrt(2.0))),
    ("dissonant_70cent_flat", 1.04154),  # ≈ 70 cents flat of M2
)
TEMPO_BPM: tuple[float, ...] = (40.0, 60.0, 80.0, 100.0, 120.0, 160.0, 200.0, 240.0)
INHARMONICITY_BETAS: tuple[float, ...] = (0.0, 1e-4, 1e-3, 5e-3, 2e-2)
COLOR_ALPHAS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)


def family_pitch_sweep(sr: int = DEFAULT_SR) -> list[tuple[np.ndarray, dict[str, float | str]]]:
    return [(pure_tone(f, sr=sr), {"family": "pitch_sweep", "freq_hz": f}) for f in PITCH_HZ]


def family_two_tone(sr: int = DEFAULT_SR, base_hz: float = 440.0) -> list[tuple[np.ndarray, dict[str, float | str]]]:
    out: list[tuple[np.ndarray, dict[str, float | str]]] = []
    consonance_score = {
        "unison": 1.0, "octave": 0.95, "perfect_fifth": 0.9, "perfect_fourth": 0.8,
        "major_third": 0.7, "minor_third": 0.6, "major_second": 0.4,
        "minor_second": 0.1, "tritone": 0.05, "dissonant_70cent_flat": 0.05,
    }
    for name, ratio in TWO_TONE_RATIOS:
        out.append((
            two_tone(base_hz, ratio, sr=sr),
            {"family": "two_tone", "interval": name, "ratio": ratio,
             "consonance": consonance_score[name]},
        ))
    return out


def family_tempo(sr: int = DEFAULT_SR) -> list[tuple[np.ndarray, dict[str, float | str]]]:
    return [(click_track(b, sr=sr), {"family": "tempo", "bpm": b}) for b in TEMPO_BPM]


def family_inharmonicity(sr: int = DEFAULT_SR, f0_hz: float = 220.0) -> list[tuple[np.ndarray, dict[str, float | str]]]:
    return [
        (inharmonic_stack(f0_hz, beta, sr=sr), {"family": "inharmonicity", "beta": beta})
        for beta in INHARMONICITY_BETAS
    ]


def family_spectral_color(sr: int = DEFAULT_SR) -> list[tuple[np.ndarray, dict[str, float | str]]]:
    return [
        (colored_noise(a, sr=sr), {"family": "spectral_color", "alpha": a})
        for a in COLOR_ALPHAS
    ]


def all_families(sr: int = DEFAULT_SR) -> dict[str, list[tuple[np.ndarray, dict[str, float | str]]]]:
    return {
        "pitch_sweep":    family_pitch_sweep(sr=sr),
        "two_tone":       family_two_tone(sr=sr),
        "tempo":          family_tempo(sr=sr),
        "inharmonicity":  family_inharmonicity(sr=sr),
        "spectral_color": family_spectral_color(sr=sr),
    }


# Each entry: family_name -> (parameter_name, sign-of-expected-correlation per taste).
# +1 means we expect predicted_taste to rise with parameter; -1 means fall.
PREDICTIONS: dict[str, dict[str, dict[str, int]]] = {
    "pitch_sweep": {
        "freq_hz": {"sweet": +1, "bitter": -1, "salty": 0, "sour": 0, "spicy": 0},
    },
    "two_tone": {
        "consonance": {"sweet": +1, "bitter": -1, "salty": 0, "sour": -1, "spicy": 0},
    },
    "tempo": {
        "bpm": {"sweet": 0, "bitter": -1, "salty": 0, "sour": +1, "spicy": +1},
    },
    "inharmonicity": {
        "beta": {"sweet": -1, "bitter": +1, "salty": 0, "sour": +1, "spicy": 0},
    },
    "spectral_color": {
        "alpha": {"sweet": 0, "bitter": -1, "salty": +1, "sour": +1, "spicy": +1},
    },
}


def expected_signs(family: str) -> dict[str, dict[str, int]]:
    """Return {parameter: {taste: expected_sign}} for one stimulus family."""
    if family not in PREDICTIONS:
        raise KeyError(family)
    return PREDICTIONS[family]


def numeric_param_value(meta: dict[str, float | str], parameter: str) -> float:
    """Get the numeric value of `parameter` from a stimulus metadata dict.

    For two_tone we use the precomputed `consonance` score (continuous in [0, 1]);
    for the others the parameter name maps directly to a numeric column.
    """
    v = meta[parameter]
    if isinstance(v, (int, float, np.floating)):
        return float(v)
    raise TypeError(f"non-numeric value for {parameter!r}: {v!r}")


def parameters_in_family(family: str) -> Sequence[str]:
    return tuple(PREDICTIONS[family].keys())
