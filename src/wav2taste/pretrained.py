"""Load a trained taste head from the Hugging Face Hub and predict tastes from audio.

    from wav2taste import load_taste_model
    model = load_taste_model("vggish+mule")     # downloads the head, builds encoders
    model.predict("song.wav")                    # -> {"sweet": .., "bitter": .., ...}

The released heads (``csc-unipd/wav2taste``, CC-BY-NC-4.0) are the
small MLP / gated-fusion heads only; the frozen audio encoders are downloaded
from their own upstream repos on first use. The audio is decoded exactly as it
was at training time (mono, resampled to each encoder's sample rate, split into
``max_seconds`` windows that the encoder pools, then averaged across windows).
"""

from __future__ import annotations

from pathlib import Path

import soundfile as sf
import torch
import torchaudio.functional as AF
from torch import Tensor, nn

from wav2taste.constants import TARGETS
from wav2taste.encoders import build_encoder
from wav2taste.model import GatedFusionRegressor, TasteRegressor

DEFAULT_REPO = "csc-unipd/wav2taste"
DEFAULT_MAX_SECONDS = 15.0  # matches the cache built by wav2taste cache

# ponytail: static list for discoverability + a helpful error; the HF repo is
# the source of truth, but a name typo should not need a network round-trip to explain.
PRETRAINED = (
    "mfcc", "clap", "mert", "ast", "encodec", "vggish", "hubert", "panns", "omar-rq", "mule",
    "ast+vggish", "ast+mule", "vggish+mule", "clap+mule", "clap+vggish",
    "ast+vggish+mule", "clap+ast+vggish+mule",
)


def _load_head_state(head: nn.Module, state_dict: dict, label: str) -> None:
    """Load head weights, letting the freshly built encoder supply its own buffers.

    Single-encoder checkpoints store only the ``head.*`` keys (training runs on
    cached embeddings through a stub encoder), so a strict load would wrongly flag
    the real encoder's deterministic buffers (mel filterbank, DCT matrix, ...) as
    missing. We load non-strict but still error if any non-encoder weight is absent,
    so a truly empty or mismatched head never loads silently.
    """
    result = head.load_state_dict(state_dict, strict=False)
    unloaded = [k for k in result.missing_keys if not k.startswith("encoder.")]
    if unloaded:
        raise RuntimeError(f"checkpoint {label!r} did not provide weights for: {unloaded}")


class TasteModel:
    """A loaded taste predictor: frozen encoder(s) + trained head. Use ``predict``."""

    def __init__(
        self,
        head: nn.Module,
        encoders: dict[str, nn.Module],
        target_names: list[str],
        *,
        kind: str,
        device: str | torch.device = "cpu",
        max_seconds: float = DEFAULT_MAX_SECONDS,
    ) -> None:
        self.head = head.to(device).eval()
        self.encoders = {name: enc.to(device).eval() for name, enc in encoders.items()}
        self.target_names = list(target_names)
        self.kind = kind
        self.device = torch.device(device)
        self.max_seconds = max_seconds

    @torch.no_grad()
    def _embed(self, name: str, path: str | Path) -> Tensor:
        """Decode ``path`` and return this encoder's pooled embedding ``(1, D)``."""
        encoder = self.encoders[name]
        arr, sr = sf.read(str(path), dtype="float32", always_2d=False)
        wav = torch.from_numpy(arr)
        if wav.ndim == 2:
            wav = wav.mean(dim=1)
        if sr != encoder.sample_rate:
            wav = AF.resample(wav, sr, encoder.sample_rate)
        chunk = int(self.max_seconds * encoder.sample_rate)
        if wav.shape[0] <= chunk:
            batch = wav.unsqueeze(0)  # (1, T) -- matches training for clips <= max_seconds
        else:
            n = -(-wav.shape[0] // chunk)  # ceil
            wav = torch.nn.functional.pad(wav, (0, n * chunk - wav.shape[0]))
            batch = wav.reshape(n, chunk)
        emb = encoder(batch.to(self.device))  # (n_windows, D), encoder pools each window
        return emb.float().mean(dim=0, keepdim=True)  # (1, D)

    @torch.no_grad()
    def predict(self, path: str | Path) -> dict[str, float]:
        """Predict the 5 taste ratings (each in ``[0, 1]``) for one audio file."""
        if self.kind == "single":
            (name,) = self.encoders
            out = self.head.forward_from_embedding(self._embed(name, path))
        else:
            embeddings = {name: self._embed(name, path) for name in self.encoders}
            out = self.head(embeddings)
        return dict(zip(self.target_names, out.squeeze(0).cpu().tolist()))

    def predict_many(self, paths) -> list[dict[str, float]]:
        return [self.predict(p) for p in paths]


def load_taste_model(
    name: str,
    *,
    repo_id: str = DEFAULT_REPO,
    revision: str | None = None,
    device: str | torch.device | None = None,
    max_seconds: float = DEFAULT_MAX_SECONDS,
) -> TasteModel:
    """Download the ``name`` head from ``repo_id`` and build a ready-to-use model.

    ``name`` is a single encoder (e.g. ``"mule"``) or a fusion (e.g.
    ``"vggish+mule"``); see :data:`PRETRAINED`.
    """
    from huggingface_hub import hf_hub_download

    if name not in PRETRAINED:
        raise ValueError(f"unknown model {name!r}; available: {', '.join(PRETRAINED)}")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt_path = hf_hub_download(repo_id, f"heads/{name}.pt", revision=revision)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = state["config"]
    target_names = config.get("target_names") or config.get("targets") or list(TARGETS)

    if "encoders" in config:  # gated fusion
        names = list(config["encoders"])
        encoders = {n: build_encoder(n) for n in names}
        input_dims = {n: encoders[n].embedding_dim for n in names}
        head: nn.Module = GatedFusionRegressor(
            input_dims, config["hidden"], config["dropout"], len(target_names)
        )
        kind = "fusion"
    else:  # single encoder
        enc_name = config["encoder"]
        encoder = build_encoder(enc_name)
        encoders = {enc_name: encoder}
        head = TasteRegressor(
            encoder, hidden=config["hidden"], dropout=config["dropout"], n_outputs=len(target_names)
        )
        kind = "single"

    _load_head_state(head, state["state_dict"], name)
    return TasteModel(head, encoders, target_names, kind=kind, device=device, max_seconds=max_seconds)


def _selfcheck() -> None:
    """Offline check of the decode -> encode -> head -> dict path (mfcc needs no download)."""
    import tempfile

    import numpy as np

    encoder = build_encoder("mfcc")
    head = TasteRegressor(encoder, hidden=32, n_outputs=len(TARGETS))
    model = TasteModel(head, {"mfcc": encoder}, list(TARGETS), kind="single")

    sr = encoder.sample_rate
    t = np.linspace(0, 3, int(3 * sr), endpoint=False)
    wav = (0.1 * np.sin(2 * np.pi * 220 * t)).astype("float32")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        sf.write(f.name, wav, sr)
        out = model.predict(f.name)

    assert set(out) == set(TARGETS), out
    assert all(0.0 <= v <= 1.0 for v in out.values()), out

    # regression guard: real single-encoder checkpoints store only head.* keys, so
    # loading them into a model with a real encoder must be non-strict (see _load_head_state).
    head_only = {k: v for k, v in head.state_dict().items() if not k.startswith("encoder.")}
    assert all(k.startswith("head") for k in head_only), sorted(head_only)
    _load_head_state(TasteRegressor(encoder, hidden=32, n_outputs=len(TARGETS)), head_only, "roundtrip")

    # fusion path shape check: two mfcc copies through the gated head
    enc2 = {"mfcc": encoder, "mert": build_encoder("mfcc")}  # reuse mfcc dims; offline
    fusion = GatedFusionRegressor({n: e.embedding_dim for n, e in enc2.items()}, 32, 0.1, len(TARGETS))
    fmodel = TasteModel(fusion, enc2, list(TARGETS), kind="fusion")
    fout = fmodel.predict(f.name)
    assert set(fout) == set(TARGETS) and all(0.0 <= v <= 1.0 for v in fout.values()), fout
    print("pretrained selfcheck ok:", {k: round(v, 3) for k, v in out.items()})


if __name__ == "__main__":
    _selfcheck()
