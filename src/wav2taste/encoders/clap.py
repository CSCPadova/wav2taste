"""LAION CLAP audio tower (HTSAT) for music-aware embeddings.

GPU-native + ONNX-exportable. The numpy ``ClapProcessor`` (which also does the
random 3-crop "fusion") is replaced on the fast path by a batched torch
:class:`LogMelSpectrogram`. The HTSAT/Swin body wants a *fixed* mel grid — for
``clap-htsat-unfused`` exactly ``(B, 1, 1024, 64)`` (time, freq). Feeding exactly
that size makes ``ClapAudioEncoder.reshape_mel2img`` skip its ``bicubic``
interpolate branches (which export poorly) and keeps the Swin window math
static, so the whole graph traces cleanly. ``is_longer=None`` disables fusion.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F
from transformers import ClapModel, ClapProcessor

from wav2taste.encoders.base import AudioEncoder
from wav2taste.encoders.registry import register
from wav2taste.frontends import LogMelSpectrogram


@register("clap")
class CLAPEncoder(AudioEncoder):
    """``laion/clap-htsat-unfused`` audio tower, ``hidden_size``-d embedding @ 48 kHz."""

    def __init__(self, checkpoint: str = "laion/clap-htsat-unfused") -> None:
        super().__init__()
        self.processor = ClapProcessor.from_pretrained(checkpoint)
        # IMPORTANT: load via the full ClapModel and take its `.audio_model`.
        # `ClapAudioModel.from_pretrained(checkpoint)` does NOT map the
        # checkpoint's `audio_model.audio_encoder.*` keys and silently loads a
        # *randomly initialized* tower (verified: patch_embed std 0.013 random
        # vs 0.051 real). The pretrained audio weights only load this way.
        self.model = ClapModel.from_pretrained(checkpoint).audio_model
        fe = self.processor.feature_extractor
        self._sr = int(fe.sampling_rate)
        self._dim = int(self.model.config.hidden_size)

        cfg = self.model.config
        # HTSAT requires a fixed mel image: spec_width time frames x num_mel_bins.
        freq_ratio = cfg.spec_size // cfg.num_mel_bins
        self._target_frames = int(cfg.spec_size * freq_ratio)  # 1024 for unfused
        self._n_mels = int(cfg.num_mel_bins)                    # 64
        self.frontend = LogMelSpectrogram(
            sample_rate=self._sr,
            n_fft=int(fe.fft_window_size),
            win_length=int(fe.fft_window_size),
            hop_length=int(fe.hop_length),
            n_mels=self._n_mels,
            f_min=float(fe.frequency_min),
            f_max=float(fe.frequency_max),
            mel_scale="htk",
            power=2.0,
            center=True,
            log_mode="log10_db",
        )

    @property
    def embedding_dim(self) -> int:
        return self._dim

    @property
    def sample_rate(self) -> int:
        return self._sr

    @property
    def chunk_seconds(self) -> float:
        # Fixed HTSAT window: target_frames mel frames at the FE hop.
        return self._target_frames * int(self.processor.feature_extractor.hop_length) / self._sr

    def forward(self, waveform: Tensor) -> Tensor:
        """Fast, batched, ONNX-exportable path: torch log-mel -> HTSAT -> pooled."""
        mel = self.frontend(waveform)          # (B, n_mels, frames)
        mel = mel.transpose(1, 2)              # (B, frames, n_mels)
        n_frames = mel.shape[1]
        if n_frames < self._target_frames:
            mel = F.pad(mel, (0, 0, 0, self._target_frames - n_frames))
        elif n_frames > self._target_frames:
            mel = mel[:, : self._target_frames, :]
        mel = mel.unsqueeze(1)                 # (B, 1, target_frames, n_mels)
        outputs = self.model(input_features=mel, is_longer=None)
        pooled = getattr(outputs, "pooler_output", None)
        if pooled is None:
            pooled = outputs.last_hidden_state.mean(dim=1)
        return pooled

    def forward_layered(self, waveform: Tensor) -> Tensor:
        """Return per-layer mean-pooled audio embeddings: shape (B, n_layers, C).

        HTSAT exposes a tuple of ``hidden_states`` analogous to a transformer
        encoder; we mean-pool each layer's spatial dimension. Unlike a vanilla
        transformer, the Swin backbone here downsamples spatially and grows the
        channel width per stage (96 -> 192 -> 384 -> 768), so per-layer pooled
        vectors come back at heterogeneous widths. We zero-pad each layer to
        the max width so the stack returns a uniform tensor consumable by
        ``_slice_layer_as_cache``; downstream layer-ablation only sees the
        relevant prefix per layer.
        """
        arrs = [w.detach().cpu().numpy() for w in waveform]
        inputs = self.processor(audios=arrs, sampling_rate=self._sr, return_tensors="pt")
        inputs = {k: v.to(waveform.device) for k, v in inputs.items()}
        outputs = self.model(**inputs, output_hidden_states=True)
        per_layer: list[Tensor] = []
        for h in outputs.hidden_states:
            if h.ndim == 4:
                pooled = h.mean(dim=(2, 3))                # (B, C)
            elif h.ndim == 3:
                pooled = h.mean(dim=1)                     # (B, C)
            else:
                pooled = h.flatten(1).mean(dim=1, keepdim=True)
            per_layer.append(pooled)
        max_width = max(p.shape[-1] for p in per_layer)
        padded = []
        for p in per_layer:
            if p.shape[-1] == max_width:
                padded.append(p)
            else:
                pad = torch.zeros(
                    p.shape[0], max_width - p.shape[-1],
                    dtype=p.dtype, device=p.device,
                )
                padded.append(torch.cat([p, pad], dim=-1))
        return torch.stack(padded, dim=1)
