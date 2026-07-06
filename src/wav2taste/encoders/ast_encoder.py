"""Audio Spectrogram Transformer (AST), MIT/ast-finetuned-audioset.

Module file is named ``ast_encoder.py`` to avoid colliding with stdlib ``ast``.
"""

from __future__ import annotations

import torch
from torch import Tensor
from transformers import ASTConfig, ASTFeatureExtractor, ASTModel

from wav2taste.encoders.base import AudioEncoder
from wav2taste.encoders.registry import register
from wav2taste.frontends import AstFbank


@register("ast")
class ASTEncoder(AudioEncoder):
    """``MIT/ast-finetuned-audioset-10-10-0.4593`` @ 16 kHz, 768-d embedding.

    Set ``from_scratch=True`` to instantiate the same architecture with random
    weights (no AudioSet pretraining). Used as a control to isolate the
    contribution of pretraining from the contribution of architecture.
    """

    def __init__(
        self,
        checkpoint: str = "MIT/ast-finetuned-audioset-10-10-0.4593",
        from_scratch: bool = False,
        attn_implementation: str | None = None,
    ) -> None:
        super().__init__()
        self.processor = ASTFeatureExtractor.from_pretrained(checkpoint)
        # SDPA rejects head_mask broadcast bias as non-contiguous; head-knockout
        # callers should pass attn_implementation="eager" to bypass that path.
        kwargs = {"attn_implementation": attn_implementation} if attn_implementation else {}
        if from_scratch:
            config = ASTConfig.from_pretrained(checkpoint)
            self.model = ASTModel(config, **kwargs)
        else:
            self.model = ASTModel.from_pretrained(checkpoint, **kwargs)
        self._sr = int(self.processor.sampling_rate)
        self._dim = int(self.model.config.hidden_size)
        self._max_frames = int(self.processor.max_length)
        # GPU-native, ONNX-exportable feature front-end (replaces the numpy/HF
        # ASTFeatureExtractor on the fast path). The HF processor is kept around
        # only for the offline study.py analyses (saliency / layer ablation).
        self.frontend = AstFbank(
            sample_rate=self._sr,
            n_mels=int(self.processor.num_mel_bins),
            target_frames=self._max_frames,
            mean=float(self.processor.mean),
            std=float(self.processor.std),
        )

    @property
    def embedding_dim(self) -> int:
        return self._dim

    @property
    def sample_rate(self) -> int:
        return self._sr

    @property
    def chunk_seconds(self) -> float:
        # AST's positional grid is fixed at max_length mel frames (default 1024
        # frames * 160-sample hop / 16 kHz = 10.24 s).
        return self._max_frames * 160.0 / self._sr

    def forward(self, waveform: Tensor) -> Tensor:
        """Fast, batched, ONNX-exportable path: torch fbank -> AST -> pooled CLS+distill."""
        feats = self.frontend(waveform)
        return self.forward_with_input_features(feats)

    def preprocess_to_input_features(self, waveform: Tensor) -> Tensor:
        """Run the AST feature extractor over a (B, T) waveform and return the
        post-processor mel-spec tensor (B, T_mel, F_mel) on the same device.

        Saliency / IG analyses take gradients on this tensor — keeping the
        processor outside the gradient tape avoids the numpy round-trip that
        would otherwise break backprop.
        """
        arrs = [w.detach().cpu().numpy() for w in waveform]
        inputs = self.processor(arrs, sampling_rate=self._sr, return_tensors="pt")
        return inputs["input_values"].to(waveform.device)

    def forward_with_input_features(
        self, input_features: Tensor, head_mask: Tensor | None = None,
    ) -> Tensor:
        """Run AST over a pre-extracted mel-spec tensor and return the pooled
        CLS+distill embedding. Differentiable end-to-end in `input_features`.

        ``head_mask`` is optional and forwarded to the underlying ASTModel; HF
        multiplies attention probabilities elementwise by it. Shape
        ``(num_layers, num_heads)`` zeroes single (layer, head) cells, enabling
        per-head knockout analyses.
        """
        outputs = self.model(input_values=input_features, head_mask=head_mask)
        cls_dist = outputs.last_hidden_state[:, :2, :].mean(dim=1)
        return cls_dist

    @property
    def num_attention_layers(self) -> int:
        return int(self.model.config.num_hidden_layers)

    @property
    def num_attention_heads(self) -> int:
        return int(self.model.config.num_attention_heads)

    def forward_layered(self, waveform: Tensor) -> Tensor:
        """Return per-layer pooled CLS+distill embeddings: shape (B, n_layers, C).

        Includes the embedding layer + every transformer block, matching
        Hugging Face's ``hidden_states`` convention (n_layers = depth + 1).
        Pooling reuses the CLS+distill mean from :meth:`forward` for parity.
        """
        feats = self.preprocess_to_input_features(waveform)
        outputs = self.model(input_values=feats, output_hidden_states=True)
        per_layer = torch.stack(
            [h[:, :2, :].mean(dim=1) for h in outputs.hidden_states], dim=1,
        )
        return per_layer
