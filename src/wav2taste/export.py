"""Export an encoder (optionally with a trained taste head) to ONNX.

    wav2taste export --encoder vggish --out vggish.onnx --validate
    wav2taste export --encoder ast --checkpoint runs/ast/best.pt \
        --emit-taste --out ast_taste.onnx --validate

The exported graph maps a **fixed-length** waveform window
``(batch, chunk_samples)`` at the encoder's sample rate to an embedding
``(batch, D)`` (and, with ``--emit-taste``, the 5 taste values). The batch axis
is dynamic; the time axis is **static** at ``chunk_samples`` — every encoder's
front-end / backbone bakes in shape-dependent structure (VGGish patch count,
AST/CLAP's fixed mel grid), so a fixed window is the robust contract. Variable
length is handled by ``wav2taste extract``, which slices a clip into
``chunk_samples`` windows and mean-pools the per-window embeddings.

Uses ``torch.onnx.export`` with the TorchScript exporter by default (the robust
route for this torch version and for the HF transformer bodies); ``--dynamo``
opts into the newer ``torch.export`` path. ``--validate`` checks the exported
graph against the torch module via onnxruntime (CPU) within a tolerance.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch

from wav2taste.inference import build_embedding_model

log = logging.getLogger(__name__)

EXPORTABLE = ("vggish", "ast", "clap", "mert")


def export_onnx(
    encoder_name: str,
    out: Path,
    checkpoint: Path | None = None,
    emit_taste: bool = False,
    opset: int = 20,
    chunk_seconds: float | None = None,
    dynamo: bool = False,
    batch: int = 2,
) -> dict:
    """Export the model and return a small manifest dict."""
    model = build_embedding_model(
        encoder_name, checkpoint=checkpoint, emit_taste=emit_taste, device="cpu",
    )
    model.eval()

    cs = chunk_seconds if chunk_seconds is not None else model.chunk_seconds
    chunk_samples = round(cs * model.sample_rate)
    dummy = torch.randn(batch, chunk_samples) * 0.1

    output_names = ["embedding", "tastes"] if emit_taste else ["embedding"]
    dynamic_axes = {"waveform": {0: "batch"}}
    for name in output_names:
        dynamic_axes[name] = {0: "batch"}

    out.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy,),
            str(out),
            input_names=["waveform"],
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=dynamo,
        )
    manifest = {
        "encoder": encoder_name,
        "sample_rate": model.sample_rate,
        "chunk_seconds": cs,
        "chunk_samples": chunk_samples,
        "embedding_dim": model.embedding_dim,
        "emit_taste": emit_taste,
        "target_names": list(model.target_names) if emit_taste else [],
        "opset": opset,
        "onnx_path": str(out),
    }
    # Sidecar manifest lets `wav2taste extract` learn the SR / window / dim
    # without instantiating the torch model (it runs onnxruntime only).
    out.with_suffix(out.suffix + ".json").write_text(json.dumps(manifest, indent=2))
    log.info("exported %s -> %s (chunk_samples=%d, opset=%d, dynamo=%s)",
             encoder_name, out, chunk_samples, opset, dynamo)
    return manifest


def validate_onnx(
    encoder_name: str,
    onnx_path: Path,
    chunk_samples: int,
    emit_taste: bool,
    checkpoint: Path | None,
    atol: float,
    rtol: float,
) -> bool:
    """Compare onnxruntime (CPU) outputs to the torch module on random input."""
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError:
        log.warning("onnxruntime not installed; skipping --validate "
                    "(install with `uv sync --group onnx`).")
        return True

    model = build_embedding_model(
        encoder_name, checkpoint=checkpoint, emit_taste=emit_taste, device="cpu",
    ).eval()
    x = (torch.randn(3, chunk_samples) * 0.1)
    with torch.no_grad():
        ref = model(x)
    ref_list = list(ref) if isinstance(ref, tuple) else [ref]

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"waveform": x.numpy().astype(np.float32)})

    ok = True
    for i, (r, g) in enumerate(zip(ref_list, got)):
        r_np = r.numpy()
        max_err = float(np.abs(r_np - g).max())
        close = np.allclose(r_np, g, atol=atol, rtol=rtol)
        ok = ok and close
        log.info("output[%d] shape=%s max_abs_err=%.3e allclose=%s",
                 i, tuple(g.shape), max_err, close)
    return ok


def main() -> None:
    p = argparse.ArgumentParser(description="Export a taste encoder to ONNX.")
    p.add_argument("--encoder", required=True, choices=EXPORTABLE)
    p.add_argument("--out", type=Path, required=True, help="output .onnx path")
    p.add_argument("--checkpoint", type=Path, default=None,
                   help="runs/<name>/best.pt; required for --emit-taste")
    p.add_argument("--emit-taste", action="store_true",
                   help="also output the 5 taste values (needs --checkpoint)")
    p.add_argument("--opset", type=int, default=20)
    p.add_argument("--chunk-seconds", type=float, default=None,
                   help="override the encoder's default inference window")
    p.add_argument("--dynamo", action="store_true",
                   help="use the torch.export-based exporter (default: TorchScript)")
    p.add_argument("--validate", dest="validate", action="store_true", default=True,
                   help="run the onnxruntime parity check (on by default)")
    p.add_argument("--no-validate", dest="validate", action="store_false",
                   help="skip the onnxruntime parity check")
    p.add_argument("--atol", type=float, default=1e-3)
    p.add_argument("--rtol", type=float, default=1e-3)
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.emit_taste and args.checkpoint is None:
        p.error("--emit-taste requires --checkpoint")

    manifest = export_onnx(
        encoder_name=args.encoder,
        out=args.out,
        checkpoint=args.checkpoint,
        emit_taste=args.emit_taste,
        opset=args.opset,
        chunk_seconds=args.chunk_seconds,
        dynamo=args.dynamo,
    )
    print(manifest)

    if args.validate:
        ok = validate_onnx(
            encoder_name=args.encoder,
            onnx_path=args.out,
            chunk_samples=manifest["chunk_samples"],
            emit_taste=args.emit_taste,
            checkpoint=args.checkpoint,
            atol=args.atol,
            rtol=args.rtol,
        )
        if not ok:
            raise SystemExit("ONNX validation FAILED: outputs diverge beyond tolerance")
        log.info("ONNX validation passed.")


if __name__ == "__main__":
    main()
