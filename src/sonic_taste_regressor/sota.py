"""Per-taste SOTA AST regressors — paper baseline.

Loads the five fine-tuned AST regressors at ``csc-unipd/ast-finetuned-{taste}``
and evaluates them on the chosen split (default: ``test``). Each repo is a
``ASTForAudioClassification`` with ``num_labels=1`` predicting one taste
intensity directly.

Output mirrors the train CLI's ``summary.json`` so :mod:`compare` can read it
alongside ablation runs.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import ASTForAudioClassification, AutoFeatureExtractor

from sonic_taste_regressor.analysis import PredictionBundle, save_prediction_bundle
from sonic_taste_regressor.constants import DATASET_ID, TARGETS
from sonic_taste_regressor.data import TasteDataset, collate
from sonic_taste_regressor.metrics import format_table, macro_metrics, per_column_metrics

log = logging.getLogger(__name__)

SOTA_REPO = "csc-unipd/ast-finetuned-{taste}"
SOTA_SR = 16_000


def _extract_features(loader: DataLoader, extractor) -> tuple[
    list[str], torch.Tensor, torch.Tensor, torch.Tensor
]:
    """Run the AST feature extractor over the loader and concatenate.

    All five SOTA repos share the AST architecture and feature pipeline, so we
    compute the spectrograms once and reuse them across heads.
    """
    sr = int(extractor.sampling_rate)
    feats: list[torch.Tensor] = []
    ids: list[str] = []
    targets: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    for batch in loader:
        arrs = [a.cpu().numpy() for a in batch["audio"]]
        inputs = extractor(arrs, sampling_rate=sr, return_tensors="pt")
        feats.append(inputs["input_values"])
        ids.extend(batch["id"])
        targets.append(batch["targets"])
        masks.append(batch["mask"])
    return ids, torch.cat(feats), torch.cat(targets), torch.cat(masks)


def evaluate_sota(
    split: str = "test",
    max_seconds: float | None = 15.0,
    batch_size: int = 8,
    dataset_id: str = DATASET_ID,
    device: str | None = None,
) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    repos = {t: SOTA_REPO.format(taste=t) for t in TARGETS}

    log.info("loading shared AST feature extractor from %s", repos[TARGETS[0]])
    extractor = AutoFeatureExtractor.from_pretrained(repos[TARGETS[0]])
    sr = int(extractor.sampling_rate)
    if sr != SOTA_SR:
        raise RuntimeError(f"unexpected SOTA sample rate {sr}")

    ds = TasteDataset(split, target_sr=sr, max_seconds=max_seconds, dataset_id=dataset_id)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)

    log.info("extracting features for %d clips", len(ds))
    ids, feats, targets_t, masks_t = _extract_features(loader, extractor)
    n = len(ids)
    pred = np.zeros((n, len(TARGETS)), dtype=np.float32)

    for col, taste in enumerate(TARGETS):
        repo_id = repos[taste]
        log.info("predicting %-7s with %s", taste, repo_id)
        model = ASTForAudioClassification.from_pretrained(repo_id).to(device).eval()
        with torch.no_grad():
            for j in range(0, n, batch_size):
                chunk = feats[j : j + batch_size].to(device)
                logits = model(input_values=chunk).logits.squeeze(-1)
                pred[j : j + batch_size, col] = logits.cpu().numpy()
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    targets = targets_t.numpy()
    masks = masks_t.numpy()
    metrics = per_column_metrics(pred, targets, masks)
    return {
        "ids": ids,
        "predictions": pred,
        "targets": targets,
        "masks": masks,
        "metrics": metrics,
        "repos": repos,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate the per-taste SOTA AST baseline.")
    p.add_argument("--split", default="test", choices=("train", "val", "test"))
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-seconds", type=float, default=15.0)
    p.add_argument("--output-dir", type=Path, default=Path("runs/sota"))
    p.add_argument("--dataset-id", default=DATASET_ID)
    p.add_argument("--device", default=None)
    p.add_argument("--label", default="sota", help="optional label stored in exported predictions")
    p.add_argument("--save-predictions", type=Path, default=None, help="optional .npz path for raw predictions")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    result = evaluate_sota(
        split=args.split,
        max_seconds=args.max_seconds,
        batch_size=args.batch_size,
        dataset_id=args.dataset_id,
        device=args.device,
    )

    print()
    print(f"SOTA per-taste AST regressors — split={args.split}")
    print(format_table(result["metrics"], TARGETS))

    macro = macro_metrics(result["metrics"])

    summary = {
        "kind": "sota_ast_per_taste",
        "target_names": list(TARGETS),
        "config": {
            "split": args.split,
            "max_seconds": args.max_seconds,
            "batch_size": args.batch_size,
            "dataset_id": args.dataset_id,
            "repos": result["repos"],
        },
        f"{args.split}_macro_metrics": macro,
        f"{args.split}_metrics": result["metrics"],
    }
    out = args.output_dir / "summary.json"
    out.write_text(json.dumps(summary, indent=2, default=str))
    log.info("wrote %s", out)

    if args.save_predictions is not None:
        bundle = PredictionBundle(
            ids=result["ids"],
            target_names=TARGETS,
            predictions=result["predictions"],
            targets=result["targets"],
            masks=result["masks"],
            split=args.split,
            dataset_id=args.dataset_id,
            label=args.label,
        )
        save_prediction_bundle(args.save_predictions, bundle)
        log.info("wrote %s", args.save_predictions)


if __name__ == "__main__":
    main()
