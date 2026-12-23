"""ID/skeleton/target embedding DTI model for warm internal splits."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .pair_memory_lgbm import infer_dti


def read_jsonl(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


def bucket(text: str, modulo: int) -> int:
    return int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16) % modulo


def collect_targets_sources(train_path: Path, valid_path: Path):
    targets, sources = {}, {}
    for path in [train_path, valid_path]:
        for row in read_jsonl(path):
            t = str(row.get("target_id", ""))
            s = str(row.get("source", ""))
            if t not in targets:
                targets[t] = len(targets)
            if s not in sources:
                sources[s] = len(sources)
    return targets, sources


def materialize(path: Path, targets: dict[str, int], sources: dict[str, int], drug_buckets: int, skeleton_buckets: int, max_rows: int = 0):
    drug_idx, skel_idx, target_idx, source_idx, nums, labels = [], [], [], [], [], []
    n = 0
    for row in read_jsonl(path):
        if max_rows and n >= max_rows:
            break
        n += 1
        aff = float(row.get("affinity_label") or 0.0)
        y = infer_dti(row.get("dti_label"), aff)
        d = str(row.get("drug_id", ""))
        t = str(row.get("target_id", ""))
        s = str(row.get("source", ""))
        n_ls = float(row.get("drug_small_count") or 0)
        n_ps = float(row.get("protein_small_count") or 0)
        n_lm = float(row.get("drug_macro_count") or 0)
        n_pm = float(row.get("protein_macro_count") or 0)
        small_n = float(len(row.get("small_cross_edges") or []))
        macro_n = float(len(row.get("macro_cross_edges") or []))
        drug_idx.append(bucket(d, drug_buckets))
        skel_idx.append(bucket(d.split("-")[0], skeleton_buckets))
        target_idx.append(targets[t])
        source_idx.append(sources[s])
        nums.append([
            n_ls / 32.0, n_ps / 64.0, n_lm / 16.0, n_pm / 16.0,
            small_n / 64.0, macro_n / 64.0,
            n_ls * n_ps / 2048.0, n_lm * n_pm / 256.0,
        ])
        labels.append(y)
        if n % 200000 == 0:
            print(json.dumps({"event": "materialized_rows", "path": str(path), "rows": n}, ensure_ascii=False), flush=True)
    return (
        torch.tensor(drug_idx, dtype=torch.long),
        torch.tensor(skel_idx, dtype=torch.long),
        torch.tensor(target_idx, dtype=torch.long),
        torch.tensor(source_idx, dtype=torch.long),
        torch.tensor(np.asarray(nums, dtype=np.float32)),
        torch.tensor(labels, dtype=torch.float32),
    )


class Model(nn.Module):
    def __init__(self, drug_buckets: int, skeleton_buckets: int, n_targets: int, n_sources: int, dim: int = 32):
        super().__init__()
        self.drug = nn.Embedding(drug_buckets, dim)
        self.skel = nn.Embedding(skeleton_buckets, dim)
        self.target = nn.Embedding(n_targets, dim)
        self.source = nn.Embedding(n_sources, 8)
        self.mlp = nn.Sequential(
            nn.Linear(dim * 3 + 8 + 8, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(self, drug, skel, target, source, nums):
        x = torch.cat([self.drug(drug), self.skel(skel), self.target(target), self.source(source), nums], dim=-1)
        return self.mlp(x).squeeze(-1)


def predict(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for batch in loader:
            batch = [x.to(device) for x in batch]
            logits = model(*batch[:-1])
            ps.append(torch.sigmoid(logits).cpu().numpy())
            ys.append(batch[-1].cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--output-dir", default="results/step14_id_embedding_dti")
    parser.add_argument("--train", default="data/05_splits/step7/unified_train.jsonl.gz")
    parser.add_argument("--valid", default="data/05_splits/step7/unified_valid.jsonl.gz")
    parser.add_argument("--max-train-rows", type=int, default=0)
    parser.add_argument("--drug-buckets", type=int, default=1048576)
    parser.add_argument("--skeleton-buckets", type=int, default=524288)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8192)
    args = parser.parse_args()
    project = Path(args.project_dir)
    out_dir = project / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = project / args.train
    valid_path = project / args.valid
    print(json.dumps({"event": "collect_targets_sources"}, ensure_ascii=False), flush=True)
    targets, sources = collect_targets_sources(train_path, valid_path)
    print(json.dumps({"event": "materialize_train"}, ensure_ascii=False), flush=True)
    train_tensors = materialize(train_path, targets, sources, args.drug_buckets, args.skeleton_buckets, args.max_train_rows)
    print(json.dumps({"event": "materialize_valid"}, ensure_ascii=False), flush=True)
    valid_tensors = materialize(valid_path, targets, sources, args.drug_buckets, args.skeleton_buckets, 0)
    train_loader = DataLoader(TensorDataset(*train_tensors), batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    valid_loader = DataLoader(TensorDataset(*valid_tensors), batch_size=args.batch_size * 2, shuffle=False, num_workers=2, pin_memory=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Model(args.drug_buckets, args.skeleton_buckets, len(targets), len(sources)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    y_train = train_tensors[-1].numpy()
    pos_weight = torch.tensor([(len(y_train) - y_train.sum()) / max(y_train.sum(), 1.0)], dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    best = {"auroc": 0.0, "auprc": 0.0, "epoch": 0}
    best_pred = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            batch = [x.to(device) for x in batch]
            opt.zero_grad(set_to_none=True)
            logits = model(*batch[:-1])
            loss = loss_fn(logits, batch[-1])
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        y_valid, p_valid = predict(model, valid_loader, device)
        auroc = float(roc_auc_score(y_valid, p_valid))
        auprc = float(average_precision_score(y_valid, p_valid))
        print(json.dumps({"event": "epoch", "epoch": epoch, "loss": float(np.mean(losses)), "auroc": auroc, "auprc": auprc}, ensure_ascii=False), flush=True)
        if auroc > best["auroc"]:
            best = {"auroc": auroc, "auprc": auprc, "epoch": epoch}
            best_pred = p_valid
    y_valid = valid_tensors[-1].numpy()
    np.savez_compressed(out_dir / "predictions.npz", valid_dti=y_valid, valid_dti_pred=best_pred)
    metrics = {
        "train_rows": int(len(train_tensors[-1])),
        "valid_rows": int(len(valid_tensors[-1])),
        "targets": len(targets),
        "sources": len(sources),
        "device": str(device),
        "dti": best,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
