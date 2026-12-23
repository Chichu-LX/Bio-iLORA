"""Source-specific drug-target embedding patch for DTI predictions.

The model is intended for matrix-style sources such as DAVIS and KIBA. It
trains only on the selected training-source rows and writes a full validation
prediction vector by patching those sources over an existing fallback model.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import copy
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .pair_memory_lgbm import infer_dti


def stable_hash(text: str) -> int:
    return int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16)


def read_jsonl(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


def split_bucket(drug: str, target: str, modulo: int = 10) -> int:
    return stable_hash(drug + "|" + target) % modulo


def collect_rows(path: Path, sources: set[str]):
    rows = []
    for row in read_jsonl(path):
        source = str(row.get("source", ""))
        if source not in sources:
            continue
        aff = float(row.get("affinity_label") or 0.0)
        y = infer_dti(row.get("dti_label"), aff)
        drug = str(row.get("drug_id", ""))
        target = str(row.get("target_id", ""))
        rows.append((drug, target, source, y))
    return rows


def build_stats(rows):
    drug_counts: dict[str, Counter] = defaultdict(Counter)
    target_counts: dict[str, Counter] = defaultdict(Counter)
    source_counts: dict[str, Counter] = defaultdict(Counter)
    for drug, target, source, y in rows:
        drug_counts[drug][y] += 1
        target_counts[target][y] += 1
        source_counts[source][y] += 1
    stats = {
        "drug": drug_counts,
        "target": target_counts,
        "source": source_counts,
    }
    return stats


def collect_valid(path: Path):
    rows, labels, sources = [], [], []
    for row in read_jsonl(path):
        aff = float(row.get("affinity_label") or 0.0)
        y = infer_dti(row.get("dti_label"), aff)
        rows.append((str(row.get("drug_id", "")), str(row.get("target_id", "")), str(row.get("source", "")), y))
        labels.append(y)
        sources.append(str(row.get("source", "")))
    return rows, np.asarray(labels, dtype=np.int8), np.asarray(sources, dtype=object)


def make_vocab(rows):
    drugs = {"<unk>": 0}
    targets = {"<unk>": 0}
    sources = {"<unk>": 0}
    for d, t, s, _ in rows:
        if d not in drugs:
            drugs[d] = len(drugs)
        if t not in targets:
            targets[t] = len(targets)
        if s not in sources:
            sources[s] = len(sources)
    return drugs, targets, sources


def prior(counter: Counter, default: float) -> float:
    total = counter[0] + counter[1]
    return counter[1] / total if total else default


def materialize(rows, vocabs, stats, global_prior: float):
    drugs, targets, sources = vocabs
    d_idx, t_idx, s_idx, nums, labels = [], [], [], [], []
    for d, t, s, y in rows:
        dc = stats["drug"].get(d, Counter())
        tc = stats["target"].get(t, Counter())
        sc = stats["source"].get(s, Counter())
        d_idx.append(drugs.get(d, 0))
        t_idx.append(targets.get(t, 0))
        s_idx.append(sources.get(s, 0))
        nums.append(
            [
                prior(dc, global_prior),
                prior(tc, global_prior),
                prior(sc, global_prior),
                math.log1p(dc[0] + dc[1]),
                math.log1p(tc[0] + tc[1]),
                math.log1p(sc[0] + sc[1]),
                float(d in stats["drug"]),
                float(t in stats["target"]),
            ]
        )
        labels.append(y)
    return (
        torch.tensor(d_idx, dtype=torch.long),
        torch.tensor(t_idx, dtype=torch.long),
        torch.tensor(s_idx, dtype=torch.long),
        torch.tensor(np.asarray(nums, dtype=np.float32)),
        torch.tensor(np.asarray(labels, dtype=np.float32)),
    )


class MatrixModel(nn.Module):
    def __init__(self, n_drugs: int, n_targets: int, n_sources: int, dim: int, hidden: int):
        super().__init__()
        self.drug = nn.Embedding(n_drugs, dim)
        self.target = nn.Embedding(n_targets, dim)
        self.source = nn.Embedding(n_sources, 8)
        self.drug_bias = nn.Embedding(n_drugs, 1)
        self.target_bias = nn.Embedding(n_targets, 1)
        self.mlp = nn.Sequential(
            nn.Linear(dim * 3 + 8 + 8, hidden),
            nn.ReLU(),
            nn.Dropout(0.08),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, drug, target, source, nums):
        d = self.drug(drug)
        t = self.target(target)
        x = torch.cat([d, t, d * t, self.source(source), nums], dim=-1)
        return self.mlp(x).squeeze(-1) + self.drug_bias(drug).squeeze(-1) + self.target_bias(target).squeeze(-1)


def predict(model, tensors, batch_size: int, device: torch.device):
    loader = DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=False)
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for batch in loader:
            batch = [x.to(device) for x in batch]
            logits = model(*batch[:-1])
            ys.append(batch[-1].cpu().numpy())
            ps.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)


def metric_block(y, p):
    out = {"n": int(len(y)), "pos": int(y.sum()), "neg": int(len(y) - y.sum())}
    if len(np.unique(y)) < 2:
        out.update({"auroc": None, "auprc": None})
    else:
        out.update({"auroc": float(roc_auc_score(y, p)), "auprc": float(average_precision_score(y, p))})
    return out


def by_source(y, p, sources):
    out = {"overall": metric_block(y, p), "by_source": {}}
    for source in sorted(set(sources.tolist())):
        mask = sources == source
        out["by_source"][source] = metric_block(y[mask], p[mask])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--train", default="data/05_splits/step7/unified_train.jsonl.gz")
    parser.add_argument("--valid", default="data/05_splits/step7/unified_valid.jsonl.gz")
    parser.add_argument("--fallback-pred", default="results/step14_target_morgan_calibrated_stats_1m/predictions.npz")
    parser.add_argument("--output-dir", default="results/step14_source_embedding_patch_dti")
    parser.add_argument("--sources", default="davis,kiba")
    parser.add_argument("--dim", type=int, default=96)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    args = parser.parse_args()

    project = Path(args.project_dir)
    out_dir = project / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    selected_sources = {x.strip() for x in args.sources.split(",") if x.strip()}
    train_rows = collect_rows(project / args.train, selected_sources)
    valid_rows_all, y_valid_all, valid_sources = collect_valid(project / args.valid)
    valid_rows = [r for r in valid_rows_all if r[2] in selected_sources]
    selected_mask = np.asarray([s in selected_sources for s in valid_sources], dtype=bool)

    if not train_rows or not valid_rows:
        raise RuntimeError("No train/valid rows for selected sources")
    global_prior = sum(r[3] for r in train_rows) / max(len(train_rows), 1)
    vocabs = make_vocab(train_rows)
    fit_rows = [r for r in train_rows if split_bucket(r[0], r[1]) < 8]
    monitor_rows = [r for r in train_rows if split_bucket(r[0], r[1]) >= 8]
    if not fit_rows or len({r[3] for r in monitor_rows}) < 2:
        fit_rows = train_rows
        monitor_rows = train_rows
    fit_stats = build_stats(fit_rows)
    train_tensors = materialize(fit_rows, vocabs, fit_stats, global_prior)
    monitor_tensors = materialize(monitor_rows, vocabs, fit_stats, global_prior)
    valid_tensors = materialize(valid_rows, vocabs, fit_stats, global_prior)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MatrixModel(len(vocabs[0]), len(vocabs[1]), len(vocabs[2]), args.dim, args.hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    y_train = train_tensors[-1].numpy()
    pos_weight = torch.tensor([(len(y_train) - y_train.sum()) / max(y_train.sum(), 1.0)], dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    loader = DataLoader(TensorDataset(*train_tensors), batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)

    best = {"monitor_auroc": -1.0, "monitor_auprc": -1.0, "epoch": 0}
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in loader:
            batch = [x.to(device) for x in batch]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(*batch[:-1]), batch[-1])
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        y_mon, p_mon = predict(model, monitor_tensors, args.batch_size * 2, device)
        auroc = float(roc_auc_score(y_mon, p_mon))
        auprc = float(average_precision_score(y_mon, p_mon))
        print(
            json.dumps(
                {"event": "epoch", "epoch": epoch, "loss": float(np.mean(losses)), "monitor_auroc": auroc, "monitor_auprc": auprc},
                ensure_ascii=False,
            ),
            flush=True,
        )
        if auroc > best["monitor_auroc"]:
            best = {"monitor_auroc": auroc, "monitor_auprc": auprc, "epoch": epoch}
            best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)
    y_sel, p_sel = predict(model, valid_tensors, args.batch_size * 2, device)
    patch_valid_metrics = metric_block(y_sel, p_sel)
    fallback = np.load(project / args.fallback_pred)
    pred = np.asarray(fallback["valid_dti_pred"], dtype=np.float64).copy()
    pred[selected_mask] = p_sel.astype(np.float64)
    report = {
        "sources": sorted(selected_sources),
        "device": str(device),
        "train_rows": len(train_rows),
        "fit_rows": len(fit_rows),
        "monitor_rows": len(monitor_rows),
        "valid_patch_rows": int(selected_mask.sum()),
        "drug_vocab": len(vocabs[0]),
        "target_vocab": len(vocabs[1]),
        "source_vocab": len(vocabs[2]),
        "best_internal_monitor": best,
        "patch_valid_metrics": patch_valid_metrics,
        "patched": by_source(y_valid_all, pred, valid_sources),
    }
    np.savez_compressed(out_dir / "predictions.npz", valid_dti=y_valid_all, valid_dti_pred=pred, valid_source=valid_sources)
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
