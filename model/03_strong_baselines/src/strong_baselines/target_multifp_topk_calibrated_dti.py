"""Multi-fingerprint top-k target-conditioned calibrated DTI baseline."""
from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
from rdkit import Chem
from rdkit.Chem import RDKFingerprint

from .dti_utils import fold_for_pair, metric_block, stable_hash, write_json
from .pair_memory_lgbm import infer_dti
from .target_morgan_knn_dti import bits_to_int, tanimoto


DESC_KEYS = ("mol_wt", "logp", "tpsa", "hbd", "hba", "rotatable_bonds", "rings", "heavy_atoms", "formal_charge")
SOURCE_KEYS = ("bindingdb", "davis", "kiba", "pdbbind")
SOURCE_TARGET_REF = "__source_target_ref__"


def read_jsonl(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


def split_bucket(drug: str, target: str) -> int:
    return fold_for_pair(drug, target, 10)


def collect_rows(path: Path, max_rows: int):
    rows, drug_ids = [], set()
    for n, row in enumerate(read_jsonl(path), 1):
        if max_rows and n > max_rows:
            break
        aff = float(row.get("affinity_label") or 0.0)
        y = infer_dti(row.get("dti_label"), aff)
        d = str(row.get("drug_id", ""))
        t = str(row.get("target_id", ""))
        s = str(row.get("source", ""))
        rows.append((d, t, s, y, aff))
        drug_ids.add(d)
    return rows, drug_ids


def collect_valid(path: Path):
    rows, drug_ids = [], set()
    for row in read_jsonl(path):
        aff = float(row.get("affinity_label") or 0.0)
        y = infer_dti(row.get("dti_label"), aff)
        d = str(row.get("drug_id", ""))
        t = str(row.get("target_id", ""))
        s = str(row.get("source", ""))
        rows.append((d, t, s, y, aff))
        drug_ids.add(d)
    return rows, drug_ids


def load_drug_records(entity_jsonl: Path, drug_ids: set[str]):
    out = {}
    with gzip.open(entity_jsonl, "rt", encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if obj.get("entity_type") != "drug" or obj.get("status") != "ok":
                continue
            entity_id = str(obj.get("entity_id", ""))
            if entity_id not in drug_ids:
                continue
            desc = obj.get("descriptors") or {}
            rdk_fp = 0
            smiles = str(obj.get("smiles") or "")
            if smiles:
                try:
                    mol = Chem.MolFromSmiles(smiles)
                    if mol is not None:
                        rdk_fp = bits_to_int(list(RDKFingerprint(mol, fpSize=2048).GetOnBits()))
                except Exception:
                    rdk_fp = 0
            out[entity_id] = {
                "morgan": bits_to_int(desc.get("morgan_on_bits") or []),
                "maccs": bits_to_int(desc.get("maccs_on_bits") or []),
                "rdk": rdk_fp,
                "desc": np.asarray([float(desc.get(k) or 0.0) for k in DESC_KEYS], dtype=np.float32),
            }
            if len(out) >= len(drug_ids):
                break
            if i % 200000 == 0:
                print(json.dumps({"event": "scan_entity_jsonl", "lines": i, "records": len(out)}, ensure_ascii=False), flush=True)
    return out


def pack_ref(labels, records, max_per_class: int, counts_counter: Counter, aff_by_drug: dict[str, float]):
    pos_ids = sorted(labels[1], key=stable_hash)[:max_per_class]
    neg_ids = sorted(labels[0], key=stable_hash)[:max_per_class]
    pos_desc = [records[d]["desc"] for d in pos_ids if d in records]
    neg_desc = [records[d]["desc"] for d in neg_ids if d in records]
    pos_mat = np.vstack(pos_desc) if pos_desc else np.zeros((0, len(DESC_KEYS)), dtype=np.float32)
    neg_mat = np.vstack(neg_desc) if neg_desc else np.zeros((0, len(DESC_KEYS)), dtype=np.float32)
    return {
        "pos_morgan": [records[d]["morgan"] for d in pos_ids if d in records and records[d]["morgan"]],
        "neg_morgan": [records[d]["morgan"] for d in neg_ids if d in records and records[d]["morgan"]],
        "pos_maccs": [records[d]["maccs"] for d in pos_ids if d in records and records[d]["maccs"]],
        "neg_maccs": [records[d]["maccs"] for d in neg_ids if d in records and records[d]["maccs"]],
        "pos_rdk": [records[d]["rdk"] for d in pos_ids if d in records and records[d]["rdk"]],
        "neg_rdk": [records[d]["rdk"] for d in neg_ids if d in records and records[d]["rdk"]],
        "pos_morgan_aff": [
            (records[d]["morgan"], aff_by_drug.get(d, 0.0))
            for d in pos_ids
            if d in records and records[d]["morgan"]
        ],
        "pos_maccs_aff": [
            (records[d]["maccs"], aff_by_drug.get(d, 0.0))
            for d in pos_ids
            if d in records and records[d]["maccs"]
        ],
        "pos_rdk_aff": [
            (records[d]["rdk"], aff_by_drug.get(d, 0.0))
            for d in pos_ids
            if d in records and records[d]["rdk"]
        ],
        "pos_desc_mean": pos_mat.mean(axis=0) if len(pos_mat) else np.zeros(len(DESC_KEYS), dtype=np.float32),
        "pos_desc_std": pos_mat.std(axis=0) if len(pos_mat) else np.ones(len(DESC_KEYS), dtype=np.float32),
        "pos_desc_n": int(len(pos_mat)),
        "neg_desc_mean": neg_mat.mean(axis=0) if len(neg_mat) else np.zeros(len(DESC_KEYS), dtype=np.float32),
        "neg_desc_std": neg_mat.std(axis=0) if len(neg_mat) else np.ones(len(DESC_KEYS), dtype=np.float32),
        "neg_desc_n": int(len(neg_mat)),
        "counts": counts_counter,
    }


def build_refs(rows, records, max_per_class: int):
    by_target: dict[str, dict[int, set[str]]] = defaultdict(lambda: {0: set(), 1: set()})
    by_source_target: dict[tuple[str, str], dict[int, set[str]]] = defaultdict(lambda: {0: set(), 1: set()})
    counts: dict[str, Counter] = defaultdict(Counter)
    stats = {
        "source": defaultdict(Counter),
        "source_target": defaultdict(Counter),
        "drug": defaultdict(Counter),
        "skeleton": defaultdict(Counter),
        "target": counts,
    }
    aff_by_target: dict[str, dict[str, float]] = defaultdict(dict)
    aff_by_source_target: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for d, t, s, y, aff in rows:
        by_target[t][y].add(d)
        by_source_target[(s, t)][y].add(d)
        counts[t][y] += 1
        stats["source"][s][y] += 1
        stats["source_target"][(s, t)][y] += 1
        stats["drug"][d][y] += 1
        stats["skeleton"][d.split("-")[0]][y] += 1
        old_target_aff = aff_by_target[t].get(d, 0.0)
        aff_by_target[t][d] = max(old_target_aff, float(aff or 0.0))
        old_aff = aff_by_source_target[(s, t)].get(d, 0.0)
        aff_by_source_target[(s, t)][d] = max(old_aff, float(aff or 0.0))
    refs = {}
    for target, labels in by_target.items():
        refs[target] = pack_ref(labels, records, max_per_class, counts[target], aff_by_target[target])
    for (source, target), labels in by_source_target.items():
        refs[(SOURCE_TARGET_REF, source, target)] = pack_ref(
            labels,
            records,
            max_per_class,
            stats["source_target"][(source, target)],
            aff_by_source_target[(source, target)],
        )
    total_pos = sum(c[1] for c in counts.values())
    total = sum(sum(c.values()) for c in counts.values())
    return refs, stats, total_pos / max(total, 1)


def prior(counter: Counter, default: float) -> float:
    total = counter[0] + counter[1]
    return counter[1] / total if total else default


def topk_summary(fp: int, refs: list[int], ks=(1, 3, 5, 10, 25)):
    if not fp or not refs:
        return [0.0] * (len(ks) * 2 + 4)
    sims = [tanimoto(fp, ref) for ref in refs]
    sims.sort(reverse=True)
    out = []
    for k in ks:
        vals = sims[: min(k, len(sims))]
        out.extend([vals[0] if vals else 0.0, float(np.mean(vals)) if vals else 0.0])
    arr = np.asarray(sims, dtype=np.float32)
    out.extend([float((arr >= x).sum()) for x in (0.9, 0.8, 0.7, 0.6)])
    return out


def topk_summary_with_affinity(fp: int, refs: list[tuple[int, float]], ks=(1, 3, 5, 10, 25), aff_ks=(1, 3, 5, 10)):
    if not fp or not refs:
        return [0.0] * (len(ks) * 2 + 4), [0.0] * (len(aff_ks) * 4 + 3)
    vals = [(tanimoto(fp, ref_fp), float(aff or 0.0)) for ref_fp, aff in refs]
    vals.sort(key=lambda x: x[0], reverse=True)
    sims_all = np.asarray([x[0] for x in vals], dtype=np.float32)
    base = []
    for k in ks:
        sims = sims_all[: min(k, len(sims_all))]
        base.extend([float(sims[0]) if len(sims) else 0.0, float(sims.mean()) if len(sims) else 0.0])
    base.extend([float((sims_all >= x).sum()) for x in (0.9, 0.8, 0.7, 0.6)])
    out = []
    for k in aff_ks:
        top = vals[: min(k, len(vals))]
        sims = np.asarray([x[0] for x in top], dtype=np.float32)
        affs = np.asarray([x[1] for x in top], dtype=np.float32)
        weights = sims / max(float(sims.sum()), 1e-6)
        out.extend([float(affs.max()), float(affs.mean()), float((weights * affs).sum()), float((sims * affs).max())])
    affs_all = np.asarray([x[1] for x in vals], dtype=np.float32)
    weights_all = sims_all / max(float(sims_all.sum()), 1e-6)
    out.extend([float((weights_all * affs_all).sum()), float(affs_all.mean()), float(affs_all.max())])
    return base, out


def desc_summary(desc: np.ndarray, mean: np.ndarray, std: np.ndarray, n: int):
    if desc is None or not n:
        return [0.0] * (len(DESC_KEYS) * 2 + 3)
    diff = np.abs(desc - mean)
    z = diff / (std + 1e-3)
    return diff.astype(float).tolist() + z.astype(float).tolist() + [float(diff.mean()), float(z.mean()), float(np.linalg.norm(z))]


def ref_feature_block(ref, morgan: int, maccs: int, rdk: int, desc: np.ndarray, global_prior: float, include_counts: bool = True):
    pm, pma = topk_summary_with_affinity(morgan, ref.get("pos_morgan_aff", []))
    nm = topk_summary(morgan, ref.get("neg_morgan", []))
    pc, pca = topk_summary_with_affinity(maccs, ref.get("pos_maccs_aff", []))
    nc = topk_summary(maccs, ref.get("neg_maccs", []))
    pr, pra = topk_summary_with_affinity(rdk, ref.get("pos_rdk_aff", []))
    nr = topk_summary(rdk, ref.get("neg_rdk", []))
    pd = desc_summary(desc, ref.get("pos_desc_mean"), ref.get("pos_desc_std"), int(ref.get("pos_desc_n", 0)))
    nd = desc_summary(desc, ref.get("neg_desc_mean"), ref.get("neg_desc_std"), int(ref.get("neg_desc_n", 0)))
    out = []
    for a, b in [(pm, nm), (pc, nc), (pr, nr), (pd, nd)]:
        out.extend(a)
        out.extend(b)
        out.extend([u - v for u, v in zip(a, b)])
    out.extend(pma)
    out.extend(pca)
    out.extend(pra)
    out.extend([u - v for u, v in zip(pma, pca)])
    out.extend([u - v for u, v in zip(pma, pra)])
    out.extend([u - v for u, v in zip(pca, pra)])
    if include_counts:
        out.extend(
            [
                float(len(ref.get("pos_morgan", []))),
                float(len(ref.get("neg_morgan", []))),
                prior(ref.get("counts", Counter()), global_prior),
            ]
        )
    return out


def stat_features(counter: Counter, default: float):
    pos = float(counter[1])
    neg = float(counter[0])
    total = pos + neg
    return [math.log1p(total), math.log1p(pos), math.log1p(neg), pos / total if total else default]


def row_feature(row, refs, stats, records, global_prior: float):
    d, t, s, y, aff = row
    rec = records.get(d)
    morgan = rec["morgan"] if rec else 0
    maccs = rec["maccs"] if rec else 0
    rdk = rec["rdk"] if rec else 0
    desc = rec["desc"] if rec else np.zeros(len(DESC_KEYS), dtype=np.float32)
    ref = refs.get(t, {"counts": Counter()})
    x = ref_feature_block(ref, morgan, maccs, rdk, desc, global_prior, include_counts=False)
    x.extend(desc.astype(float).tolist())
    x.extend(
        [
            float(len(ref.get("pos_morgan", []))),
            float(len(ref.get("neg_morgan", []))),
            prior(ref.get("counts", Counter()), global_prior),
            float(morgan.bit_count()) / 128.0 if morgan else 0.0,
            float(maccs.bit_count()) / 64.0 if maccs else 0.0,
            float(rdk.bit_count()) / 256.0 if rdk else 0.0,
            float(stable_hash(s) % 64) / 63.0,
        ]
    )
    source_norm = str(s).lower()
    x.extend([1.0 if source_norm == key else 0.0 for key in SOURCE_KEYS])
    source_ref = refs.get((SOURCE_TARGET_REF, s, t), {"counts": Counter()})
    x.extend(ref_feature_block(source_ref, morgan, maccs, rdk, desc, global_prior))
    for name, key in [("source", s), ("source_target", (s, t)), ("drug", d), ("skeleton", d.split("-")[0]), ("target", t)]:
        x.extend(stat_features(stats[name].get(key, Counter()), global_prior))
    return x, y


def featurize(rows, refs, stats, records, global_prior):
    xs, ys = [], []
    for i, row in enumerate(rows, 1):
        x, y = row_feature(row, refs, stats, records, global_prior)
        xs.append(x)
        ys.append(y)
        if i % 50000 == 0:
            print(json.dumps({"event": "featurized", "rows": i}, ensure_ascii=False), flush=True)
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--train", default="data/05_splits/step7/unified_train.jsonl.gz")
    parser.add_argument("--valid", default="data/05_splits/step7/unified_valid.jsonl.gz")
    parser.add_argument("--entity-jsonl", default="data/03_processed/unified/enhanced_entity_summaries.jsonl.gz")
    parser.add_argument("--output-dir", default="results/step14_target_multifp_topk")
    parser.add_argument("--max-train-rows", type=int, default=0)
    parser.add_argument("--max-per-class", type=int, default=3000)
    parser.add_argument("--save-features", action="store_true")
    args = parser.parse_args()
    project = Path(args.project_dir)
    out_dir = project / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"event": "collect"}, ensure_ascii=False), flush=True)
    train_rows, train_drugs = collect_rows(project / args.train, args.max_train_rows)
    valid_rows, valid_drugs = collect_valid(project / args.valid)
    print(json.dumps({"event": "load_records", "drug_ids": len(train_drugs | valid_drugs)}, ensure_ascii=False), flush=True)
    records = load_drug_records(project / args.entity_jsonl, train_drugs | valid_drugs)
    ref_rows = [r for r in train_rows if split_bucket(r[0], r[1]) < 8]
    calib_rows = [r for r in train_rows if split_bucket(r[0], r[1]) >= 8]
    print(json.dumps({"event": "build_refs", "ref_rows": len(ref_rows), "calib_rows": len(calib_rows)}, ensure_ascii=False), flush=True)
    refs, stats, prior0 = build_refs(ref_rows, records, args.max_per_class)
    print(json.dumps({"event": "featurize_calib"}, ensure_ascii=False), flush=True)
    x_calib, y_calib = featurize(calib_rows, refs, stats, records, prior0)
    if args.save_features:
        np.savez_compressed(out_dir / "calib_features.npz", x=x_calib, y=y_calib)
    clf = lgb.LGBMClassifier(
        n_estimators=800,
        learning_rate=0.03,
        num_leaves=95,
        min_child_samples=35,
        subsample=0.9,
        colsample_bytree=0.85,
        reg_lambda=1.5,
        objective="binary",
        n_jobs=14,
        random_state=20260612,
    )
    print(json.dumps({"event": "fit"}, ensure_ascii=False), flush=True)
    clf.fit(x_calib, y_calib, eval_set=[(x_calib, y_calib)], eval_metric=["auc", "average_precision"], callbacks=[lgb.log_evaluation(50)])
    print(json.dumps({"event": "build_full_refs"}, ensure_ascii=False), flush=True)
    full_refs, full_stats, full_prior = build_refs(train_rows, records, args.max_per_class)
    print(json.dumps({"event": "featurize_valid"}, ensure_ascii=False), flush=True)
    x_valid, y_valid = featurize(valid_rows, full_refs, full_stats, records, full_prior)
    if args.save_features:
        np.savez_compressed(out_dir / "valid_features.npz", x=x_valid, y=y_valid)
    pred = clf.predict_proba(x_valid)[:, 1]
    metrics = {
        "train_rows": len(train_rows),
        "calib_rows": len(calib_rows),
        "valid_rows": len(valid_rows),
        "drug_records_loaded": len(records),
        "max_per_class": args.max_per_class,
        "dti": metric_block(y_valid, pred),
    }
    np.savez_compressed(out_dir / "predictions.npz", valid_dti=y_valid, valid_dti_pred=pred)
    write_json(out_dir / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
