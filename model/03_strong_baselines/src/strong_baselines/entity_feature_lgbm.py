"""Entity-feature LightGBM baseline using cached ligand/protein summaries."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.metrics import average_precision_score, mean_absolute_error, mean_squared_error, roc_auc_score

from .pair_memory_lgbm import Running, edge_stats, infer_dti


AA = list("ACDEFGHIKLMNPQRSTVWY")
RES_GROUPS = ["hydrophobic", "aromatic", "acidic", "basic", "polar", "special"]
DESC_KEYS = [
    "mol_wt",
    "logp",
    "tpsa",
    "hbd",
    "hba",
    "rotatable_bonds",
    "rings",
    "heavy_atoms",
    "formal_charge",
    "morgan_num_on_bits",
]
DRUG_DIM = len(DESC_KEYS) + 128 + 167 + 16
PROTEIN_DIM = 1 + len(AA) + len(RES_GROUPS) + 13 + 10 * 4 + 8


def stable_hash(text: str, modulo: int) -> int:
    return int(hashlib.md5(str(text).encode("utf-8")).hexdigest(), 16) % modulo


def read_jsonl(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


def finite(value) -> float:
    try:
        x = float(value)
        return x if math.isfinite(x) else 0.0
    except Exception:
        return 0.0


def fixed_vec(values, dim: int) -> np.ndarray:
    arr = np.asarray([finite(x) for x in values], dtype=np.float32).reshape(-1)
    if len(arr) >= dim:
        return arr[:dim]
    out = np.zeros(dim, dtype=np.float32)
    out[: len(arr)] = arr
    return out


def collect_ids(paths: list[Path], max_rows: int = 0) -> tuple[set[str], set[str]]:
    drugs, proteins = set(), set()
    n = 0
    for path in paths:
        for row in read_jsonl(path):
            if max_rows and n >= max_rows:
                break
            n += 1
            drugs.add(str(row.get("drug_id", "")))
            proteins.add(str(row.get("target_id", "")))
    return drugs, proteins


def load_records(db_path: Path, entity_type: str, ids: set[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not ids:
        return out
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()
    id_list = list(ids)
    for i in range(0, len(id_list), 800):
        chunk = id_list[i : i + 800]
        placeholders = ",".join("?" for _ in chunk)
        sql = (
            "select entity_id, record_json from entities "
            f"where entity_type=? and status='ok' and entity_id in ({placeholders})"
        )
        for entity_id, record_json in cur.execute(sql, [entity_type, *chunk]):
            try:
                out[entity_id] = json.loads(record_json)
            except Exception:
                continue
    con.close()
    return out


def load_records_from_jsonl(entity_jsonl: Path, ids_by_type: dict[str, set[str]]) -> dict[str, dict[str, dict]]:
    out = {entity_type: {} for entity_type in ids_by_type}
    total_needed = sum(len(v) for v in ids_by_type.values())
    with gzip.open(entity_jsonl, "rt", encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            try:
                obj = json.loads(line)
            except Exception:
                continue
            entity_type = str(obj.get("entity_type", ""))
            entity_id = str(obj.get("entity_id", ""))
            if entity_type not in ids_by_type or entity_id not in ids_by_type[entity_type]:
                continue
            if obj.get("status") != "ok":
                continue
            out[entity_type][entity_id] = obj
            if sum(len(v) for v in out.values()) >= total_needed:
                break
            if i % 200000 == 0:
                print(json.dumps({"event": "scan_entity_jsonl", "lines": i, "loaded": {k: len(v) for k, v in out.items()}}, ensure_ascii=False), flush=True)
    return out


def drug_features(record: dict | None) -> np.ndarray:
    if not record:
        return np.zeros(DRUG_DIM, dtype=np.float32)
    desc = record.get("descriptors") or {}
    feats = [finite(desc.get(k)) for k in DESC_KEYS]
    morgan = np.zeros(128, dtype=np.float32)
    for bit in desc.get("morgan_on_bits") or []:
        morgan[int(bit) % len(morgan)] = 1.0
    maccs = np.zeros(167, dtype=np.float32)
    for bit in desc.get("maccs_on_bits") or []:
        b = int(bit)
        if 0 <= b < len(maccs):
            maccs[b] = 1.0
    small = record.get("small_communities") or []
    macro = record.get("macro_communities") or []
    group_counts = Counter()
    fg_counts = Counter()
    charge_sum = 0.0
    charge_n = 0
    for comm in small:
        for name, val in (comm.get("pharmacophore_counts") or {}).items():
            group_counts[name] += finite(val)
        for fg in comm.get("functional_groups") or []:
            fg_counts[fg] += 1
        charge_sum += finite(comm.get("gasteiger_charge_sum"))
        charge_n += max(int(comm.get("size") or 0), 0)
    comm_feats = [
        finite(record.get("num_atoms")),
        finite(record.get("num_bonds")),
        float(len(small)),
        float(len(macro)),
        group_counts["donor"],
        group_counts["acceptor"],
        group_counts["hydrophobic"],
        group_counts["aromatic"],
        group_counts["polar"],
        group_counts["positive"],
        group_counts["negative"],
        float(fg_counts["aromatic_ring"]),
        float(fg_counts["halogen"]),
        float(fg_counts["amine"]),
        charge_sum / max(charge_n, 1),
        finite((record.get("sequence_semantic_features") or {}).get("smiles_length")),
    ]
    return fixed_vec([*feats, *morgan.tolist(), *maccs.tolist(), *comm_feats], DRUG_DIM)


def protein_features(record: dict | None) -> np.ndarray:
    if not record:
        return np.zeros(PROTEIN_DIM, dtype=np.float32)
    small = record.get("small_communities") or []
    macro = record.get("macro_communities") or []
    seq_len = finite(record.get("sequence_length"))
    aa_counts = Counter()
    group_counts = Counter()
    phys_sum = np.zeros(13, dtype=np.float64)
    phys_n = 0.0
    iv_sum = np.zeros(10, dtype=np.float64)
    iv_max = np.zeros(10, dtype=np.float64)
    motif_counts = Counter()
    for comm in small:
        size = finite(comm.get("size"))
        for aa, val in (comm.get("residue_counts") or {}).items():
            aa_counts[aa] += finite(val)
        for name, val in (comm.get("residue_group_counts") or {}).items():
            group_counts[name] += finite(val)
        phys = fixed_vec(comm.get("physicochemical_13d_mean") or [], 13).astype(np.float64)
        phys_sum += phys * max(size, 1.0)
        phys_n += max(size, 1.0)
        iv = fixed_vec(comm.get("interaction_vector") or [], 10).astype(np.float64)
        iv_sum += iv
        iv_max = np.maximum(iv_max, iv)
        for motif in comm.get("motifs") or []:
            motif_counts[motif] += 1
    phys_mean = phys_sum / max(phys_n, 1.0)
    aa_vec = [aa_counts[a] / max(seq_len, 1.0) for a in AA]
    group_vec = [group_counts[g] / max(seq_len, 1.0) for g in RES_GROUPS]
    macro_iv_sum = np.zeros(10, dtype=np.float64)
    macro_iv_max = np.zeros(10, dtype=np.float64)
    for comm in macro:
        iv = fixed_vec(comm.get("interaction_vector") or [], 10).astype(np.float64)
        macro_iv_sum += iv
        macro_iv_max = np.maximum(macro_iv_max, iv)
    motif_vec = [
        float(len(small)),
        float(len(macro)),
        float(sum(motif_counts.values())),
        float(motif_counts["kinase_phosphosite_like_motif"]),
        float(motif_counts["casein_kinase_like_motif"]),
        float(motif_counts["glycosylation_like_motif"]),
        float(motif_counts["nucleotide_binding_like_motif"]),
        float(len(record.get("small_graph_edges") or [])),
    ]
    return fixed_vec(
        [seq_len, *aa_vec, *group_vec, *phys_mean.tolist(), *iv_sum.tolist(), *iv_max.tolist(), *macro_iv_sum.tolist(), *macro_iv_max.tolist(), *motif_vec],
        PROTEIN_DIM,
    )


def build_stats(paths: list[Path], max_rows: int = 0):
    drug = defaultdict(Running)
    target = defaultdict(Running)
    source = defaultdict(Running)
    source_target = defaultdict(Running)
    n = pos = aff_n = 0
    aff_sum = 0.0
    for path in paths:
        for row in read_jsonl(path):
            if max_rows and n >= max_rows:
                break
            aff = float(row.get("affinity_label") or 0.0)
            dti = infer_dti(row.get("dti_label"), aff)
            drug_id = str(row.get("drug_id", ""))
            target_id = str(row.get("target_id", ""))
            source_id = str(row.get("source", ""))
            n += 1
            pos += dti
            if aff > 0:
                aff_n += 1
                aff_sum += aff
            drug[drug_id].add(dti, aff)
            target[target_id].add(dti, aff)
            source[source_id].add(dti, aff)
            source_target[(source_id, target_id)].add(dti, aff)
    return {
        "drug": drug,
        "target": target,
        "source": source,
        "source_target": source_target,
        "global_pos": pos / max(n, 1),
        "global_aff": aff_sum / max(aff_n, 1),
        "rows": n,
    }


def featurize(row: dict, stats: dict, drug_cache: dict[str, np.ndarray], protein_cache: dict[str, np.ndarray]):
    aff = float(row.get("affinity_label") or 0.0)
    dti = infer_dti(row.get("dti_label"), aff)
    drug_id = str(row.get("drug_id", ""))
    target_id = str(row.get("target_id", ""))
    source_id = str(row.get("source", ""))
    affinity_type = str(row.get("affinity_type", ""))
    n_ls = float(row.get("drug_small_count") or 0)
    n_ps = float(row.get("protein_small_count") or 0)
    n_lm = float(row.get("drug_macro_count") or 0)
    n_pm = float(row.get("protein_macro_count") or 0)
    small = edge_stats(row.get("small_cross_edges") or [])
    macro = edge_stats(row.get("macro_cross_edges") or [])
    global_pos = float(stats["global_pos"])
    global_aff = float(stats["global_aff"])
    base = [
        n_ls,
        n_ps,
        n_lm,
        n_pm,
        n_ls * n_ps,
        n_lm * n_pm,
        n_ls / max(n_ps, 1.0),
        n_lm / max(n_pm, 1.0),
        float(stable_hash(source_id, 128)) / 127.0,
        float(stable_hash(affinity_type, 128)) / 127.0,
        float(drug_id in stats["drug"]),
        float(target_id in stats["target"]),
        float((source_id, target_id) in stats["source_target"]),
    ]
    stat_feats = []
    for name, key in [
        ("drug", drug_id),
        ("target", target_id),
        ("source", source_id),
        ("source_target", (source_id, target_id)),
    ]:
        stat_feats.extend(stats[name].get(key, Running()).feats(global_pos, global_aff))
    cross = [
        small[1] / max(n_ls + n_ps, 1.0),
        macro[1] / max(n_lm + n_pm, 1.0),
        small[5] - small[2],
        macro[5] - macro[2],
        small[1] / max(macro[1], 1.0),
    ]
    drug_vec = drug_cache.get(drug_id)
    if drug_vec is None:
        drug_vec = np.zeros(DRUG_DIM, dtype=np.float32)
    protein_vec = protein_cache.get(target_id)
    if protein_vec is None:
        protein_vec = np.zeros(PROTEIN_DIM, dtype=np.float32)
    x = np.concatenate(
        [
            np.asarray([*base, *small, *macro, *stat_feats, *cross], dtype=np.float32),
            drug_vec,
            protein_vec,
            drug_vec[:32] * protein_vec[:32],
        ]
    )
    return x, dti, aff


def materialize(paths: list[Path], stats: dict, drug_cache: dict[str, np.ndarray], protein_cache: dict[str, np.ndarray], max_rows: int = 0):
    xs, yd, ya = [], [], []
    for path in paths:
        for row in read_jsonl(path):
            if max_rows and len(xs) >= max_rows:
                break
            x, dti, aff = featurize(row, stats, drug_cache, protein_cache)
            xs.append(x)
            yd.append(dti)
            ya.append(aff)
    return np.vstack(xs).astype(np.float32), np.asarray(yd, dtype=np.int8), np.asarray(ya, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--output-dir", default="results/step14_entity_feature_lgbm")
    parser.add_argument("--train", default="data/05_splits/step7/unified_train.jsonl.gz")
    parser.add_argument("--valid", default="data/05_splits/step7/unified_valid.jsonl.gz")
    parser.add_argument("--csar", default="data/06_external/step7/csar_nrc_hiq_dta_test.jsonl.gz")
    parser.add_argument("--entity-db", default="data/03_processed/unified/entity_cache.sqlite")
    parser.add_argument("--entity-jsonl", default="data/03_processed/unified/enhanced_entity_summaries.jsonl.gz")
    parser.add_argument("--entity-source", choices=["jsonl", "sqlite"], default="jsonl")
    parser.add_argument("--max-train-rows", type=int, default=0)
    args = parser.parse_args()

    project = Path(args.project_dir)
    out_dir = project / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    train_paths = [project / p for p in args.train.split(",") if p]
    valid_path = project / args.valid
    csar_path = project / args.csar
    db_path = project / args.entity_db
    entity_jsonl = project / args.entity_jsonl

    print(json.dumps({"event": "collect_ids"}, ensure_ascii=False), flush=True)
    drug_ids, protein_ids = collect_ids(train_paths, args.max_train_rows)
    valid_drugs, valid_proteins = collect_ids([valid_path, csar_path], 0)
    drug_ids.update(valid_drugs)
    protein_ids.update(valid_proteins)
    print(json.dumps({"event": "load_entity_records", "drug_ids": len(drug_ids), "protein_ids": len(protein_ids), "source": args.entity_source}, ensure_ascii=False), flush=True)
    if args.entity_source == "jsonl":
        records = load_records_from_jsonl(entity_jsonl, {"drug": drug_ids, "protein": protein_ids})
        drug_records = records["drug"]
        protein_records = records["protein"]
    else:
        drug_records = load_records(db_path, "drug", drug_ids)
        protein_records = load_records(db_path, "protein", protein_ids)
    drug_cache = {k: drug_features(v) for k, v in drug_records.items()}
    protein_cache = {k: protein_features(v) for k, v in protein_records.items()}
    print(json.dumps({"event": "build_stats"}, ensure_ascii=False), flush=True)
    stats = build_stats(train_paths, args.max_train_rows)
    print(json.dumps({"event": "materialize_train", "stats_rows": stats["rows"], "drug_cache": len(drug_cache), "protein_cache": len(protein_cache)}, ensure_ascii=False), flush=True)
    x_train, y_train_dti, y_train_aff = materialize(train_paths, stats, drug_cache, protein_cache, args.max_train_rows)
    print(json.dumps({"event": "materialize_valid"}, ensure_ascii=False), flush=True)
    x_valid, y_valid_dti, y_valid_aff = materialize([valid_path], stats, drug_cache, protein_cache)
    print(json.dumps({"event": "materialize_csar"}, ensure_ascii=False), flush=True)
    x_csar, _, y_csar_aff = materialize([csar_path], stats, drug_cache, protein_cache)

    clf = lgb.LGBMClassifier(
        n_estimators=5000,
        learning_rate=0.015,
        num_leaves=256,
        min_child_samples=20,
        subsample=0.9,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        objective="binary",
        n_jobs=-1,
        random_state=20260611,
    )
    print(json.dumps({"event": "fit_dti"}, ensure_ascii=False), flush=True)
    clf.fit(
        x_train,
        y_train_dti,
        eval_set=[(x_valid, y_valid_dti)],
        eval_metric=["auc", "average_precision"],
        callbacks=[lgb.log_evaluation(50), lgb.early_stopping(300)],
    )
    p_valid = clf.predict_proba(x_valid)[:, 1]

    pos_train = y_train_aff > 0
    pos_valid = y_valid_aff > 0
    pos_csar = y_csar_aff > 0
    reg = lgb.LGBMRegressor(
        n_estimators=5000,
        learning_rate=0.015,
        num_leaves=192,
        min_child_samples=15,
        subsample=0.9,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        objective="regression",
        n_jobs=-1,
        random_state=20260612,
    )
    print(json.dumps({"event": "fit_dta"}, ensure_ascii=False), flush=True)
    reg.fit(
        x_train[pos_train],
        y_train_aff[pos_train],
        eval_set=[(x_valid[pos_valid], y_valid_aff[pos_valid])],
        eval_metric="rmse",
        callbacks=[lgb.log_evaluation(50), lgb.early_stopping(300)],
    )
    pv = reg.predict(x_valid[pos_valid])
    pc = reg.predict(x_csar[pos_csar])
    metrics = {
        "train_rows": int(len(y_train_dti)),
        "valid_rows": int(len(y_valid_dti)),
        "csar_rows": int(len(y_csar_aff)),
        "entity_cache": {
            "drug_ids_requested": len(drug_ids),
            "protein_ids_requested": len(protein_ids),
            "drug_records_loaded": len(drug_cache),
            "protein_records_loaded": len(protein_cache),
        },
        "dti": {
            "auroc": float(roc_auc_score(y_valid_dti, p_valid)),
            "auprc": float(average_precision_score(y_valid_dti, p_valid)),
            "best_iteration": int(clf.best_iteration_ or clf.n_estimators),
        },
        "dta": {
            "valid_rmse_pos": float(math.sqrt(mean_squared_error(y_valid_aff[pos_valid], pv))),
            "valid_mae_pos": float(mean_absolute_error(y_valid_aff[pos_valid], pv)),
            "csar_rmse": float(math.sqrt(mean_squared_error(y_csar_aff[pos_csar], pc))),
            "csar_mae": float(mean_absolute_error(y_csar_aff[pos_csar], pc)),
            "best_iteration": int(reg.best_iteration_ or reg.n_estimators),
        },
    }
    np.savez_compressed(
        out_dir / "predictions.npz",
        valid_dti=y_valid_dti,
        valid_dti_pred=p_valid,
        valid_aff=y_valid_aff[pos_valid],
        valid_aff_pred=pv,
        csar_aff=y_csar_aff[pos_csar],
        csar_aff_pred=pc,
    )
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
