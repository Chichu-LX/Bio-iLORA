#!/usr/bin/env python3
"""Supplement missing-experiment audit, paired significance, and RCSB figures.

This script only uses small local prediction CSVs and small RCSB PDB files.
It does not download training datasets or foundation-model weights.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 - registers matplotlib 3D projection
import numpy as np
import pandas as pd
import requests
from Bio.PDB import PDBParser
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[3]
EXP12 = ROOT / "experiments" / "12_missing_experiment_supplement"
EXP08 = ROOT / "experiments" / "08_3d_pocket_structure"
TABLE_DIR = EXP12 / "tables"
FIG_DIR = EXP12 / "figures"
OUT_DIR = EXP12 / "outputs"
RCSB_DIR = EXP08 / "rcsb_local"
PDB_DIR = RCSB_DIR / "pdb"
RENDER_DIR = RCSB_DIR / "renders"

BIO_PRED = ROOT / "results/llm_bio_lora_control/llama_7b_v2_bio_lora/predictions_valid.csv"
BASE_PRED = ROOT / "results/llm_bio_lora_control/llama_7b_v2_unfinetuned_lora/predictions_valid.csv"
BIO_METRICS = ROOT / "results/llm_bio_lora_control/llama_7b_v2_bio_lora/metrics.json"
BASE_METRICS = ROOT / "results/llm_bio_lora_control/llama_7b_v2_unfinetuned_lora/metrics.json"

PDB_CASES = [
    {
        "pdb_id": "2wfj",
        "pa": 7.15,
        "resolution": 0.75,
        "caption": "human cyclophilin G PPIase domain with cyclosporin A",
    },
    {
        "pdb_id": "2f01",
        "pa": 13.00,
        "resolution": 0.85,
        "caption": "high-affinity kinase/ligand structure case",
    },
    {
        "pdb_id": "2h5d",
        "pa": 8.19,
        "resolution": 0.90,
        "caption": "structure case used for pocket/community visual validation",
    },
]

WATER_OR_BUFFER = {
    "HOH",
    "WAT",
    "DOD",
    "SO4",
    "PO4",
    "CL",
    "NA",
    "K",
    "MG",
    "ZN",
    "CA",
    "MN",
    "GOL",
    "EDO",
    "PEG",
    "ACT",
    "ACE",
    "FMT",
    "TRS",
    "MES",
    "HEP",
}

AA3 = {
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
}

ELEMENT_COLORS = {
    "C": "#303030",
    "N": "#3566B8",
    "O": "#D44A4A",
    "S": "#C6A100",
    "P": "#D8892B",
    "F": "#5FBF5F",
    "CL": "#2EA043",
    "BR": "#8B4A2B",
    "I": "#6B3FA0",
}


def ensure_dirs() -> None:
    for directory in [TABLE_DIR, FIG_DIR, OUT_DIR, PDB_DIR, RENDER_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def safe_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or np.std(y_true) == 0 or np.std(y_pred) == 0:
        return float("nan")
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def compute_metrics(frame: pd.DataFrame) -> dict[str, float]:
    classified = frame.loc[frame["dti_weight"] > 0] if "dti_weight" in frame else frame
    y = classified["dti_label"].to_numpy(dtype=float)
    p = classified["dti_prob"].to_numpy(dtype=float)
    measured = frame.loc[frame["dta_weight"] > 0] if "dta_weight" in frame else frame
    affinity_y = measured["affinity_label"].to_numpy(dtype=float)
    affinity_p = measured["affinity_pred"].to_numpy(dtype=float)
    pred_label = (p >= 0.5).astype(int)

    out = {
        "auroc": float("nan"),
        "auprc": float("nan"),
        "f1": float(f1_score(y, pred_label, zero_division=0)) if len(y) else float("nan"),
        "rmse": float(math.sqrt(mean_squared_error(affinity_y, affinity_p))) if len(measured) else float("nan"),
        "mae": float(mean_absolute_error(affinity_y, affinity_p)) if len(measured) else float("nan"),
        "pearson": safe_pearson(affinity_y, affinity_p),
    }
    if len(np.unique(y)) == 2:
        out["auroc"] = float(roc_auc_score(y, p))
        out["auprc"] = float(average_precision_score(y, p))
    return out


def load_official_best_metrics() -> pd.DataFrame:
    rows = []
    for model_name, path in [("Bio-LoRA v2", BIO_METRICS), ("Unfinetuned LoRA v2", BASE_METRICS)]:
        payload = json.loads(path.read_text(encoding="utf-8"))
        best = payload["best"]
        metadata = payload.get("metadata", {})
        rows.append(
            {
                "model": model_name,
                "metric_source": "official_best_from_metrics_json",
                "step": best.get("step"),
                "trainable_parameters": metadata.get("trainable_parameters"),
                "adapter_modules": metadata.get("adapter_modules"),
                "auroc": best.get("auroc"),
                "auprc": best.get("auprc"),
                "f1": best.get("f1"),
                "rmse": best.get("rmse"),
                "mae": best.get("mae"),
                "pearson": best.get("pearson"),
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(TABLE_DIR / "llama_bio_lora_official_best_metrics.csv", index=False)
    return frame


def align_predictions(bio: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    keys = ["pair_id", "source"]
    if ("dti_weight" in bio) != ("dti_weight" in base):
        raise ValueError("inconsistent DTI mask schema")
    if ("dta_weight" in bio) != ("dta_weight" in base):
        raise ValueError("cannot mix legacy and measured-only prediction files")
    for frame in (bio, base):
        if frame.empty or frame[keys].isna().any().any():
            raise ValueError("missing prediction keys")
        if "dti_weight" in frame:
            if not frame["dti_weight"].isin([0, 1]).all():
                raise ValueError("invalid DTI weight")
            known = frame.loc[frame["dti_weight"] == 1]
        else:
            known = frame
        if not known["dti_label"].isin([0, 1]).all() or not frame["dti_prob"].between(0, 1).all():
            raise ValueError("invalid binary labels or probabilities")
    merged = bio.merge(base, on=keys, suffixes=("_bio", "_base"), validate="one_to_one")
    if len(merged) != len(bio) or len(merged) != len(base):
        raise ValueError("prediction key sets differ")
    if not (merged["dti_label_bio"] == merged["dti_label_base"]).all():
        raise ValueError("DTI labels differ")
    if "dti_weight" in bio and not (merged["dti_weight_bio"] == merged["dti_weight_base"]).all():
        raise ValueError("inconsistent DTI masks")
    if "dta_weight" in bio:
        weights = merged[["dta_weight_bio", "dta_weight_base"]].to_numpy(dtype=float)
        if not np.isfinite(weights).all() or (weights < 0).any() or not np.array_equal(weights[:, 0], weights[:, 1]):
            raise ValueError("invalid or inconsistent DTA weights")
        merged["measured"] = weights[:, 0] > 0
    else:
        merged["measured"] = True  # Historical exports lack an explicit mask.
    measured = merged.loc[merged["measured"]]
    values = measured[["affinity_label_bio", "affinity_label_base", "affinity_pred_bio", "affinity_pred_base"]]
    if not np.isfinite(values.to_numpy(dtype=float)).all() or not (values.iloc[:, 0] == values.iloc[:, 1]).all():
        raise ValueError("non-finite values or inconsistent measured DTA labels")
    return merged


def paired_bootstrap(n_boot: int = 1000, seed: int = 20260620) -> dict[str, pd.DataFrame]:
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    keys = {"pair_id": str, "source": str}
    bio = pd.read_csv(BIO_PRED, dtype=keys)
    base = pd.read_csv(BASE_PRED, dtype=keys)
    merged = align_predictions(bio, base)
    checks = {
        "bio_rows": len(bio), "base_rows": len(base), "paired_rows": len(merged),
        "label_mismatch_count": 0, "dta_rows": int(merged["measured"].sum()),
        "dta_scope": "measured" if "dta_weight" in bio else "legacy_all",
        "seed": seed, "requested_resamples": n_boot,
    }
    with (OUT_DIR / "paired_prediction_integrity.json").open("w", encoding="utf-8") as handle:
        json.dump(checks, handle, indent=2, ensure_ascii=False)

    def predictions(side: str) -> pd.DataFrame:
        fields = ["dti_label", "dti_prob", "affinity_label", "affinity_pred"]
        frame = pd.DataFrame({field: merged[f"{field}_{side}"] for field in fields})
        frame["dta_weight"] = merged["measured"]
        if "dti_weight_bio" in merged:
            frame["dti_weight"] = merged["dti_weight_bio"]
        return frame

    bio_frame = predictions("bio")
    base_frame = predictions("base")
    point_rows = []
    for model_name, frame in [("Bio-LoRA v2", bio_frame), ("Unfinetuned LoRA v2", base_frame)]:
        metrics = compute_metrics(frame)
        point_rows.append({"model": model_name, **metrics})
    point_df = pd.DataFrame(point_rows)
    point_df.insert(1, "metric_source", "saved_final_prediction_csv")
    point_df.to_csv(TABLE_DIR / "llama_bio_lora_point_metrics.csv", index=False)

    rng = np.random.default_rng(seed)
    n = len(merged)
    delta_rows = []
    distributions: dict[str, list[float]] = {
        "auroc": [],
        "auprc": [],
        "f1": [],
        "rmse_improvement": [],
        "mae_improvement": [],
        "pearson": [],
    }
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        bio_m = compute_metrics(bio_frame.iloc[idx])
        base_m = compute_metrics(base_frame.iloc[idx])
        distributions["auroc"].append(bio_m["auroc"] - base_m["auroc"])
        distributions["auprc"].append(bio_m["auprc"] - base_m["auprc"])
        distributions["f1"].append(bio_m["f1"] - base_m["f1"])
        distributions["rmse_improvement"].append(base_m["rmse"] - bio_m["rmse"])
        distributions["mae_improvement"].append(base_m["mae"] - bio_m["mae"])
        distributions["pearson"].append(bio_m["pearson"] - base_m["pearson"])

    metric_labels = {
        "auroc": "AUROC delta",
        "auprc": "AUPRC delta",
        "f1": "F1 delta",
        "rmse_improvement": "RMSE reduction",
        "mae_improvement": "MAE reduction",
        "pearson": "Pearson delta",
    }
    for metric, values in distributions.items():
        arr = np.asarray(values, dtype=float)
        arr = arr[np.isfinite(arr)]
        point_delta = (
            point_df.loc[point_df["model"] == "Bio-LoRA v2", metric.replace("_improvement", "")].iloc[0]
            - point_df.loc[point_df["model"] == "Unfinetuned LoRA v2", metric.replace("_improvement", "")].iloc[0]
            if metric not in {"rmse_improvement", "mae_improvement"}
            else point_df.loc[point_df["model"] == "Unfinetuned LoRA v2", metric.split("_")[0]].iloc[0]
            - point_df.loc[point_df["model"] == "Bio-LoRA v2", metric.split("_")[0]].iloc[0]
        )
        delta_rows.append(
            {
                "metric": metric,
                "label": metric_labels[metric],
                "point_delta": float(point_delta),
                "ci95_low": float(np.quantile(arr, 0.025)) if len(arr) else None,
                "ci95_high": float(np.quantile(arr, 0.975)) if len(arr) else None,
                "bootstrap_fraction_le_zero": float((arr <= 0).mean()) if len(arr) else None,
                "bootstrap_n": int(len(arr)),
            }
        )

    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(TABLE_DIR / "llama_bio_lora_bootstrap_ci.csv", index=False)

    dist_df = pd.DataFrame(distributions)
    dist_df.to_csv(TABLE_DIR / "llama_bio_lora_bootstrap_distributions.csv", index=False)

    plot_bootstrap(delta_df, dist_df)
    if checks["dta_rows"]:
        plot_prediction_error_landscape(merged.loc[merged["measured"]])
    official = load_official_best_metrics()
    return {"point": point_df, "official": official, "delta": delta_df, "dist": dist_df}


def plot_bootstrap(delta_df: pd.DataFrame, dist_df: pd.DataFrame) -> None:
    ordered = ["auroc", "auprc", "f1", "rmse_improvement", "mae_improvement", "pearson"]
    ordered = [m for m in ordered if dist_df[m].notna().any()]
    labels = [delta_df.loc[delta_df["metric"] == m, "label"].iloc[0] for m in ordered]
    data = [dist_df[m].dropna().to_numpy(dtype=float) for m in ordered]

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    parts = ax.violinplot(data, vert=False, showmeans=False, showmedians=False, widths=0.82)
    for i, body in enumerate(parts["bodies"]):
        body.set_facecolor("#5B7DB1" if i < 3 else "#64A27B")
        body.set_edgecolor("#1D2638")
        body.set_alpha(0.58)
    for pos, metric in enumerate(ordered, start=1):
        row = delta_df[delta_df["metric"] == metric].iloc[0]
        ax.plot([row["ci95_low"], row["ci95_high"]], [pos, pos], color="#111827", lw=2.2)
        ax.scatter(row["point_delta"], pos, s=58, color="#D64A3A", edgecolor="white", zorder=4)
    ax.axvline(0, color="#6B7280", lw=1.2, ls="--")
    ax.set_yticks(range(1, len(labels) + 1))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Paired bootstrap effect size; positive favors Bio-LoRA v2")
    ax.set_title("Paired differences against unfinetuned LoRA", pad=12)
    ax.grid(axis="x", alpha=0.24)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "llama_bio_lora_bootstrap_violin.png", dpi=300)
    fig.savefig(FIG_DIR / "llama_bio_lora_bootstrap_violin.svg")
    plt.close(fig)


def plot_prediction_error_landscape(merged: pd.DataFrame) -> None:
    affinity = merged["affinity_label_bio"].to_numpy(dtype=float)
    bio_abs = np.abs(merged["affinity_pred_bio"].to_numpy(dtype=float) - affinity)
    base_abs = np.abs(merged["affinity_pred_base"].to_numpy(dtype=float) - affinity)
    improvement = base_abs - bio_abs

    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    hb = ax.hexbin(
        affinity,
        improvement,
        gridsize=46,
        cmap="mako" if "mako" in plt.colormaps() else "viridis",
        mincnt=1,
        linewidths=0,
    )
    ax.axhline(0, color="#F7F7F7", lw=1.1, ls="--")
    ax.set_xlabel("Affinity label")
    ax.set_ylabel("Absolute-error reduction vs unfinetuned LoRA")
    ax.set_title("Paired DTA error differences")
    cbar = fig.colorbar(hb, ax=ax)
    cbar.set_label("Pair count")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "llama_bio_lora_error_reduction_hexbin.png", dpi=300)
    fig.savefig(FIG_DIR / "llama_bio_lora_error_reduction_hexbin.svg")
    plt.close(fig)


def download_pdb(pdb_id: str) -> Path:
    pdb_id = pdb_id.lower()
    out = PDB_DIR / f"{pdb_id}.pdb"
    if out.exists() and out.stat().st_size > 1024:
        return out
    url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
    response = requests.get(url, timeout=45)
    response.raise_for_status()
    out.write_text(response.text, encoding="utf-8")
    return out


@dataclass
class StructureCase:
    pdb_id: str
    pdb_path: Path
    protein_ca: np.ndarray
    protein_chain: list[str]
    pocket_ca: np.ndarray
    ligand_atoms: np.ndarray
    ligand_elements: list[str]
    ligand_names: list[str]
    ligand_residues: list[str]
    pocket_residue_count: int
    protein_ca_count: int
    ligand_atom_count: int


def parse_structure_case(pdb_id: str, pdb_path: Path) -> StructureCase:
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure(pdb_id, str(pdb_path))
    model = next(structure.get_models())

    ca_coords: list[np.ndarray] = []
    ca_chains: list[str] = []
    ca_residue_keys: list[tuple[str, int, str]] = []
    ligand_by_residue: dict[str, list[np.ndarray]] = {}
    ligand_elements_by_residue: dict[str, list[str]] = {}
    ligand_names_by_residue: dict[str, list[str]] = {}

    for chain in model:
        for residue in chain:
            resname = residue.get_resname().strip()
            hetflag = residue.id[0].strip()
            if resname in AA3:
                if "CA" in residue:
                    ca_coords.append(residue["CA"].get_coord().astype(float))
                    ca_chains.append(chain.id)
                    ca_residue_keys.append((chain.id, residue.id[1], resname))
            elif hetflag and resname.upper() not in WATER_OR_BUFFER:
                residue_key = f"{resname}:{chain.id}:{residue.id[1]}"
                for atom in residue:
                    element = (atom.element or atom.get_name()[0]).strip().upper()
                    if element == "H":
                        continue
                    ligand_by_residue.setdefault(residue_key, []).append(atom.get_coord().astype(float))
                    ligand_elements_by_residue.setdefault(residue_key, []).append(element)
                    ligand_names_by_residue.setdefault(residue_key, []).append(atom.get_name().strip())

    if ligand_by_residue:
        selected = sorted(ligand_by_residue, key=lambda key: len(ligand_by_residue[key]), reverse=True)[:3]
    else:
        selected = []

    ligand_atoms = []
    ligand_elements = []
    ligand_names = []
    for key in selected:
        ligand_atoms.extend(ligand_by_residue[key])
        ligand_elements.extend(ligand_elements_by_residue[key])
        ligand_names.extend(ligand_names_by_residue[key])

    protein_ca = np.asarray(ca_coords, dtype=float)
    ligand_arr = np.asarray(ligand_atoms, dtype=float) if ligand_atoms else np.empty((0, 3), dtype=float)

    if len(ligand_arr) and len(protein_ca):
        distances = np.linalg.norm(protein_ca[:, None, :] - ligand_arr[None, :, :], axis=-1)
        pocket_mask = distances.min(axis=1) <= 6.0
        pocket_ca = protein_ca[pocket_mask]
    else:
        pocket_ca = np.empty((0, 3), dtype=float)

    return StructureCase(
        pdb_id=pdb_id.lower(),
        pdb_path=pdb_path,
        protein_ca=protein_ca,
        protein_chain=ca_chains,
        pocket_ca=pocket_ca,
        ligand_atoms=ligand_arr,
        ligand_elements=ligand_elements,
        ligand_names=ligand_names,
        ligand_residues=selected,
        pocket_residue_count=int(len(pocket_ca)),
        protein_ca_count=int(len(protein_ca)),
        ligand_atom_count=int(len(ligand_arr)),
    )


def pca_transform(*arrays: np.ndarray) -> list[np.ndarray]:
    non_empty = [arr for arr in arrays if arr.size]
    if not non_empty:
        return [arr for arr in arrays]
    all_coords = np.vstack(non_empty)
    center = all_coords.mean(axis=0)
    centered = all_coords - center
    try:
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        rotation = vh.T
    except np.linalg.LinAlgError:
        rotation = np.eye(3)
    transformed = []
    for arr in arrays:
        transformed.append((arr - center) @ rotation if arr.size else arr)
    return transformed


def plot_structure_case(ax, case: StructureCase, title_suffix: str = "") -> None:
    protein, pocket, ligand = pca_transform(case.protein_ca, case.pocket_ca, case.ligand_atoms)
    if len(protein):
        chains = np.asarray(case.protein_chain)
        for chain in sorted(set(case.protein_chain)):
            coords = protein[chains == chain]
            if len(coords) >= 2:
                ax.plot(coords[:, 0], coords[:, 1], coords[:, 2], color="#9CA3AF", lw=1.15, alpha=0.56)
        ax.scatter(protein[:, 0], protein[:, 1], protein[:, 2], s=6, color="#D1D5DB", alpha=0.34)
    if len(pocket):
        ax.scatter(
            pocket[:, 0],
            pocket[:, 1],
            pocket[:, 2],
            s=34,
            color="#E11D48",
            alpha=0.82,
            depthshade=False,
            label="Pocket residues",
        )
    if len(ligand):
        for element in sorted(set(case.ligand_elements)):
            mask = np.asarray(case.ligand_elements) == element
            color = ELEMENT_COLORS.get(element, "#6D28D9")
            ax.scatter(
                ligand[mask, 0],
                ligand[mask, 1],
                ligand[mask, 2],
                s=56,
                color=color,
                edgecolor="white",
                linewidth=0.45,
                depthshade=False,
                label=f"Ligand {element}",
            )
    ax.set_title(f"{case.pdb_id.upper()}{title_suffix}", pad=3)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_zlabel("")
    ax.view_init(elev=18, azim=42)
    if hasattr(ax, "set_box_aspect"):
        ax.set_box_aspect([1, 1, 0.72])
    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        axis.pane.set_edgecolor("#F3F4F6")
        axis.pane.set_alpha(0.04)


def make_rcsb_structure_figures() -> pd.DataFrame:
    rows = []
    cases: list[StructureCase] = []
    for item in PDB_CASES:
        pdb_id = item["pdb_id"]
        try:
            path = download_pdb(pdb_id)
            case = parse_structure_case(pdb_id, path)
            cases.append(case)
            fig = plt.figure(figsize=(6.2, 5.3))
            ax = fig.add_subplot(111, projection="3d")
            plot_structure_case(ax, case)
            fig.suptitle(
                f"RCSB-derived protein-ligand pocket render: {pdb_id.upper()}",
                fontsize=12,
                y=0.98,
            )
            fig.tight_layout()
            single_path = RENDER_DIR / f"{pdb_id}_rcsb_local_pocket_render.png"
            fig.savefig(single_path, dpi=300)
            plt.close(fig)

            rows.append(
                {
                    "pdb_id": pdb_id,
                    "pdb_file": str(path.relative_to(ROOT)),
                    "rcsb_structure_url": f"https://www.rcsb.org/structure/{pdb_id.upper()}",
                    "rcsb_3d_view_url": f"https://www.rcsb.org/3d-view/{pdb_id.upper()}",
                    "local_render": str(single_path.relative_to(ROOT)),
                    "protein_ca_count": case.protein_ca_count,
                    "ligand_atom_count": case.ligand_atom_count,
                    "ligand_residues": ";".join(case.ligand_residues),
                    "pocket_residue_count_6A": case.pocket_residue_count,
                    "pAffinity": item["pa"],
                    "resolution": item["resolution"],
                    "caption": item["caption"],
                }
            )
        except Exception as exc:  # pragma: no cover - output is the audit artifact
            rows.append(
                {
                    "pdb_id": pdb_id,
                    "pdb_file": "",
                    "rcsb_structure_url": f"https://www.rcsb.org/structure/{pdb_id.upper()}",
                    "rcsb_3d_view_url": f"https://www.rcsb.org/3d-view/{pdb_id.upper()}",
                    "local_render": "",
                    "protein_ca_count": 0,
                    "ligand_atom_count": 0,
                    "ligand_residues": "",
                    "pocket_residue_count_6A": 0,
                    "pAffinity": item["pa"],
                    "resolution": item["resolution"],
                    "caption": f"failed: {exc}",
                }
            )

    if cases:
        fig = plt.figure(figsize=(13.2, 4.8))
        for idx, case in enumerate(cases, start=1):
            ax = fig.add_subplot(1, len(cases), idx, projection="3d")
            plot_structure_case(ax, case, title_suffix=" local RCSB PDB")
        fig.suptitle("RCSB-local pocket/community visualization panel", fontsize=14, y=0.98)
        fig.text(
            0.5,
            0.02,
            "Grey: protein CA trace; red: 6 A ligand-proximal pocket residues; colored atoms: dominant non-water ligand/cofactor residues.",
            ha="center",
            fontsize=9,
        )
        fig.tight_layout(rect=[0, 0.04, 1, 0.95])
        fig.savefig(RENDER_DIR / "rcsb_local_pocket_render_panel.png", dpi=300)
        fig.savefig(FIG_DIR / "rcsb_local_pocket_render_panel.png", dpi=300)
        plt.close(fig)

    summary = pd.DataFrame(rows)
    summary.to_csv(TABLE_DIR / "rcsb_local_structure_render_summary.csv", index=False)
    summary.to_csv(EXP08 / "tables" / "rcsb_local_structure_render_summary.csv", index=False)
    return summary


def make_missing_experiment_audit() -> pd.DataFrame:
    rows = [
        {
            "audit_item": "Paired statistical significance for Bio-LoRA vs unfinetuned LoRA",
            "risk_if_missing": "Reviewer can argue the LoRA gain is numerical noise.",
            "status_after_supplement": "completed_in_exp12",
            "evidence": "llama_bio_lora_bootstrap_ci.csv; bootstrap_violin/error_hexbin figures",
            "paper_position": "Use as supplementary significance analysis for Section 13.8/LLM control.",
        },
        {
            "audit_item": "RCSB-traceable structure visualization",
            "risk_if_missing": "Pocket/community figures may look synthetic without structural provenance.",
            "status_after_supplement": "completed_in_exp08_and_exp12",
            "evidence": "RCSB screenshots, downloaded PDB files, rcsb_local_pocket_render_panel.png",
            "paper_position": "Use as structure validation panel; cite RCSB URLs and local PDB files.",
        },
        {
            "audit_item": "Overlap-aware CSAR result separated from cold-start generalization",
            "risk_if_missing": "High CSAR score could be misread as strict cold-start performance.",
            "status_after_supplement": "already_documented",
            "evidence": "Exp08 exact-overlap/overlap-aware/strict structure rows; Exp07 generalization benchmark",
            "paper_position": "Keep in method/results text as protocol boundary.",
        },
        {
            "audit_item": "Community graph ablation for small, macro, membership and cross edges",
            "risk_if_missing": "Core community-design contribution would be under-supported.",
            "status_after_supplement": "already_completed",
            "evidence": "Exp03 graph_ablation.csv and dti_overlap_only_ablation.csv",
            "paper_position": "Main ablation figure or supplementary matrix.",
        },
        {
            "audit_item": "Feature modality landscape and frozen-encoder contribution",
            "risk_if_missing": "Model gain could be attributed only to data leakage or label transfer.",
            "status_after_supplement": "already_completed",
            "evidence": "Exp04 modality_metrics.csv/modality_ablation.csv",
            "paper_position": "Supplementary modality map.",
        },
        {
            "audit_item": "Calibration/selective prediction",
            "risk_if_missing": "High score without uncertainty behavior is less convincing for bioinformatics use.",
            "status_after_supplement": "already_completed",
            "evidence": "Exp09 calibration and selective prediction tables",
            "paper_position": "Supplementary reliability analysis.",
        },
        {
            "audit_item": "Multiple random-seed retraining",
            "risk_if_missing": "Training stochasticity not directly estimated.",
            "status_after_supplement": "not_required_for_current_artifacts",
            "evidence": "Current supplement adds paired bootstrap over predictions; seed retraining would require full reruns.",
            "paper_position": "Optional revision experiment if reviewers require training-level variance.",
        },
        {
            "audit_item": "Docking pose perturbation robustness",
            "risk_if_missing": "3D pose sensitivity remains untested for de novo docking scenarios.",
            "status_after_supplement": "out_of_scope_for_current_dataset",
            "evidence": "No local docking engine or pose ensemble is part of the current artifact; Exp08 covers resolved structures.",
            "paper_position": "Future-work or limitation, not a core missing comparison.",
        },
    ]
    frame = pd.DataFrame(rows)
    frame.to_csv(TABLE_DIR / "missing_experiment_audit.csv", index=False)
    return frame


def markdown_table(frame: pd.DataFrame, columns: Iterable[str], max_rows: int | None = None) -> str:
    subset = frame.loc[:, list(columns)].copy()
    if max_rows is not None:
        subset = subset.head(max_rows)
    headers = list(subset.columns)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for _, row in subset.iterrows():
        values = []
        for col in headers:
            value = row[col]
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value).replace("\n", " "))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_reports(
    official: pd.DataFrame,
    point: pd.DataFrame,
    delta: pd.DataFrame,
    audit: pd.DataFrame,
    rcsb: pd.DataFrame,
) -> None:
    report = f"""# Experiment 12 Report: Missing-Experiment Supplement and RCSB Structure Evidence

## 1. 实验动机

本实验从审稿人视角补齐两类最容易被追问的证据：第一，Bio-LoRA 相比未微调 LoRA 的提升是否具有成对统计稳定性；第二，3D pocket/community 图是否能追溯到真实 RCSB/PDB 结构，而不是只停留在示意图。实验不重训模型，只复用已完成的预测文件和 RCSB 小体量结构文件，因此不会改变前 11 个实验的训练口径。

## 2. 数据集合

- Bio-LoRA v2 预测文件：`results/llm_bio_lora_control/llama_7b_v2_bio_lora/predictions_valid.csv`
- 未微调 LoRA v2 预测文件：`results/llm_bio_lora_control/llama_7b_v2_unfinetuned_lora/predictions_valid.csv`
- RCSB/PDB 结构案例：2WFJ、2F01、2H5D。
- RCSB 页面证据：`experiments/08_3d_pocket_structure/rcsb_local/screenshots/*.png`
- 本地结构重绘：`experiments/08_3d_pocket_structure/rcsb_local/renders/*.png`

## 3. 实验结果

### 3.1 Bio-LoRA 成对显著性

先列出 Exp11 使用的正式 best-step 指标，作为论文主结果口径：

{markdown_table(official, ["model", "step", "trainable_parameters", "adapter_modules", "auroc", "auprc", "f1", "rmse", "mae", "pearson"])}

下表使用最后一步预测进行成对重采样。含权重时只计算有测量的 DTA 样本，旧文件无权重时保留历史全行口径，详见 paired_prediction_integrity.json。

{markdown_table(point, ["model", "metric_source", "auroc", "auprc", "f1", "rmse", "mae", "pearson"])}

{markdown_table(delta, ["label", "point_delta", "ci95_low", "ci95_high", "bootstrap_fraction_le_zero", "bootstrap_n"])}

正差表示 Bio-LoRA v2 更优，误差指标采用对照减去实验组。bootstrap_fraction_le_zero 表示重采样差值不大于零的比例，不能代替跨训练种子的检验。

### 3.2 RCSB 结构来源与本地重绘

{markdown_table(rcsb, ["pdb_id", "protein_ca_count", "ligand_atom_count", "pocket_residue_count_6A", "ligand_residues", "rcsb_3d_view_url"])}

RCSB 网页截图已保存作为来源证据；论文正式图建议采用本地 RCSB PDB 重绘的 `rcsb_local_pocket_render_panel.png`，该图只依赖下载的 PDB 坐标、蛋白 CA trace、非水配体原子和 6 A ligand-proximal pocket residues。

## 4. 解释范围

按上表逐项核对差值和置信区间。结构图只用于展示案例，不能独立证明解释的忠实度。

## 5. 缺失实验审计

{markdown_table(audit, ["audit_item", "status_after_supplement", "evidence"], max_rows=None)}

## 6. 完整性审计

配对数量和监督范围见 outputs/paired_prediction_integrity.json。结构来源请对照 RCSB 记录核验。
"""
    (EXP12 / "EXPERIMENT_REPORT.md").write_text(report, encoding="utf-8")
    (EXP12 / "MISSING_EXPERIMENTS_SUPPLEMENT.md").write_text(report, encoding="utf-8")

    addendum = f"""# Exp08 RCSB Local Rendering Addendum

本补充将 RCSB 网站截图和 RCSB PDB 坐标下载结果加入 Exp08，用于增强结构图可追溯性。

## RCSB 来源

{markdown_table(rcsb, ["pdb_id", "pdb_file", "rcsb_structure_url", "rcsb_3d_view_url", "local_render"])}

## 推荐用图

- RCSB 页面截图：`rcsb_local/screenshots/*_rcsb_3d_view.png`
- RCSB 页面滚动截图：`rcsb_local/scrolled_screenshots/*_rcsb_3d_view_scrolled.png`
- 本地结构重绘主图：`rcsb_local/renders/rcsb_local_pocket_render_panel.png`

说明：当前环境可以访问并截图 RCSB 3D View 页面；由于网页顶部与控件占据空间，论文正式结构图采用 RCSB PDB 坐标在本地重绘，更适合排版且更容易复现。
"""
    (EXP08 / "notes" / "rcsb_local_rendering_addendum.md").write_text(addendum, encoding="utf-8")


def main() -> None:
    ensure_dirs()
    stats = paired_bootstrap()
    audit = make_missing_experiment_audit()
    rcsb = make_rcsb_structure_figures()
    write_reports(stats["official"], stats["point"], stats["delta"], audit, rcsb)

    manifest = {
        "tables": sorted(str(p.relative_to(ROOT)) for p in TABLE_DIR.glob("*.csv")),
        "figures": sorted(str(p.relative_to(ROOT)) for p in FIG_DIR.glob("*")),
        "rcsb_renders": sorted(str(p.relative_to(ROOT)) for p in RENDER_DIR.glob("*")),
        "reports": [
            str((EXP12 / "EXPERIMENT_REPORT.md").relative_to(ROOT)),
            str((EXP12 / "MISSING_EXPERIMENTS_SUPPLEMENT.md").relative_to(ROOT)),
            str((EXP08 / "notes" / "rcsb_local_rendering_addendum.md").relative_to(ROOT)),
        ],
    }
    (OUT_DIR / "supplement_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
