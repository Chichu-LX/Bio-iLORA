"""Summarize all prepared DTI/DTA datasets on the server."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np


def find_project_dir() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "data").exists():
            return parent
    return Path(__file__).resolve().parent


PROJECT_DIR = find_project_dir()
DATA_DIR = PROJECT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "03_processed" / "source"


def _size(path: Path) -> int:
    return path.stat().st_size if path.exists() else 0


def _deepdta_dataset(name: str):
    root = DATA_DIR / "01_raw" / name
    ligands = json.loads((root / "ligands_can.txt").read_text()) if (root / "ligands_can.txt").exists() else {}
    proteins = json.loads((root / "proteins.txt").read_text()) if (root / "proteins.txt").exists() else {}
    y_path = root / "Y"
    if y_path.exists():
        try:
            y = pickle.load(open(y_path, "rb"), encoding="latin1")
        except Exception:
            y = np.loadtxt(y_path, delimiter=",")
        arr = np.asarray(y, dtype=float)
        finite = np.isfinite(arr)
    else:
        arr = np.array([])
        finite = np.array([])
    stats = {
        "drugs": len(ligands),
        "proteins": len(proteins),
        "matrix_shape": list(arr.shape),
        "dta_pairs": int(finite.sum()) if finite.size else 0,
        "affinity": {},
        "files": {p.name: _size(p) for p in sorted(root.glob("*"))},
    }
    if arr.size:
        stats["affinity"] = {
            "min": float(np.nanmin(arr)),
            "max": float(np.nanmax(arr)),
            "mean": float(np.nanmean(arr)),
            "std": float(np.nanstd(arr)),
        }
    if name == "davis" and arr.size:
        stats["dti_thresholds"] = {}
        n = int(finite.sum())
        for thr in [10, 30, 100, 1000]:
            pos = int(np.nansum(arr <= thr))
            stats["dti_thresholds"][f"Kd<={thr}nM"] = {
                "positive": pos,
                "negative": n - pos,
                "positive_rate": pos / n,
            }
    if name == "kiba" and arr.size:
        stats["dti_thresholds"] = {}
        n = int(finite.sum())
        for thr in [12.1, 13, 14]:
            pos = int(np.nansum(arr >= thr))
            stats["dti_thresholds"][f"KIBA>={thr}"] = {
                "positive": pos,
                "negative": n - pos,
                "positive_rate": pos / n,
            }
    return stats


def main():
    bindingdb = json.loads((PROCESSED_DIR / "bindingdb_clean_stats.json").read_text())
    pdbbind = json.loads((PROCESSED_DIR / "pdbbind_clean_stats.json").read_text())

    outputs = {
        "bindingdb_measurements": str(PROCESSED_DIR / "bindingdb_clean_measurements.csv.gz"),
        "bindingdb_pairs": str(PROCESSED_DIR / "bindingdb_pair_level.csv.gz"),
        "pdbbind_complexes": str(PROCESSED_DIR / "pdbbind_clean_complexes.csv"),
        "summary": str(PROCESSED_DIR / "all_dataset_statistics.json"),
    }
    output_sizes = {k: _size(Path(v)) for k, v in outputs.items() if k != "summary"}

    summary = {
        "project_dir": str(PROJECT_DIR),
        "datasets": {
            "davis": _deepdta_dataset("davis"),
            "kiba": _deepdta_dataset("kiba"),
            "bindingdb": {
                "raw_rows": bindingdb["raw_rows"],
                "measurement_rows": bindingdb["measurement_rows"],
                "dta_usable_measurement_rows": bindingdb["dta_usable_measurement_rows"],
                "unique_pairs": bindingdb["unique_pairs"],
                "pair_level_dta_rows": bindingdb["pair_level_dta_rows"],
                "pair_level_dti": {
                    "positive": bindingdb["pair_level_dti_positive"],
                    "negative": bindingdb["pair_level_dti_negative"],
                    "unknown": bindingdb["pair_level_dti_unknown"],
                },
                "measurement_type_counts": bindingdb["measurement_type_counts"],
                "top_organisms": bindingdb["top_organisms"],
                "rules": bindingdb["rules"],
            },
            "pdbbind": {
                "index_entries": pdbbind["index_entries"],
                "complex_rows": pdbbind["complex_rows"],
                "complete_complex_rows": pdbbind["complete_complex_rows"],
                "missing_index_rows": pdbbind["missing_index_rows"],
                "by_set": pdbbind["by_set"],
                "file_availability": pdbbind["file_availability"],
                "pAffinity": pdbbind["pAffinity"],
            },
        },
        "combined": {
            "dta_rows_with_affinity": (
                bindingdb["pair_level_dta_rows"]
                + pdbbind["complete_complex_rows"]
                + _deepdta_dataset("davis")["dta_pairs"]
                + _deepdta_dataset("kiba")["dta_pairs"]
            ),
            "bindingdb_pair_level_dti_labeled": (
                bindingdb["pair_level_dti_positive"] + bindingdb["pair_level_dti_negative"]
            ),
            "bindingdb_pair_level_dti_positive": bindingdb["pair_level_dti_positive"],
            "bindingdb_pair_level_dti_negative": bindingdb["pair_level_dti_negative"],
        },
        "outputs": outputs,
        "output_sizes_bytes": output_sizes,
    }
    out = PROCESSED_DIR / "all_dataset_statistics.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
