#!/usr/bin/env python3
"""Generate PDBbind/CSAR pocket render assets for structure experiments."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from rdkit import Chem
except Exception:  # pragma: no cover
    Chem = None


ROOT = Path(__file__).resolve().parents[1]


def parse_pdb_coords(path: Path, ca_only: bool = False, limit: int | None = None) -> np.ndarray:
    coords: list[list[float]] = []
    if not path.exists():
        return np.zeros((0, 3), dtype=float)
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            if ca_only and line[12:16].strip() != "CA":
                continue
            try:
                coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            except ValueError:
                continue
            if limit and len(coords) >= limit:
                break
    return np.asarray(coords, dtype=float)


def ligand_coords(path: Path) -> tuple[np.ndarray, list[tuple[int, int]]]:
    if Chem is None or not path.exists():
        return np.zeros((0, 3), dtype=float), []
    mol = None
    if path.suffix.lower() == ".sdf":
        suppl = Chem.SDMolSupplier(str(path), removeHs=False)
        mol = suppl[0] if suppl and len(suppl) else None
    elif path.suffix.lower() == ".mol2":
        mol = Chem.MolFromMol2File(str(path), removeHs=False)
    if mol is None or mol.GetNumConformers() == 0:
        return np.zeros((0, 3), dtype=float), []
    conf = mol.GetConformer()
    coords = []
    for i in range(mol.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        coords.append([p.x, p.y, p.z])
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    return np.asarray(coords, dtype=float), bonds


def write_pml(case: dict[str, Any], pml_path: Path, png_path: Path) -> None:
    protein = Path(case["protein_pdb"])
    pocket = Path(case["pocket_pdb"])
    ligand = Path(case["ligand_file"])
    body = f"""
reinitialize
set ray_opaque_background, off
set antialias, 2
set orthoscopic, on
bg_color white
load {protein}, protein
load {pocket}, pocket
load {ligand}, ligand
hide everything
show cartoon, protein
color gray80, protein
show surface, pocket
set transparency, 0.42, pocket
color marine, pocket
show sticks, ligand
color orange, ligand
select near_pocket, byres protein within 6 of ligand
show sticks, near_pocket
color tv_red, near_pocket
zoom ligand or pocket, 8
ray 1800, 1350
png {png_path}, dpi=300
quit
""".strip()
    pml_path.parent.mkdir(parents=True, exist_ok=True)
    pml_path.write_text(body + "\n", encoding="utf-8")


def fallback_render(case: dict[str, Any], png_path: Path) -> str:
    protein_ca = parse_pdb_coords(Path(case["protein_pdb"]), ca_only=True, limit=3500)
    pocket = parse_pdb_coords(Path(case["pocket_pdb"]), ca_only=False, limit=8000)
    lig, bonds = ligand_coords(Path(case["ligand_file"]))
    fig = plt.figure(figsize=(7.4, 5.8), dpi=220)
    ax = fig.add_subplot(111, projection="3d")
    if len(protein_ca):
        ax.scatter(protein_ca[:, 0], protein_ca[:, 1], protein_ca[:, 2], s=2, c="#b8b8b8", alpha=0.18, depthshade=False)
    if len(pocket):
        ax.scatter(pocket[:, 0], pocket[:, 1], pocket[:, 2], s=8, c="#4c78a8", alpha=0.24, depthshade=False)
    if len(lig):
        ax.scatter(lig[:, 0], lig[:, 1], lig[:, 2], s=34, c="#f58518", alpha=0.95, depthshade=True)
        for i, j in bonds:
            if i < len(lig) and j < len(lig):
                ax.plot([lig[i, 0], lig[j, 0]], [lig[i, 1], lig[j, 1]], [lig[i, 2], lig[j, 2]], color="#78350f", lw=1.0, alpha=0.85)
        center = lig.mean(axis=0)
    elif len(pocket):
        center = pocket.mean(axis=0)
    else:
        center = protein_ca.mean(axis=0) if len(protein_ca) else np.zeros(3)
    span = 18.0
    ax.set_xlim(center[0] - span, center[0] + span)
    ax.set_ylim(center[1] - span, center[1] + span)
    ax.set_zlim(center[2] - span, center[2] + span)
    ax.view_init(elev=23, azim=38)
    ax.set_axis_off()
    ax.set_title(f"{case['pdb_id'].upper()} pocket render: ligand pose and pocket atoms", fontsize=10)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0)
    fig.savefig(png_path, transparent=False)
    plt.close(fig)
    return "fallback_matplotlib_3d"


def try_pymol(pml_path: Path) -> str:
    pymol = shutil.which("pymol")
    if not pymol:
        return "pymol_not_available"
    try:
        proc = subprocess.run([pymol, "-cq", str(pml_path)], cwd=str(pml_path.parent), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
    except Exception as exc:
        return f"pymol_error:{type(exc).__name__}"
    return "pymol_ok" if proc.returncode == 0 else f"pymol_failed:{proc.returncode}"


def build_panel(image_paths: list[Path], output: Path) -> None:
    if not image_paths:
        return
    imgs = [plt.imread(str(p)) for p in image_paths if p.exists()]
    if not imgs:
        return
    fig, axes = plt.subplots(1, len(imgs), figsize=(6.2 * len(imgs), 5.0), dpi=180)
    if len(imgs) == 1:
        axes = [axes]
    for ax, img, path in zip(axes, imgs, image_paths):
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(path.stem.replace("_", " "), fontsize=9)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--complex-table", default="data/03_processed/pdbbind_clean_complexes.csv")
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--output-dir", default="experiments/08_3d_pocket_structure")
    args = ap.parse_args()

    table = pd.read_csv(args.complex_table)
    table = table[(table["has_protein"] == 1) & (table["has_pocket"] == 1) & (table["has_ligand"] == 1)].copy()
    table = table.sort_values(["resolution", "pAffinity"], ascending=[True, False]).head(args.limit)
    out = ROOT / args.output_dir
    pymol_dir = out / "pymol"
    fig_dir = out / "figures"
    table_dir = out / "tables"
    rows = []
    images = []
    for rec in table.to_dict("records"):
        pdb_id = str(rec["pdb_id"]).lower()
        ligand_file = rec.get("ligand_sdf") if Path(str(rec.get("ligand_sdf"))).exists() else rec.get("ligand_mol2")
        case = {
            "pdb_id": pdb_id,
            "protein_pdb": str(rec["protein_pdb"]),
            "pocket_pdb": str(rec["pocket_pdb"]),
            "ligand_file": str(ligand_file),
            "pAffinity": rec.get("pAffinity", ""),
            "resolution": rec.get("resolution", ""),
        }
        pml = pymol_dir / f"{pdb_id}_community_pocket.pml"
        png = fig_dir / f"{pdb_id}_pocket_render.png"
        write_pml(case, pml, png)
        status = try_pymol(pml)
        if not png.exists() or png.stat().st_size == 0:
            fallback_status = fallback_render(case, png)
        else:
            fallback_status = ""
        rows.append({**case, "pml": str(pml.relative_to(ROOT)), "png": str(png.relative_to(ROOT)), "pymol_status": status, "fallback_status": fallback_status})
        images.append(png)
    table_dir.mkdir(parents=True, exist_ok=True)
    with (table_dir / "pocket_render_cases.csv").open("w", encoding="utf-8", newline="") as fh:
        fieldnames = ["pdb_id", "pAffinity", "resolution", "protein_pdb", "pocket_pdb", "ligand_file", "pml", "png", "pymol_status", "fallback_status"]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    build_panel(images, fig_dir / "pocket_render_panel.png")
    if images:
        for target in [
            ROOT / "experiments/02_multiscale_community_atlas/figures/pocket_overlay_representative.png",
            ROOT / "experiments/10_disease_case_study/figures/pocket_case_render.png",
        ]:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(images[0], target)
    (out / "outputs/pocket_render_status.json").parent.mkdir(parents=True, exist_ok=True)
    (out / "outputs/pocket_render_status.json").write_text(json.dumps({"cases": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"cases": len(rows), "outputs": [str(p) for p in images]}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
