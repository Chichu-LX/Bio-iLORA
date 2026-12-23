"""Extract frozen ESM-2 embeddings for PDBbind/CSAR protein structures."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEC": "U", "PYL": "O",
}


def pdb_ca_sequence(path: Path, max_len: int) -> str:
    residues: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    try:
        with open(path, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if not line.startswith("ATOM"):
                    continue
                if line[12:16].strip() != "CA":
                    continue
                resn = line[17:20].strip().upper()
                key = (line[21:22], line[22:26].strip(), line[26:27].strip())
                if key in seen or resn not in AA3_TO_1:
                    continue
                seen.add(key)
                residues.append((key[0], key[1], AA3_TO_1[resn]))
    except FileNotFoundError:
        return ""
    seq = "".join(x[2] for x in residues)
    return seq[:max_len]


def collect_pdb_paths(project: Path, max_len: int) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    csv_path = project / "data/03_processed/pdbbind_clean_complexes.csv"
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            pdb = str(row.get("pdb_id") or "").lower()
            protein = Path(row.get("protein_pdb") or "")
            if pdb and protein.exists() and pdb_ca_sequence(protein, max_len):
                paths[pdb] = protein

    csar = project / "data/06_external/step7/csar_nrc_hiq_dta_test.jsonl.gz"
    rcsb = project / "data/06_external/rcsb_pdb"
    with gzip.open(csar, "rt", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            m = re.search(r"csar_nrc_hiq:([^:]+):", row.get("unified_pair_id", ""))
            if not m:
                continue
            pdb = m.group(1).lower()
            protein = rcsb / f"{pdb}.pdb"
            if protein.exists() and pdb_ca_sequence(protein, max_len):
                paths[pdb] = protein
    return paths


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--model-dir", default="model-assets/huggingface/facebook__esm2_t36_3B_UR50D")
    parser.add_argument("--output", default="data/04_features/embeddings/pdb_esm2_3b_meanpool.npz")
    parser.add_argument("--summary", default="data/04_features/embeddings/pdb_esm2_3b_meanpool.summary.json")
    parser.add_argument("--max-len", type=int, default=1022)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    project = Path(args.project_dir)
    out = project / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    pdb_paths = collect_pdb_paths(project, args.max_len)
    pdb_ids = sorted(pdb_paths)
    if args.limit:
        pdb_ids = pdb_ids[: args.limit]

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if args.dtype == "float16" and device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(project / args.model_dir, local_files_only=True)
    model = AutoModel.from_pretrained(project / args.model_dir, local_files_only=True, torch_dtype=dtype)
    model.to(device)
    model.eval()

    keys: list[str] = []
    vecs: list[np.ndarray] = []
    skipped = 0
    for i, pdb in enumerate(pdb_ids, 1):
        seq = pdb_ca_sequence(pdb_paths[pdb], args.max_len)
        if not seq:
            skipped += 1
            continue
        batch = tokenizer(seq, return_tensors="pt", truncation=True, max_length=args.max_len + 2)
        batch = {k: v.to(device) for k, v in batch.items()}
        hidden = model(**batch).last_hidden_state[0]
        mask = batch["attention_mask"][0].bool()
        if hidden.shape[0] > 2:
            mask[0] = False
            mask[-1] = False
        emb = hidden[mask].float().mean(dim=0).cpu().numpy().astype(np.float32)
        keys.append(pdb)
        vecs.append(emb)
        if i % 100 == 0:
            print(json.dumps({"event": "embedded", "n": i, "kept": len(keys)}), flush=True)

    np.savez_compressed(out, keys=np.asarray(keys), embeddings=np.vstack(vecs).astype(np.float32))
    summary = {
        "pdb_paths": len(pdb_paths),
        "embedded": len(keys),
        "skipped": skipped,
        "embedding_dim": int(vecs[0].shape[0]) if vecs else 0,
        "max_len": args.max_len,
        "model_dir": args.model_dir,
    }
    (project / args.summary).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
