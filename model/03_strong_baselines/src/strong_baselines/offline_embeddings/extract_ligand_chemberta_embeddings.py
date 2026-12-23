"""Extract frozen ChemBERTa embeddings for calib/valid ligand SMILES."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def stable_hash(text: str) -> int:
    return int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16)


def split_bucket(drug: str, target: str) -> int:
    return stable_hash(drug + "|" + target) % 10


def collect_drug_ids(project: Path, train_rel: str, valid_rel: str) -> set[str]:
    out: set[str] = set()
    with gzip.open(project / train_rel, "rt", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            drug = str(row.get("drug_id") or "")
            target = str(row.get("target_id") or "")
            if drug and split_bucket(drug, target) >= 8:
                out.add(drug)
    with gzip.open(project / valid_rel, "rt", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            drug = str(row.get("drug_id") or "")
            if drug:
                out.add(drug)
    return out


def load_smiles(project: Path, entity_rel: str, drug_ids: set[str]) -> dict[str, str]:
    smiles: dict[str, str] = {}
    with gzip.open(project / entity_rel, "rt", encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if obj.get("entity_type") != "drug" or obj.get("status") != "ok":
                continue
            drug = str(obj.get("entity_id") or "")
            if drug not in drug_ids:
                continue
            smi = str(obj.get("smiles") or "")
            if smi:
                smiles[drug] = smi
            if len(smiles) >= len(drug_ids):
                break
            if i % 300000 == 0:
                print(json.dumps({"event": "scan_entity", "lines": i, "smiles": len(smiles)}), flush=True)
    return smiles


@torch.inference_mode()
def embed_batch(model, tokenizer, smiles: list[str], device: torch.device, max_len: int) -> np.ndarray:
    batch = tokenizer(smiles, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    batch = {k: v.to(device) for k, v in batch.items()}
    hidden = model(**batch).last_hidden_state
    mask = batch["attention_mask"].unsqueeze(-1).float()
    pooled = (hidden.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
    return pooled.cpu().numpy().astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--model-dir", default="model-assets/huggingface/DeepChem__ChemBERTa-77M-MTR")
    parser.add_argument("--output", default="data/04_features/embeddings/ligand_chemberta_calib_valid_meanpool.npz")
    parser.add_argument("--summary", default="data/04_features/embeddings/ligand_chemberta_calib_valid_meanpool.summary.json")
    parser.add_argument("--train", default="data/05_splits/step7/unified_train.jsonl.gz")
    parser.add_argument("--valid", default="data/05_splits/step7/unified_valid.jsonl.gz")
    parser.add_argument("--entity-jsonl", default="data/03_processed/unified/enhanced_entity_summaries.jsonl.gz")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-len", type=int, default=192)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    args = parser.parse_args()

    project = Path(args.project_dir)
    out = project / args.output
    out.parent.mkdir(parents=True, exist_ok=True)

    drug_ids = collect_drug_ids(project, args.train, args.valid)
    smiles_map = load_smiles(project, args.entity_jsonl, drug_ids)
    keys = sorted(smiles_map)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if args.dtype == "float16" and device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(project / args.model_dir, local_files_only=True)
    model = AutoModel.from_pretrained(project / args.model_dir, local_files_only=True, torch_dtype=dtype)
    model.to(device)
    model.eval()

    chunks: list[np.ndarray] = []
    for start in range(0, len(keys), args.batch_size):
        sub_keys = keys[start : start + args.batch_size]
        arr = embed_batch(model, tokenizer, [smiles_map[k] for k in sub_keys], device, args.max_len)
        chunks.append(arr)
        if start == 0 or (start + len(sub_keys)) % 20000 == 0:
            print(json.dumps({"event": "embedded", "n": start + len(sub_keys), "total": len(keys)}), flush=True)
    emb = np.vstack(chunks).astype(np.float32) if chunks else np.zeros((0, 0), dtype=np.float32)
    np.savez_compressed(out, drug_ids=np.asarray(keys), embeddings=emb)
    summary = {
        "requested_drug_ids": len(drug_ids),
        "smiles_found": len(keys),
        "missing_smiles": len(drug_ids) - len(keys),
        "embedding_dim": int(emb.shape[1]) if emb.size else 0,
        "model_dir": args.model_dir,
        "max_len": args.max_len,
    }
    (project / args.summary).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
