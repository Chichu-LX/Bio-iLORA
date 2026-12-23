"""Extract frozen ESM-2 target embeddings from a local Hugging Face checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def iter_records(path: Path):
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def truncate_sequence(seq: str, max_residues: int) -> str:
    if max_residues <= 0 or len(seq) <= max_residues:
        return seq
    left = max_residues // 2
    right = max_residues - left
    return seq[:left] + seq[-right:]


def mean_pool(outputs, tokens, tokenizer) -> torch.Tensor:
    hidden = outputs.last_hidden_state[0]
    ids = tokens["input_ids"][0]
    mask = tokens["attention_mask"][0].bool()
    special = torch.zeros_like(mask)
    for tok in [tokenizer.cls_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id]:
        if tok is not None:
            special |= ids.eq(tok)
    keep = mask & ~special
    if keep.sum() == 0:
        keep = mask
    return hidden[keep].mean(dim=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--input-jsonl", default="data/04_features/embeddings/target_sequences_for_esm.jsonl")
    parser.add_argument("--model-dir", default="model-assets/huggingface/facebook__esm2_t36_3B_UR50D")
    parser.add_argument("--output-npz", default="data/04_features/embeddings/target_esm2_3b_meanpool.npz")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-residues", type=int, default=768)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--flush-every", type=int, default=100)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("require 0 <= shard-index < num-shards")
    if args.flush_every < 1 or args.limit < 0:
        parser.error("flush-every must be positive and limit nonnegative")

    project = Path(args.project_dir)
    in_path = project / args.input_jsonl
    out_path = project / args.output_npz
    out_path.parent.mkdir(parents=True, exist_ok=True)

    records = [r for i, r in enumerate(iter_records(in_path)) if i % args.num_shards == args.shard_index]
    if args.limit:
        records = records[: args.limit]
    done_ids: list[str] = []
    done_embs: list[np.ndarray] = []
    if out_path.exists():
        with np.load(out_path, allow_pickle=True) as old:
            done_ids = [str(x) for x in old["target_ids"].tolist()]
            previous = old["embeddings"].astype(np.float16, copy=False)
            if previous.ndim != 2 or len(previous) != len(done_ids) or len(set(done_ids)) != len(done_ids):
                raise ValueError(f"invalid ID/embedding alignment in {out_path}")
            if not np.isfinite(previous).all():
                raise ValueError(f"non-finite embeddings in {out_path}")
            done_embs = list(previous)
    done_set = set(done_ids)

    records = [r for r in records if str(r["target_id"]) not in done_set]
    if not records:
        print(json.dumps({"event": "nothing_to_encode", "encoded": len(done_ids)}))
        return
    if len({str(r["target_id"]) for r in records}) != len(records):
        raise ValueError("duplicate target IDs in shard")
    torch_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    tokenizer = AutoTokenizer.from_pretrained(project / args.model_dir, local_files_only=True)
    model = AutoModel.from_pretrained(
        project / args.model_dir,
        torch_dtype=torch_dtype,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    model.to(args.device)
    model.eval()

    total = len(records)
    for idx, rec in enumerate(records, 1):
        tid = str(rec["target_id"])
        if tid in done_set:
            continue
        seq = truncate_sequence(str(rec["sequence"]), args.max_residues)
        try:
            tokens = tokenizer(seq, return_tensors="pt", add_special_tokens=True, truncation=True, max_length=args.max_residues + 2)
            tokens = {k: v.to(args.device) for k, v in tokens.items()}
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch_dtype, enabled=args.device.startswith("cuda") and torch_dtype != torch.float32):
                pooled = mean_pool(model(**tokens), tokens, tokenizer)
            emb = pooled.detach().float().cpu().numpy().astype(np.float16)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            shorter = truncate_sequence(str(rec["sequence"]), max(256, args.max_residues // 2))
            tokens = tokenizer(shorter, return_tensors="pt", add_special_tokens=True, truncation=True, max_length=len(shorter) + 2)
            tokens = {k: v.to(args.device) for k, v in tokens.items()}
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch_dtype, enabled=args.device.startswith("cuda") and torch_dtype != torch.float32):
                pooled = mean_pool(model(**tokens), tokens, tokenizer)
            emb = pooled.detach().float().cpu().numpy().astype(np.float16)
        if not np.isfinite(emb).all():
            raise ValueError(f"non-finite embedding for {tid}")
        done_ids.append(tid)
        done_embs.append(emb)
        done_set.add(tid)
        if len(done_ids) % args.flush_every == 0 or idx == total:
            np.savez_compressed(
                out_path,
                target_ids=np.asarray(done_ids, dtype=str),
                embeddings=np.vstack(done_embs).astype(np.float16),
                model_dir=str(project / args.model_dir),
                max_residues=np.asarray([args.max_residues], dtype=np.int32),
            )
            print(json.dumps({"event": "flush", "encoded": len(done_ids), "total": total, "pct": round(100 * idx / total, 3)}), flush=True)

    report = {
        "input_jsonl": str(in_path),
        "output_npz": str(out_path),
        "encoded_targets": len(done_ids),
        "embedding_dim": int(done_embs[0].shape[0]) if done_embs else 0,
        "max_residues": args.max_residues,
        "dtype": args.dtype,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "expected_minutes_note": "Runtime depends on sequence length and GPU load; resume is supported by reusing the npz.",
    }
    out_path.with_suffix(".summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
