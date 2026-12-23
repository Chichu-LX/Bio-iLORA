"""Download Step 7 model assets to the server project directory.

This script does not train or run the pipeline. It only downloads model
repositories listed in configs/step7_model_assets.json and writes a manifest.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List


def find_project_dir() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "model").exists() and (parent / "data").exists():
            return parent
    return Path.cwd()


def safe_name(repo_id: str) -> str:
    return repo_id.replace("/", "__")


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def load_config(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def ensure_hf() -> None:
    try:
        import huggingface_hub  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            "huggingface_hub is required. Install with: "
            "python -m pip install -U huggingface_hub transformers sentencepiece"
        ) from exc


def selected_models(models: List[Dict], names: str) -> List[Dict]:
    if names in {"all", ""}:
        return models
    wanted = {x.strip() for x in names.split(",") if x.strip()}
    out = [m for m in models if m["key"] in wanted or m["repo_id"] in wanted]
    missing = wanted - {m["key"] for m in out} - {m["repo_id"] for m in out}
    if missing:
        raise ValueError(f"Unknown model keys/repo ids: {sorted(missing)}")
    return out


def repo_file_count(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for p in path.rglob("*") if p.is_file())


def main() -> None:
    project_dir = find_project_dir()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=str(
            project_dir
            / "model"
            / "01_bio_ilora"
            / "configs"
            / "step7_model_assets.json"
        ),
    )
    parser.add_argument("--models", default="all", help="all or comma-separated keys/repo ids")
    parser.add_argument("--asset-root", default="")
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    ensure_hf()
    from huggingface_hub import snapshot_download

    cfg = load_config(Path(args.config))
    hf_root = Path(args.asset_root or cfg.get("huggingface_root", "model-assets/huggingface"))
    if not hf_root.is_absolute():
        hf_root = project_dir / hf_root
    hf_root.mkdir(parents=True, exist_ok=True)

    manifest_path = hf_root.parent / "step7_model_assets_manifest.json"
    model_records: List[Dict] = []
    records = {
        "created_at": now(),
        "project_dir": str(project_dir),
        "huggingface_root": str(hf_root),
        "models": model_records,
    }

    for item in selected_models(cfg["models"], args.models):
        repo_id = item["repo_id"]
        target = hf_root / safe_name(repo_id)
        record = {
            **item,
            "target_dir": str(target),
            "started_at": now(),
        }
        print(f"[download] {item['key']} -> {repo_id}", flush=True)
        print(f"[download] target={target}", flush=True)
        if args.dry_run:
            record.update({"status": "dry_run", "file_count": repo_file_count(target)})
        else:
            try:
                path = snapshot_download(
                    repo_id=repo_id,
                    repo_type=item.get("repo_type", "model"),
                    local_dir=str(target),
                    local_dir_use_symlinks=False,
                    resume_download=args.resume,
                    local_files_only=args.local_files_only,
                )
                record.update({
                    "status": "downloaded",
                    "snapshot_path": path,
                    "file_count": repo_file_count(target),
                    "finished_at": now(),
                })
            except Exception as exc:
                status = "failed_required" if item.get("required") else "failed_optional"
                record.update({
                    "status": status,
                    "error": repr(exc),
                    "file_count": repo_file_count(target),
                    "finished_at": now(),
                })
                print(f"[warn] {repo_id}: {exc}", file=sys.stderr, flush=True)
                if item.get("required"):
                    model_records.append(record)
                    manifest_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
                    raise
        model_records.append(record)
        manifest_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps({
        "manifest": str(manifest_path),
        "huggingface_root": str(hf_root),
        "models": [
            {"key": r["key"], "status": r["status"], "target_dir": r["target_dir"], "file_count": r.get("file_count")}
            for r in model_records
        ],
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
