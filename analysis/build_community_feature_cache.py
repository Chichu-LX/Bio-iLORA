"""Build a compact community-feature cache for Step 7 graph ablation."""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bio_ilora.dataset import _feature_from_community


def open_text(path: Path, mode: str = "rt"):
    if path.suffix == ".gz":
        return gzip.open(path, mode, encoding="utf-8")
    return path.open(mode.replace("t", ""), encoding="utf-8") if "b" not in mode else path.open(mode)


def parse_paths(value: str) -> list[Path]:
    paths = []
    for item in str(value or "").split(","):
        item = item.strip()
        if not item:
            continue
        p = Path(item)
        paths.append(p if p.is_absolute() else ROOT / p)
    return paths


def collect_needed_ids(pair_paths: list[Path]) -> dict[str, set[str]]:
    needed = {"drug": set(), "protein": set()}
    for path in pair_paths:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                drug_id = str(row.get("drug_id", ""))
                target_id = str(row.get("target_id", ""))
                if drug_id:
                    needed["drug"].add(drug_id)
                if target_id:
                    needed["protein"].add(target_id)
    return needed


def build_cache(source_summary: Path, output: Path, pair_paths: list[Path], feature_dim: int) -> dict:
    needed = collect_needed_ids(pair_paths)
    output.parent.mkdir(parents=True, exist_ok=True)
    found = {"drug": 0, "protein": 0}
    written = 0
    with gzip.open(source_summary, "rt", encoding="utf-8") as src, gzip.open(output, "wt", encoding="utf-8") as out:
        for line in src:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            entity_type = str(row.get("entity_type", "")).lower()
            entity_id = str(row.get("entity_id", ""))
            if entity_type not in needed or entity_id not in needed[entity_type]:
                continue
            small = [
                _feature_from_community(comm, feature_dim, f"{entity_type}:{entity_id}:small:{i}")
                for i, comm in enumerate(row.get("small_communities") or [])
            ]
            macro = [
                _feature_from_community(comm, feature_dim, f"{entity_type}:{entity_id}:macro:{i}")
                for i, comm in enumerate(row.get("macro_communities") or [])
            ]
            out.write(json.dumps({
                "entity_type": entity_type,
                "entity_id": entity_id,
                "small_features": small,
                "macro_features": macro,
            }, ensure_ascii=False) + "\n")
            found[entity_type] += 1
            written += 1
    manifest = {
        "source_summary": str(source_summary),
        "output": str(output),
        "feature_dim": feature_dim,
        "needed_drugs": len(needed["drug"]),
        "needed_proteins": len(needed["protein"]),
        "found_drugs": found["drug"],
        "found_proteins": found["protein"],
        "written_entities": written,
        "pair_paths": [str(p) for p in pair_paths],
    }
    output.with_suffix(output.suffix + ".manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-summary",
        default="data/03_processed/communities/entity_multiscale_communities.jsonl.gz",
    )
    parser.add_argument("--pair-paths", required=True, help="Comma-separated pair jsonl.gz files used to collect entity ids.")
    parser.add_argument("--output", default="data/04_features/step7_community_feature_cache_dim8.jsonl.gz")
    parser.add_argument("--feature-dim", type=int, default=8)
    args = parser.parse_args()
    manifest = build_cache(
        source_summary=ROOT / args.source_summary if not Path(args.source_summary).is_absolute() else Path(args.source_summary),
        output=ROOT / args.output if not Path(args.output).is_absolute() else Path(args.output),
        pair_paths=parse_paths(args.pair_paths),
        feature_dim=args.feature_dim,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
