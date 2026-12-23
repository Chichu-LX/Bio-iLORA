"""Run design-document steps 0-6 before the iLORA fusion module.

This orchestrates the server-side data pipeline:

0. data download
1. dataset cleaning and label alignment
2. feature/subgraph construction
3. Leiden small communities
4. community relation graph and macro communities
5. small/macro cross graphs
6. validation of pre-iLORA artifacts

The heavy work is delegated to the numbered stages under ``data_process/``.
This runner exists to enforce folder layout, command naming, and repeatable
step execution.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List


STEP_ORDER = ["download", "process", "summarize", "unified", "validate"]


def find_project_dir() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (
            (parent / "data_process").is_dir()
            and (parent / "data").is_dir()
            and (parent / "scripts").is_dir()
        ):
            return parent
    return Path.cwd()


def load_config(path: Path) -> Dict:
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def shell_join(parts: Iterable[object]) -> str:
    return " ".join(shlex.quote(str(x)) for x in parts if str(x) != "")


def run_command(cmd: List[str], *, cwd: Path, dry_run: bool, env: Dict[str, str] | None = None) -> None:
    print(f"[{now()}] $ {shell_join(cmd)}", flush=True)
    if dry_run:
        return
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def parse_steps(text: str) -> List[str]:
    if text == "all":
        return STEP_ORDER[:]
    steps = [x.strip().lower() for x in text.split(",") if x.strip()]
    unknown = [x for x in steps if x not in STEP_ORDER]
    if unknown:
        raise ValueError(f"Unknown steps: {unknown}; allowed={STEP_ORDER + ['all']}")
    return steps


def main() -> None:
    project_dir = find_project_dir()
    parser = argparse.ArgumentParser(description="Run pre-iLORA DTI/DTA pipeline steps 0-6.")
    parser.add_argument(
        "--config",
        default=str(
            project_dir
            / "data_process"
            / "configs"
            / "pre_ilora_pipeline.json"
        ),
    )
    parser.add_argument("--steps", default="all", help="all or comma list: download,process,summarize,unified,validate")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Run tiny per-dataset sample for command validation.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite unified outputs in the unified step.")
    parser.add_argument("--skip-download", action="store_true", help="Skip download even when steps=all.")
    parser.add_argument("--nohup", action="store_true", help="Print a nohup command instead of executing.")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    py = cfg.get("python") or sys.executable
    steps = parse_steps(args.steps)
    if args.skip_download and "download" in steps:
        steps.remove("download")

    output_dir = cfg.get("output_dir", "data/03_processed/unified")
    datasets = cfg.get("datasets", "bindingdb,pdbbind,davis,kiba")
    workers = str(cfg.get("workers", 8))
    pair_shards = str(cfg.get("pair_shards", 4))
    gpu_list = str(cfg.get("gpu_list", ""))
    topk_cross = str(cfg.get("topk_cross", 8))
    max_leiden_residues = str(cfg.get("max_leiden_residues", 1200))
    validation_mode = cfg.get("validation_mode", "quick")

    smoke_args: List[str] = []
    if args.smoke:
        output_dir = "data/03_processed/unified_smoke"
        workers = "4"
        pair_shards = "2"
        gpu_list = "0"
        smoke_args = ["--max-pairs-per-dataset", "100"]

    env = os.environ.copy()

    if args.nohup:
        log = "logs/pre_ilora_pipeline_$(date +%Y%m%d_%H%M%S).log"
        inner = [
            "./scripts/run_pre_ilora_pipeline.sh",
            "--config", str(Path(args.config).resolve()),
            "--steps",
            ",".join(steps),
        ]
        if args.overwrite:
            inner.append("--overwrite")
        if args.smoke:
            inner.append("--smoke")
        if args.skip_download:
            inner.append("--skip-download")
        print("Run on server:")
        print("cd " + shlex.quote(cfg.get("project_dir") or str(project_dir)) + " && mkdir -p logs")
        print(f"nohup {shell_join(inner)} > {log} 2>&1 & echo $! > logs/pre_ilora_pipeline.pid")
        return

    print(f"[pipeline] project_dir={project_dir}")
    print(f"[pipeline] steps={steps}")
    print(f"[pipeline] output_dir={output_dir}")

    if "download" in steps:
        cmd = [py, "data_process/01_download/server_download_datasets.py", "--rcsb-limit", str(cfg.get("rcsb_limit", 500))]
        if cfg.get("bindingdb_full", True):
            cmd.insert(2, "--bindingdb-full")
        run_command(cmd, cwd=project_dir, dry_run=args.dry_run, env=env)

    if "process" in steps:
        run_command([py, "data_process/02_prepare/prepare_bindingdb_pdbbind.py"], cwd=project_dir, dry_run=args.dry_run, env=env)

    if "summarize" in steps:
        run_command([py, "data_process/02_prepare/summarize_final_datasets.py"], cwd=project_dir, dry_run=args.dry_run, env=env)

    if "unified" in steps:
        cmd = [
            py,
            "data_process/04_unified/build_unified_enhanced_dataset.py",
            "--datasets",
            datasets,
            "--output-dir",
            output_dir,
            "--workers",
            workers,
            "--pair-shards",
            pair_shards,
            "--gpu-list",
            gpu_list,
            "--topk-cross",
            topk_cross,
            "--max-leiden-residues",
            max_leiden_residues,
        ]
        cmd.extend(smoke_args)
        if args.overwrite:
            cmd.append("--overwrite")
        run_command(cmd, cwd=project_dir, dry_run=args.dry_run, env=env)

    if "validate" in steps:
        cmd = [
            py,
            "data_process/06_pipeline/validate_pre_ilora_outputs.py",
            "--output-dir",
            output_dir,
            "--mode",
            validation_mode,
        ]
        run_command(cmd, cwd=project_dir, dry_run=args.dry_run, env=env)

    print(f"[{now()}] pre-iLORA pipeline finished")


if __name__ == "__main__":
    main()
