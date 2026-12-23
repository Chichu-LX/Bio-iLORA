"""Server-side dataset downloader for the DTI/DTA project.

All downloads are written under the project directory on the server.
This script intentionally does not fetch anything to the local machine.
"""
import argparse
import csv
import gzip
import json
import os
import re
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path


def find_project_dir() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "data").exists():
            return parent
    return Path(__file__).resolve().parent


PROJECT_DIR = find_project_dir()
RAW_DIR = PROJECT_DIR / "data" / "01_raw"
EXTERNAL_DIR = PROJECT_DIR / "data" / "06_external"
STATUS_PATH = PROJECT_DIR / "data" / "DATASET_STATUS.json"


DEEPTA_BASE = "https://raw.githubusercontent.com/hkmztrk/DeepDTA/master/data"
BINDINGDB_DOWNLOAD_PAGE = "https://www.bindingdb.org/rwd/bind/chemsearch/marvin/Download.jsp"
BINDINGDB_DOWNLOAD_BASE = "https://www.bindingdb.org/rwd/bind/downloads"
BINDINGDB_FULL_PATTERN = r"BindingDB_All_\d{6}_tsv\.zip"
BINDINGDB_CURATED_PATTERN = r"BindingDB_BindingDB_Articles_\d{6}_tsv\.zip"
BINDINGDB_TARGETS_URL = "https://www.bindingdb.org/rwd/bind/BindingDBTargetSequences.fasta"
BINDINGDB_UNIPROT_URL = "https://www.bindingdb.org/rwd/bind/BindingDB_UniProt.txt"
RCSB_DOWNLOAD_URL = "https://files.rcsb.org/download/{pdb_id}.pdb"


def _status_template():
    return {
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "project_dir": str(PROJECT_DIR),
        "datasets": {},
        "notes": [],
    }


def load_status():
    if STATUS_PATH.exists():
        with open(STATUS_PATH) as f:
            return json.load(f)
    return _status_template()


def save_status(status):
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    status["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(STATUS_PATH, "w") as f:
        json.dump(status, f, indent=2, ensure_ascii=False)


def download(url, path, status, key, required=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        status["datasets"][key] = {
            "status": "exists",
            "path": str(path),
            "bytes": path.stat().st_size,
            "url": url,
        }
        return True

    tmp = path.with_suffix(path.suffix + ".part")
    try:
        print(f"[download] {key}: {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as src, open(tmp, "wb") as dst:
            total = int(src.headers.get("Content-Length") or 0)
            done = 0
            last_report = time.time()
            while True:
                chunk = src.read(1024 * 1024)
                if not chunk:
                    break
                dst.write(chunk)
                done += len(chunk)
                now = time.time()
                if total and now - last_report >= 10:
                    print(f"  {key}: {done / 1024 / 1024:.1f}/{total / 1024 / 1024:.1f} MB")
                    last_report = now
        tmp.rename(path)
        status["datasets"][key] = {
            "status": "downloaded",
            "path": str(path),
            "bytes": path.stat().st_size,
            "url": url,
        }
        return True
    except Exception as exc:
        if tmp.exists():
            tmp.unlink()
        status["datasets"][key] = {
            "status": "failed" if required else "skipped_or_failed",
            "path": str(path),
            "url": url,
            "error": str(exc),
        }
        print(f"[warn] {key}: {exc}")
        return False


def discover_bindingdb_url(pattern):
    req = urllib.request.Request(BINDINGDB_DOWNLOAD_PAGE, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        html = resp.read().decode("utf-8", errors="ignore")
    matches = sorted(set(re.findall(pattern, html)))
    if not matches:
        return None
    latest = matches[-1]
    return f"{BINDINGDB_DOWNLOAD_BASE}/{latest}"


def download_deeptda(status):
    for dataset in ["davis", "kiba"]:
        out_dir = RAW_DIR / dataset
        out_dir.mkdir(parents=True, exist_ok=True)
        files = ["ligands_can.txt", "proteins.txt", "Y"]
        for fname in files:
            url = f"{DEEPTA_BASE}/{dataset}/{fname}"
            key = f"{dataset}:{fname}"
            download(url, out_dir / fname, status, key, required=True)


def download_bindingdb(status, full=False):
    out_dir = EXTERNAL_DIR / "bindingdb"
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = BINDINGDB_FULL_PATTERN if full else BINDINGDB_CURATED_PATTERN
    key = "bindingdb_full" if full else "bindingdb_curated"
    try:
        url = discover_bindingdb_url(pattern)
    except Exception as exc:
        url = None
        status["datasets"][f"{key}_discovery"] = {
            "status": "failed",
            "url": BINDINGDB_DOWNLOAD_PAGE,
            "error": str(exc),
        }
    if url is None:
        status["datasets"][key] = {
            "status": "skipped_or_failed",
            "path": str(out_dir),
            "url": BINDINGDB_DOWNLOAD_PAGE,
            "error": f"Could not discover file matching {pattern}",
        }
    else:
        path = out_dir / Path(url).name
        download(url, path, status, key, required=False)

    download(BINDINGDB_TARGETS_URL, out_dir / "BindingDBTargetSequences.fasta",
             status, "bindingdb_target_sequences", required=False)
    download(BINDINGDB_UNIPROT_URL, out_dir / "BindingDB_UniProt.txt",
             status, "bindingdb_uniprot_mapping", required=False)


def extract_pdb_ids_from_text(path, limit=500, max_lines=250000):
    if not Path(path).exists():
        return []
    ids = set()
    opener = gzip.open if str(path).endswith(".gz") else open
    try:
        with opener(path, "rt", errors="ignore") as f:
            for line_no, line in enumerate(f, start=1):
                for pdb_id in re.findall(r"\b[0-9][A-Za-z0-9]{3}\b", line):
                    ids.add(pdb_id.lower())
                    if len(ids) >= limit:
                        return sorted(ids)
                if line_no >= max_lines:
                    return sorted(ids)
    except Exception:
        return []
    return sorted(ids)


def maybe_extract_bindingdb_zip(status):
    candidates = list((EXTERNAL_DIR / "bindingdb").glob("*.zip"))
    if not candidates:
        return None
    zip_path = max(candidates, key=lambda p: p.stat().st_size)
    extract_dir = EXTERNAL_DIR / "bindingdb" / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(zip_path) as zf:
            names = zf.namelist()
            tsv_names = [n for n in names if n.endswith(".tsv")]
            if tsv_names:
                target = extract_dir / Path(tsv_names[0]).name
                if not target.exists():
                    with zf.open(tsv_names[0]) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                status["datasets"]["bindingdb_extract"] = {
                    "status": "extracted",
                    "path": str(target),
                    "source": str(zip_path),
                }
                return target
    except Exception as exc:
        status["datasets"]["bindingdb_extract"] = {
            "status": "failed",
            "source": str(zip_path),
            "error": str(exc),
        }
    return None


def download_rcsb(status, pdb_ids, limit=200):
    out_dir = EXTERNAL_DIR / "rcsb_pdb"
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    failed = []
    for pdb_id in sorted(set(pdb_ids))[:limit]:
        out = out_dir / f"{pdb_id}.pdb"
        if out.exists() and out.stat().st_size > 0:
            downloaded += 1
            continue
        url = RCSB_DOWNLOAD_URL.format(pdb_id=pdb_id.upper())
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)
            downloaded += 1
            if downloaded % 25 == 0:
                print(f"[rcsb] downloaded {downloaded}/{min(len(set(pdb_ids)), limit)}")
        except Exception as exc:
            if out.exists() and out.stat().st_size == 0:
                out.unlink()
            failed.append({"pdb_id": pdb_id, "error": str(exc)})
    status["datasets"]["rcsb_pdb_selected"] = {
        "status": "downloaded_selected",
        "path": str(out_dir),
        "requested": min(len(set(pdb_ids)), limit),
        "downloaded": downloaded,
        "failed": failed[:20],
        "note": "RCSB is too large to mirror entirely; this fetches PDB IDs discovered from downloaded datasets.",
    }


def record_pdbbind_status(status):
    status["datasets"]["pdbbind"] = {
        "status": "requires_manual_license",
        "path": str(EXTERNAL_DIR / "pdbbind"),
        "note": (
            "PDBbind full/general/refined/core downloads require a registered account "
            "and license acceptance. Place authorized archives under data/06_external/pdbbind/ "
            "and rerun the processing pipeline."
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bindingdb-full", action="store_true",
                        help="Download the full BindingDB dump. This can be very large.")
    parser.add_argument("--rcsb-limit", type=int, default=200,
                        help="Maximum RCSB PDB structures to fetch from discovered IDs.")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    status = load_status()

    download_deeptda(status)
    download_bindingdb(status, full=args.bindingdb_full)
    bindingdb_tsv = maybe_extract_bindingdb_zip(status)
    record_pdbbind_status(status)

    pdb_ids = []
    if bindingdb_tsv is not None:
        pdb_ids.extend(extract_pdb_ids_from_text(bindingdb_tsv, limit=args.rcsb_limit))
    # Add a tiny deterministic seed set so RCSB path is exercised even if BindingDB format changes.
    pdb_ids.extend(["1a30", "1a9m", "2qbr", "4cwb", "5l2i"])
    download_rcsb(status, pdb_ids, limit=args.rcsb_limit)

    save_status(status)
    print(json.dumps(status, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
