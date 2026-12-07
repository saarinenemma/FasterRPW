"""
================================================================================
FILE: web/sync_repo_data.py
PURPOSE:
  Extracts machine-readable file headers, live source code, benchmark CSV
  results, and generated plot/GIF assets into web/src/data/repoData.json and
  web/public/assets/ prior to Vite dev/build.

INTERNAL DEPENDENCIES (Files this file imports/refers to):
- src/faster_rpw/
- src/optimaltransport/
- experiments/
- tests/
- results/

REFERENCED BY (Internal files that import/call/reference this file):
- web/package.json
- .github/workflows/deploy-pages.yml

ENTRY POINT / MAIN API:
  main() — run via `python web/sync_repo_data.py` from repo root or `web/`.
================================================================================
"""

import csv
import datetime
import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
OUT_JSON = WEB_DIR / "src" / "data" / "repoData.json"
ASSETS_DIR = WEB_DIR / "public" / "assets"

SCAN_DIRS = ["src", "experiments", "tests"]
CODE_EXTS = {".py", ".java"}
IMG_EXTS = {".png", ".gif", ".svg", ".jpg", ".jpeg", ".webp"}


def get_git_info():
    def _run(cmd):
        try:
            return subprocess.check_output(cmd, cwd=ROOT, text=True).strip()
        except Exception:
            return ""
    return {
        "commit": _run(["git", "rev-parse", "--short", "HEAD"]),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "last_commit_msg": _run(["git", "log", "-1", "--pretty=%s"]),
        "last_commit_date": _run(["git", "log", "-1", "--pretty=%cs"]),
    }


def parse_header(text, rel_path):
    """Parse standardized FILE / PURPOSE / INTERNAL DEPENDENCIES / REFERENCED BY / ENTRY POINT headers."""
    head = text[:3500]
    sections = {
        "file": rel_path,
        "purpose": "",
        "dependencies": [],
        "referenced_by": [],
        "entry_point": "",
    }
    block_re = re.compile(
        r"(FILE|PURPOSE|INTERNAL DEPENDENCIES[^\n]*|REFERENCED BY[^\n]*|ENTRY POINT[^\n]*):(.*?)(?=\n(?:FILE|PURPOSE|INTERNAL DEPENDENCIES|REFERENCED BY|ENTRY POINT|===|\*/|\"\"\")|\Z)",
        re.DOTALL,
    )
    for key, val in block_re.findall(head):
        cleaned = "\n".join(line.lstrip(" *#").rstrip() for line in val.strip().splitlines()).strip()
        if key.startswith("PURPOSE"):
            sections["purpose"] = re.sub(r"\s+", " ", cleaned)
        elif key.startswith("INTERNAL DEPENDENCIES"):
            sections["dependencies"] = [
                line.lstrip("- ").strip() for line in cleaned.splitlines() if line.strip() and line.strip() != "-"
            ]
        elif key.startswith("REFERENCED BY"):
            sections["referenced_by"] = [
                line.lstrip("- ").strip() for line in cleaned.splitlines() if line.strip() and line.strip() != "-"
            ]
        elif key.startswith("ENTRY POINT"):
            sections["entry_point"] = re.sub(r"\s+", " ", cleaned)
    return sections


def collect_codebase():
    modules = []
    sources = {}
    for folder in SCAN_DIRS:
        base = ROOT / folder
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if path.suffix not in CODE_EXTS or "__pycache__" in path.parts:
                continue
            rel = path.relative_to(ROOT).as_posix()
            text = path.read_text(encoding="utf-8", errors="replace")
            lines = text.splitlines()
            meta = parse_header(text, rel)
            meta["lines"] = len(lines)
            meta["category"] = folder
            meta["language"] = "java" if path.suffix == ".java" else "python"
            modules.append(meta)
            sources[rel] = text
    return modules, sources


def collect_csvs():
    results_dir = ROOT / "results"
    datasets = {}
    if not results_dir.exists():
        return datasets
    for csv_path in sorted(results_dir.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
                reader = csv.DictReader(f)
                cols = reader.fieldnames or []
                rows = []
                for idx, row in enumerate(reader):
                    if idx >= 300:
                        break
                    rows.append(row)
            datasets[csv_path.name] = {
                "filename": csv_path.name,
                "columns": cols,
                "row_count": len(rows),
                "rows": rows,
            }
        except Exception as exc:
            print(f"[WARN] Skipping {csv_path.name}: {exc}")
    return datasets


def collect_assets():
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    copied = []
    for sub in ["results/plots", "results/figures"]:
        src_dir = ROOT / sub
        if not src_dir.exists():
            continue
        for p in sorted(src_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                dst = ASSETS_DIR / p.name
                shutil.copy2(p, dst)
                copied.append({
                    "name": p.name,
                    "source": f"{sub}/{p.name}",
                    "size_kb": round(p.stat().st_size / 1024.0, 1),
                    "ext": p.suffix.lower().lstrip("."),
                })
    return copied


def main():
    modules, sources = collect_codebase()
    csvs = collect_csvs()
    assets = collect_assets()
    payload = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "git": get_git_info(),
        "stats": {
            "total_files": len(modules),
            "total_lines": sum(m["lines"] for m in modules),
            "csv_count": len(csvs),
            "asset_count": len(assets),
        },
        "modules": modules,
        "sources": sources,
        "csvs": csvs,
        "assets": assets,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[OK] Synced {len(modules)} source files, {len(csvs)} CSVs, and {len(assets)} visual assets -> {OUT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
