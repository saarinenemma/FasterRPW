"""
================================================================================
FILE: web/sync_repo_data.py
PURPOSE:
  Extracts machine-readable file headers, live source code, the most recent
  benchmark CSV results per experiment, the most recent plot/GIF assets per
  canonical figure name, and prelim_paper theorem/proof blocks into
  web/src/data/repoData.json and web/public/assets/ prior to Vite dev/build.

INTERNAL DEPENDENCIES (Files this file imports/refers to):
- src/faster_rpw/
- src/optimaltransport/
- experiments/
- tests/
- results/
- prelim_paper/sections/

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

# Matches trailing or mid-stem timestamps such as:
#   2026-12-09-01-58, 2026-12-09_01-58-30, 2026-12-09, 20261209_015800
TIMESTAMP_RE = re.compile(
    r"(?:^|[_-])("
    r"\d{4}-\d{2}-\d{2}(?:[_-]\d{2}[-_]\d{2}(?:[-_]\d{2})?)?"
    r"|\d{8}(?:[_-]\d{6})?"
    r")(?=$|[_-])"
)


def parse_canonical_and_ts(filename: str) -> tuple[str, str]:
    """Return (canonical_filename_without_timestamp, normalized_digit_timestamp)."""
    p = Path(filename)
    stem = p.stem
    ext = p.suffix.lower()
    matches = list(TIMESTAMP_RE.finditer(stem))
    if matches:
        ts_key = max(re.sub(r"\D", "", m.group(1)) for m in matches)
        base_stem = TIMESTAMP_RE.sub("", stem)
        base_stem = re.sub(r"[_-]{2,}", "_", base_stem).strip("_-")
    else:
        ts_key = ""
        base_stem = stem
    return f"{base_stem}{ext}", ts_key


def select_latest_by_canonical_name(paths) -> list[tuple[str, Path]]:
    """Keep only the single most recent Path for each canonical filename."""
    best: dict[str, tuple[tuple[str, float, str], str, Path]] = {}
    for p in paths:
        if not p.is_file():
            continue
        canon, ts_key = parse_canonical_and_ts(p.name)
        score = (ts_key, p.stat().st_mtime, p.name)
        if canon not in best or score > best[canon][0]:
            best[canon] = (score, canon, p)
    return sorted(
        [(canon, p) for _, canon, p in best.values()],
        key=lambda item: item[0],
    )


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

    latest_csvs = select_latest_by_canonical_name(results_dir.glob("*.csv"))
    for canon_name, csv_path in latest_csvs:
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
                "base_name": canon_name,
                "columns": cols,
                "row_count": len(rows),
                "rows": rows,
            }
        except Exception as exc:
            print(f"[WARN] Skipping {csv_path.name}: {exc}")
    return datasets


def collect_assets():
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    candidates = []
    for sub in ["results/plots", "results/figures"]:
        src_dir = ROOT / sub
        if not src_dir.exists():
            continue
        for p in src_dir.iterdir():
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                candidates.append(p)

    latest_assets = select_latest_by_canonical_name(candidates)
    keep_names = {p.name for _, p in latest_assets}

    # Remove stale older versions of assets so web/public/assets stays clean
    for existing in ASSETS_DIR.iterdir():
        if existing.is_file() and existing.suffix.lower() in IMG_EXTS and existing.name not in keep_names:
            existing.unlink()

    copied = []
    for canon_name, p in latest_assets:
        dst = ASSETS_DIR / p.name
        shutil.copy2(p, dst)
        copied.append({
            "name": p.name,
            "base_name": canon_name,
            "source": p.relative_to(ROOT).as_posix(),
            "size_kb": round(p.stat().st_size / 1024.0, 1),
            "ext": p.suffix.lower().lstrip("."),
        })
    return copied


_MACRO_MAP = {
    r"\rpw": r"\Pi_{p,k}",
    r"\rpwn": r"\widetilde{\Pi}_{p,1}",
    r"\srpw": r"\mathrm{SRPW}_{p,k}",
    r"\RFixed": r"\mathrm{RPW\text{-}Fixed}",
    r"\RPruned": r"\mathrm{RPW\text{-}Pruned}",
    r"\RBin": r"\mathrm{RPW\text{-}Bin}",
    r"\wass": r"W_p",
    r"\pwass": r"W_{p,\alpha}",
    r"\dist": r"d",
    r"\ndist": r"\tilde{d}",
    r"\hatc": r"\hat{c}",
    r"\hats": r"\hat{\sigma}",
    r"\hatw": r"\hat{w}",
    r"\wmin": r"w_{\min}",
    r"\eps": r"\varepsilon",
    r"\sphere": r"\mathbb{S}^{d-1}",
    r"\radon": r"\mathcal{R}_\theta",
    r"\R": r"\mathbb{R}",
    r"\N": r"\mathbb{N}",
    r"\Z": r"\mathbb{Z}",
    r"\E": r"\mathbb{E}",
    r"\Prb": r"\mathbb{P}",
}


def _sanitize_katex(tex: str) -> str:
    for k, v in sorted(_MACRO_MAP.items(), key=lambda x: -len(x[0])):
        tex = re.sub(re.escape(k) + r"(?![a-zA-Z])", lambda _: v, tex)
    tex = re.sub(r"\\cref\{([^}]+)\}", r"[\1]", tex)
    return re.sub(r"\\eqref\{([^}]+)\}", r"(\1)", tex).strip()


def collect_prelim_proofs() -> dict:
    out = {}
    sections_dir = ROOT / "prelim_paper" / "sections"
    if not sections_dir.exists():
        return out
    pat = re.compile(
        r"\\begin\{(theorem|lemma|proposition|corollary|definition|remark)\}(?:\[([^\]]*)\])?"
        r"\s*\\label\{([^}]+)\}(.*?)\\end\{\1\}"
        r"(?:\s*\\begin\{proof\}(?:\[([^\]]*)\])?(.*?)\\end\{proof\})?",
        re.DOTALL,
    )
    for p in sorted(sections_dir.glob("*.tex")):
        txt = p.read_text(encoding="utf-8")
        for m in pat.finditer(txt):
            kind, title, label, stmt, _, body = m.groups()
            out[label] = {
                "kind": kind.capitalize(),
                "title": title or "",
                "sourceFile": p.relative_to(ROOT).as_posix(),
                "statement": _sanitize_katex(stmt),
                "proof": _sanitize_katex(body) if body else "",
            }
    return out


def main():
    modules, sources = collect_codebase()
    csvs = collect_csvs()
    assets = collect_assets()
    prelim_proofs = collect_prelim_proofs()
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
        "prelimProofs": prelim_proofs,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[OK] Synced {len(modules)} source files, {len(csvs)} latest CSVs, "
        f"{len(assets)} latest visual assets, and {len(prelim_proofs)} proofs -> {OUT_JSON.relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()