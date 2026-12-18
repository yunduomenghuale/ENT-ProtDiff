#!/usr/bin/env python3
"""Download missing GSE139324 HNSCC TIL samples (to complete all 26 patients: 18 HPV-, 8 HPV+)
and GSE140042 GSM4151983 (7239B_M_36plex lymph node metastasis of patient 7239 for 7239 audit)."""

from __future__ import annotations

import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def fetch_gsm_files(gse: str) -> list[dict]:
    url = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gse}&targ=gsm&form=text&view=brief"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    txt = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", errors="replace")
    cur, out = {}, []
    for line in txt.splitlines():
        if line.startswith("^SAMPLE"):
            if cur:
                out.append(cur)
            cur = {"gsm": line.split("=")[1].strip(), "chars": [], "files": []}
        elif line.startswith("!Sample_title"):
            cur["title"] = line.split("=", 1)[1].strip()
        elif line.startswith("!Sample_characteristics_ch1"):
            cur["chars"].append(line.split("=", 1)[1].strip())
        elif line.startswith("!Sample_supplementary_file"):
            cur["files"].append(line.split("=", 1)[1].strip())
    if cur:
        out.append(cur)
    return out


def download_url(ftp_or_http: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 100:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = ftp_or_http.replace("ftp://ftp.ncbi.nlm.nih.gov", "https://ftp.ncbi.nlm.nih.gov")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as f:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(dst)


def main() -> None:
    # 1. GSE139324: complete all 26 HNSCC TIL samples
    g139 = fetch_gsm_files("GSE139324")
    full_dir = PROJECT_ROOT / "data" / "raw_aux" / "gse139324_all26"
    existing_neg = PROJECT_ROOT / "data" / "raw_aux" / "hnscc"
    existing_pos = PROJECT_ROOT / "data" / "raw_aux" / "gse139324_hpv_pos"

    til_samples = [s for s in g139 if re.match(r"^HNSCC_\d+_TIL$", s.get("title", ""))]
    print(f"Found {len(til_samples)} HNSCC TIL samples in GSE139324")

    dl_jobs = []
    for s in til_samples:
        title = s["title"]
        is_pos = any("HPV_positive" in c for c in s["chars"])
        status = "HPV_pos" if is_pos else "HPV_neg"
        cand1 = existing_neg / title
        cand2 = existing_pos / title
        target = full_dir / status / title
        if (cand1 / "matrix.mtx.gz").exists() and not (target / "matrix.mtx.gz").exists():
            target.mkdir(parents=True, exist_ok=True)
            for fn in ("barcodes.tsv.gz", "genes.tsv.gz", "matrix.mtx.gz"):
                if not (target / fn).exists():
                    (target / fn).symlink_to(cand1 / fn)
            print(f"  [LINK] {status}/{title} -> {cand1}")
            continue
        if (cand2 / "matrix.mtx.gz").exists() and not (target / "matrix.mtx.gz").exists():
            target.mkdir(parents=True, exist_ok=True)
            for fn in ("barcodes.tsv.gz", "genes.tsv.gz", "matrix.mtx.gz"):
                if not (target / fn).exists():
                    (target / fn).symlink_to(cand2 / fn)
            print(f"  [LINK] {status}/{title} -> {cand2}")
            continue

        if (target / "matrix.mtx.gz").exists():
            print(f"  [OK]   {status}/{title} already ready")
            continue

        for f_url in s["files"]:
            fname = f_url.split("/")[-1]
            if fname.endswith("barcodes.tsv.gz"):
                dl_jobs.append((f"{status}/{title}/barcodes", f_url, target / "barcodes.tsv.gz"))
            elif fname.endswith("genes.tsv.gz") or fname.endswith("features.tsv.gz"):
                dl_jobs.append((f"{status}/{title}/genes", f_url, target / "genes.tsv.gz"))
            elif fname.endswith("matrix.mtx.gz"):
                dl_jobs.append((f"{status}/{title}/matrix", f_url, target / "matrix.mtx.gz"))

    # 2. GSE140042: GSM4151983 (7239B_M_36plex LN metastasis of patient 7239, for failure/CD45 audit)
    g140 = fetch_gsm_files("GSE140042")
    s_7239b = [s for s in g140 if s["gsm"] == "GSM4151983"][0]
    dst_7239b = PROJECT_ROOT / "data" / "raw_aux" / "gse140042_extra" / "7239B_M_36plex"
    for f_url in s_7239b["files"]:
        fname = f_url.split("/")[-1]
        if fname.endswith("filteredMolsPerCell.csv.gz"):
            dl_jobs.append(("7239B_M/abseq", f_url, dst_7239b / "abseq.csv.gz"))
        elif fname.endswith("filtered_feature_bc_matrix.h5"):
            dl_jobs.append(("7239B_M/rna", f_url, dst_7239b / "rna.h5"))

    print(f"Downloading {len(dl_jobs)} files in parallel (6 workers)...")
    def _run_job(job):
        lbl, u, p = job
        for attempt in range(3):
            try:
                download_url(u, p)
                return f"[OK] {lbl} ({p.stat().st_size/1e6:.2f} MB)"
            except Exception as e:
                if attempt == 2:
                    raise RuntimeError(f"Failed {lbl}: {e}")
        return lbl

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_run_job, j) for j in dl_jobs]
        for fut in as_completed(futs):
            print(" ", fut.result(), flush=True)
    print("[DONE] All GEO supplementary files ready!")


if __name__ == "__main__":
    main()
