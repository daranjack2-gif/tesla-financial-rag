import os
import re
import shutil
from pathlib import Path


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "sec-edgar-filings", "TSLA")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data")


def quarter_from_period(period_str: str) -> str:
    """Map CONFORMED PERIOD OF REPORT (YYYYMMDD) to quarter label (Q1-Q4)."""
    month_day = period_str[4:]
    mapping = {"0331": "Q1", "0630": "Q2", "0930": "Q3", "1231": "Q4"}
    return mapping.get(month_day, "Q?")


def extract_metadata(filepath: str) -> dict | None:
    """Parse SEC submission header to extract form type and period of report."""
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        # First 200 lines are usually enough for the header
        header = "".join(f.readline() for _ in range(200))

    form_match = re.search(r"CONFORMED SUBMISSION TYPE:\s*(10-[KQ])", header)
    period_match = re.search(r"CONFORMED PERIOD OF REPORT:\s*(\d{8})", header)
    if not form_match or not period_match:
        return None
    return {"form": form_match.group(1), "period": period_match.group(1)}


def reorganize():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for form_type in ("10-K", "10-Q"):
        form_dir = os.path.join(RAW_DIR, form_type)
        if not os.path.isdir(form_dir):
            continue

        for accession_dir in sorted(os.listdir(form_dir)):
            src = os.path.join(form_dir, accession_dir, "full-submission.txt")
            if not os.path.isfile(src):
                continue

            meta = extract_metadata(src)
            if meta is None:
                print(f"  [SKIP] 无法解析元数据: {src}")
                continue

            year = meta["period"][:4]
            if meta["form"] == "10-K":
                dest_name = f"tsla-{year}-10K.html"
            else:
                q = quarter_from_period(meta["period"])
                dest_name = f"tsla-{year}-10Q{q.replace('Q', '')}.html"

            dest = os.path.join(OUTPUT_DIR, dest_name)
            shutil.copy2(src, dest)
            print(f"  {os.path.basename(accession_dir)} -> {dest_name}")

    print("\nDone. 整理后的文件位于 data/ 目录。")


if __name__ == "__main__":
    reorganize()
