#!/usr/bin/env python3
"""Export only computed Bannigan report artifacts from Roihu for Streamlit Cloud.

Does NOT export raw datasets, predictions, model weights, or secrets.
"""
from __future__ import annotations
import argparse
import json
import shutil
from pathlib import Path

RUNS = {
    "strict": ("results/bannigan_strict_final", ("group5", "repeat10")),
    "fewshot": ("results/bannigan_matched_fewshot", (
        "day7_group5", "day7_repeat10", "day1_group5", "day1_repeat10")),
}
FILES = ("summary.json", "fold_metrics.csv", "phase_metrics.csv", "group_metrics.csv",
         "group_errors.csv", "profile_errors.csv", "paired_fold_gains.csv",
         "data_audit.json", "audit.json")


def export(project: Path, destination: Path) -> list[Path]:
    project = project.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    copied = []
    for category, (prefix, slugs) in RUNS.items():
        for slug in slugs:
            src = project / prefix / slug
            if not ((src / "summary.json").is_file() and (src / "fold_metrics.csv").is_file()):
                continue
            dest = destination / category / slug
            dest.mkdir(parents=True, exist_ok=True)
            for filename in FILES:
                source = src / filename
                if source.is_file():
                    # Refuse unreasonable files and symlinks.
                    if source.is_symlink() or source.stat().st_size > 15_000_000:
                        raise ValueError(f"Unexpected result artifact: {source}")
                    if filename.endswith(".json"):
                        data = json.loads(source.read_text(encoding="utf8"))
                        # Strip internal compute paths from published audits.
                        for key in ("input_file", "data_file"):
                            data.pop(key, None)
                        (dest / filename).write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
                    else:
                        shutil.copyfile(source, dest / filename)
                    copied.append(dest / filename)
    return copied


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True,
                        help="Roihu project root containing results/bannigan_...")
    parser.add_argument("--destination", type=Path, required=True,
                        help="Streamlit application data directory")
    args = parser.parse_args()
    copies = export(args.project, args.destination)
    if not copies:
        raise SystemExit("No completed Bannigan result folders found. Check project root or run a job first.")
    for f in copies:
        print(f)
    print(f"EXPORTED {len(copies)} result artifacts; no raw Bannigan dataset or model weights")


if __name__ == "__main__":
    main()
