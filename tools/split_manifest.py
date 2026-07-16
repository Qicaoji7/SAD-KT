"""Create deterministic patient-disjoint JSONL manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sadkt.splits import patient_disjoint_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--salt", default="SAD-KT-v1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    assignments = patient_disjoint_split(
        [str(record["patient_id"]) for record in records],
        salt=args.salt,
    )
    args.output_directory.mkdir(parents=True, exist_ok=True)
    grouped = {"train": [], "validation": [], "test": []}
    for record in records:
        grouped[assignments[str(record["patient_id"])]].append(record)
    for split, split_records in grouped.items():
        text = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in split_records)
        (args.output_directory / f"{split}.jsonl").write_text(text)
    print({name: len(values) for name, values in grouped.items()})


if __name__ == "__main__":
    main()
