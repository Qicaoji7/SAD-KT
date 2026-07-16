"""Build age/site epiphyseal priors from canonical binary masks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from sadkt.priors import PriorBank


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--age-anchors", default="2,5,8,11,14,17")
    parser.add_argument("--size", type=int, default=512)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    age_anchors = torch.tensor([float(value) for value in args.age_anchors.split(",")])
    sites = sorted({str(record.get("site", "wrist")) for record in records})
    site_to_index = {site: index for index, site in enumerate(sites)}
    maps = torch.zeros(len(age_anchors), len(sites), args.size, args.size)
    counts = torch.zeros(len(age_anchors), len(sites))
    root = args.manifest.parent
    for record in records:
        mask_path = Path(record["epiphysis_mask"])
        if not mask_path.is_absolute():
            mask_path = root / mask_path
        mask = Image.open(mask_path).convert("L").resize(
            (args.size, args.size),
            resample=Image.Resampling.BILINEAR,
        )
        mask_tensor = torch.from_numpy(np.asarray(mask, dtype=np.float32) / 255.0)
        age_index = int(torch.argmin(torch.abs(age_anchors - float(record["age_years"]))).item())
        site_index = site_to_index[str(record.get("site", "wrist"))]
        maps[age_index, site_index] += mask_tensor
        counts[age_index, site_index] += 1
    maps = maps / counts.clamp_min(1.0)[..., None, None]
    bank = PriorBank(maps, age_anchors, sites, counts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    bank.save(args.output)
    print(f"saved {args.output} with shape {tuple(maps.shape)}")


if __name__ == "__main__":
    main()
