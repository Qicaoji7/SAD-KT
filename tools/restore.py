"""Restore one radiograph with a trained diffusion checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from sadkt.data import preprocess_radiograph
from sadkt.diffusion import DiffusionSchedule
from sadkt.model import StructureAwareDiffusion


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--age", type=float, required=True)
    parser.add_argument("--site-id", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    config = checkpoint["config"]
    model = StructureAwareDiffusion(
        image_size=int(config["image_size"]),
        num_sites=int(config["num_sites"]),
    )
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    schedule = DiffusionSchedule().to(device)
    image = preprocess_radiograph(
        args.input,
        size=int(config["image_size"]),
        mean=float(config["mean"]),
        std=float(config["std"]),
    ).unsqueeze(0).to(device)
    restored = model.restore(
        image,
        torch.tensor([args.age], device=device),
        torch.tensor([args.site_id], device=device),
        schedule,
    )[0, 0]
    restored = restored.mul(float(config["std"])).add(float(config["mean"]))
    array = restored.clamp(0, 1).mul(255).byte().cpu().numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(args.output)


if __name__ == "__main__":
    main()
