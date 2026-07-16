"""Train the structure-aware conditional diffusion stage."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from sadkt.data import PairedRadiographDataset
from sadkt.diffusion import DiffusionSchedule
from sadkt.model import StructureAwareDiffusion


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--lambda-edge", type=float, default=0.1)
    parser.add_argument("--num-sites", type=int, default=1)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--mean", type=float, default=0.5)
    parser.add_argument("--std", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def learning_rate_multiplier(step: int, warmup_steps: int, total_steps: int) -> float:
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    dataset = PairedRadiographDataset(
        args.manifest,
        image_size=args.image_size,
        mean=args.mean,
        std=args.std,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=device.type == "cuda")
    model = StructureAwareDiffusion(image_size=args.image_size, num_sites=args.num_sites).to(device)
    schedule = DiffusionSchedule().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    total_steps = args.epochs * len(loader)
    warmup_steps = args.warmup_epochs * len(loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: learning_rate_multiplier(step, warmup_steps, total_steps),
    )
    args.output_directory.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            losses = model.training_loss(
                batch["clean"].to(device),
                batch["degraded"].to(device),
                batch["age_years"].to(device),
                batch["site_id"].to(device),
                schedule,
                lambda_edge=args.lambda_edge,
            )
            losses["loss"].backward()
            optimizer.step()
            scheduler.step()
            running_loss += float(losses["loss"].detach())
        print(f"epoch={epoch + 1} loss={running_loss / len(loader):.6f}")
        checkpoint = {
            "model": model.state_dict(),
            "epoch": epoch + 1,
            "config": vars(args),
        }
        torch.save(checkpoint, args.output_directory / "last.pt")
    (args.output_directory / "config.json").write_text(
        json.dumps({key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}, indent=2)
    )


if __name__ == "__main__":
    main()
