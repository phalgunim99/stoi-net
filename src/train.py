"""Train STOI-Net: python -m src.train            (start from zero)
                   python -m src.train --continue-published   (start from the published weights)

The model with the smallest error on the validation data is kept. The test data is never used here.
"""
import argparse
import csv
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from .convert_weights import MODELS, load_model
from .evaluate import load_split, measure, predict
from .model import STOINet

KIND = "crnn_att"


def loss_function(average, frames, lengths, target):
    """As in the paper: the score of the whole recording and the score of every frame should both
    be close to the true STOI."""
    mask = torch.arange(frames.shape[1], device=frames.device)[None] < lengths[:, None]
    frame_error = (((frames - target[:, None]) ** 2) * mask).sum(1) / lengths
    return F.mse_loss(average, target) + frame_error.mean()


def batches(spectrograms, scores, size, max_frames, rng):
    """Random batches. Long recordings are cut to a random part, which saves time."""
    order = list(range(len(scores)))
    rng.shuffle(order)
    for start in range(0, len(order), size):
        ids = order[start:start + size]
        parts = []
        for i in ids:
            s = spectrograms[i]
            first = rng.randrange(max(len(s) - max_frames, 0) + 1)
            parts.append(s[first:first + max_frames].float())
        lengths = torch.tensor([len(p) for p in parts])
        yield (torch.nn.utils.rnn.pad_sequence(parts, batch_first=True), lengths,
               torch.tensor(scores[ids], dtype=torch.float32))


def best_device() -> str:
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def train(name: str, model: STOINet, epochs: int, rate: float, batch: int, max_frames: int, device: str, bf16: bool = False) -> None:
    torch.manual_seed(7)
    rng = random.Random(7)
    x, y = load_split("train")
    x_val, y_val = load_split("validation")
    model.to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=rate)
    steps = epochs * -(-len(x) // batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, rate, total_steps=steps, pct_start=0.1)
    best, log = float("inf"), []
    for epoch in range(1, epochs + 1):
        model.train()
        started, errors = time.time(), []
        for inputs, lengths, target in batches(x, y, batch, max_frames, rng):
            inputs, lengths, target = inputs.to(device), lengths.to(device), target.to(device)
            with torch.autocast(device, torch.bfloat16, enabled=bf16):
                average, frames = model(inputs, lengths)
            loss = loss_function(average.float(), frames.float(), lengths, target)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            errors.append(loss.item())
        cpu_model = STOINet(model.kind)
        cpu_model.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()})
        m = measure(y_val, predict(cpu_model, x_val))
        log.append({"epoch": epoch, "train_loss": round(float(np.mean(errors)), 5), **m})
        if m["RMSE"] < best:
            best = m["RMSE"]
            # 16 bits per number: half the file size, and the scores stay the same.
            torch.save({k: v.half() for k, v in cpu_model.state_dict().items()}, MODELS / f"{name}.pt")
        print(f"epoch {epoch:2}: training loss {np.mean(errors):.4f}, validation LCC {m['LCC']}, RMSE {m['RMSE']}"
              f"  ({time.time() - started:.0f} s)", flush=True)
        with (MODELS / f"{name}_log.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, log[0])
            writer.writeheader()
            writer.writerows(log)
    print(f"Best model: models/{name}.pt")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--continue-published", action="store_true")
    p.add_argument("--epochs", type=int)
    p.add_argument("--rate", type=float, help="learning rate")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--max-frames", type=int, default=192, help="longest part of a recording (192 = 3 seconds)")
    p.add_argument("--device", default=best_device())
    p.add_argument("--bf16", action="store_true", help="calculate with 16 bits, faster on some processors")
    a = p.parse_args()
    MODELS.mkdir(exist_ok=True)
    if a.continue_published:
        train(f"tuned_{KIND}", load_model(f"paper_{KIND}"), a.epochs or 3, a.rate or 3e-4, a.batch, a.max_frames, a.device, a.bf16)
    else:
        train(f"own_{KIND}", STOINet(KIND), a.epochs or 8, a.rate or 1e-3, a.batch, a.max_frames, a.device, a.bf16)


if __name__ == "__main__":
    main()
