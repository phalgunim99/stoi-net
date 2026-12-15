"""Estimate how understandable speech is, without a clean version:

    python -m src.predict recording.wav another.flac
"""
import argparse

import torch

from .convert_weights import MODELS, load_model
from .features import load_audio, spectrogram


def best_model() -> str:
    """The model that was trained on our data, or the published one if nothing was trained yet."""
    for name in ("tuned_crnn_att", "paper_crnn_att"):
        if (MODELS / f"{name}.pt").exists():
            return name
    raise FileNotFoundError("There is no model yet. Run: python -m src.convert_weights")


@torch.no_grad()
def predict_signal(model, signal) -> float:
    return model(spectrogram(signal)[None])[0].item()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+")
    p.add_argument("--model", default=None, help="for example paper_crnn_att or own_crnn_att")
    a = p.parse_args()
    name = a.model or best_model()
    model = load_model(name)
    print(f"Model: {name}")
    for file in a.files:
        try:
            print(f"{predict_signal(model, load_audio(file)):.2f}  {file}")
        except (ValueError, OSError, RuntimeError) as e:
            print(f"  -   {file}: {e}")


if __name__ == "__main__":
    main()
