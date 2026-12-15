"""Download the published Keras weights and convert them to PyTorch: python -m src.convert_weights

The original code needs Python 2.7 and TensorFlow 1.13. This script only reads the numbers from the
.hdf5 files, so neither is needed.
"""
import subprocess
import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch

from .model import STOINet

REPO = "https://github.com/dhimasryan/STOI-Net.git"
VERSION = "a722dc23aa056afd2d3da2241054fe91406e69c3"
MODELS = Path(__file__).resolve().parent.parent / "models"
FILES = {"lstm": "STOI_Net_LSTM.hdf5", "crnn": "STOI_Net_CRNN.hdf5", "crnn_att": "STOI_Net_CRNN_Att.hdf5"}


def read_keras(path) -> dict[str, np.ndarray]:
    """{"conv2d_1/kernel": array, ...}"""
    weights = {}

    def visit(name, item):
        if isinstance(item, h5py.Dataset):
            weights["/".join(name.removesuffix(":0").split("/")[-2:])] = item[()]

    with h5py.File(path, "r") as f:
        f["model_weights"].visititems(visit)
    return weights


def convert(path, kind: str) -> STOINet:
    keras, state = read_keras(path), {}
    if kind != "lstm":
        for i in range(12):
            # Keras: (time, frequency, in, out). PyTorch: (out, in, time, frequency)
            state[f"cnn.layers.{i}.weight"] = keras[f"conv2d_{i + 1}/kernel"].transpose(3, 2, 0, 1)
            state[f"cnn.layers.{i}.bias"] = keras[f"conv2d_{i + 1}/bias"]
    for direction, suffix in (("forward", ""), ("backward", "_reverse")):
        # Both libraries store the four LSTM gates in the same order (input, forget, cell, output).
        # PyTorch has two bias vectors that are added, Keras has one.
        name = f"{direction}_lstm_1"
        state[f"blstm.weight_ih_l0{suffix}"] = keras[f"{name}/kernel"].T
        state[f"blstm.weight_hh_l0{suffix}"] = keras[f"{name}/recurrent_kernel"].T
        state[f"blstm.bias_ih_l0{suffix}"] = keras[f"{name}/bias"]
        state[f"blstm.bias_hh_l0{suffix}"] = np.zeros_like(keras[f"{name}/bias"])
    dense = "time_distributed_1" if kind == "lstm" else "time_distributed_2"
    for ours, theirs in (("dense", dense), ("frame_score", "Frame_score")):
        state[f"{ours}.weight"] = keras[f"{theirs}/kernel"].T
        state[f"{ours}.bias"] = keras[f"{theirs}/bias"]
    if kind == "crnn_att":
        state["attention.weight"] = keras["Attention/Attention_Mul_Wa"]
        state["attention.bias"] = keras["Attention/Attention_Mul_ba"]
    model = STOINet(kind)
    model.load_state_dict({k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in state.items()})
    return model.eval()


def load_model(name: str) -> STOINet:
    """Load "paper_crnn_att", "own_crnn_att", ... from the models folder."""
    path = MODELS / f"{name}.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path.name} does not exist. Run: python -m src.convert_weights")
    model = STOINet(name.split("_", 1)[1])
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model.eval()


def main() -> None:
    MODELS.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        def git(*args):
            subprocess.run(["git", "-C", tmp, *args], check=True, stdout=subprocess.DEVNULL)

        git("init", "-q")
        git("fetch", "-q", "--depth", "1", REPO, VERSION)
        git("checkout", "-q", "FETCH_HEAD")
        for kind, file in FILES.items():
            model = convert(Path(tmp) / "Model" / file, kind)
            torch.save(model.state_dict(), MODELS / f"paper_{kind}.pt")
            print(f"models/paper_{kind}.pt: {sum(p.numel() for p in model.parameters()):,} parameters")


if __name__ == "__main__":
    main()
