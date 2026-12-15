"""Compare predicted with true STOI: python -m src.evaluate

LCC   linear correlation (1 = the points lie on a line)
SRCC  rank correlation (1 = recordings are put in the right order)
RMSE  typical error in STOI points (0 = perfect)
"""
import json

import matplotlib
import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

from .convert_weights import MODELS, load_model
from .data import DATA, ROOT, load_mixtures, make_mixture
from .features import spectrogram

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SPLITS = {"test_seen": "known voices and noises", "test_unseen": "new voices and new noises"}
NAMES = {"average": "Always guess the average", "ridge": "Simple statistics (ridge regression)",
         "paper_lstm": "Published LSTM", "paper_crnn": "Published CRNN", "paper_crnn_att": "Published CRNN + attention",
         "own_crnn_att": "Own training, CRNN + attention", "tuned_crnn_att": "Published model, trained further"}


def load_split(split: str) -> tuple[list[torch.Tensor], np.ndarray]:
    """Spectrograms and true scores. Spectrograms are kept in data/cache, in half precision to save space."""
    rows = load_mixtures(split)
    cache = DATA / "cache" / f"{split}.pt"
    if not cache.exists() or cache.stat().st_mtime < (DATA / "mixtures.csv").stat().st_mtime:
        cache.parent.mkdir(exist_ok=True)
        torch.save([spectrogram(make_mixture(r)[1]).half() for r in rows], cache)
    return torch.load(cache, weights_only=True), np.array([float(r["stoi"]) for r in rows])


@torch.no_grad()
def predict(model, spectrograms) -> np.ndarray:
    model.eval()
    return np.array([model(s.float()[None])[0].item() for s in spectrograms])


def measure(true: np.ndarray, predicted: np.ndarray) -> dict:
    constant = np.std(predicted) < 1e-9
    return {"LCC": None if constant else round(float(pearsonr(true, predicted)[0]), 3),
            "SRCC": None if constant else round(float(spearmanr(true, predicted)[0]), 3),
            "RMSE": round(float(np.sqrt(np.mean((true - predicted) ** 2))), 3)}


def statistics(spectrograms) -> np.ndarray:
    """Mean and spread of the level in 32 frequency bands: a simple description without a neural network."""
    out = []
    for s in spectrograms:
        bands = torch.log(torch.stack([b.mean(1) for b in s.float().tensor_split(32, dim=1)], 1) + 1e-3)
        out.append(torch.cat([bands.mean(0), bands.std(0), torch.ones(1)]).numpy())
    return np.array(out, dtype=np.float64)


def ridge():
    """Fit the simple baseline on the training data. The strength is chosen on the validation data."""
    (train, y), (val, y_val) = load_split("train"), load_split("validation")
    x, x_val = statistics(train), statistics(val)
    fits = [np.linalg.solve(x.T @ x + a * np.eye(x.shape[1]), x.T @ y) for a in (0.1, 1, 10, 100, 1000)]
    best = min(fits, key=lambda w: np.mean((x_val @ w - y_val) ** 2))
    return lambda spectrograms: np.clip(statistics(spectrograms) @ best, 0, 1)


def plot(results: dict) -> None:
    names = [n for n in ("paper_crnn_att", "tuned_crnn_att", "own_crnn_att") if n in results]
    fig, axes = plt.subplots(2, len(names), figsize=(3.6 * len(names), 7), sharex=True, sharey=True, squeeze=False)
    for row, (split, text) in zip(axes, SPLITS.items()):
        for ax, name in zip(row, names):
            r = results[name][split]
            ax.plot([0, 1], [0, 1], color="#999999", lw=1)
            ax.scatter(r["true"], r["predicted"], s=7, alpha=0.5, color="#2a6fbb", linewidths=0)
            ax.set_title(f"{NAMES[name]}\n{text}\nLCC {r['LCC']:.2f}, RMSE {r['RMSE']:.2f}", fontsize=9)
            ax.set(xlim=(0.2, 1.02), ylim=(0.2, 1.02), aspect="equal")
    fig.supxlabel("True STOI")
    fig.supylabel("Predicted STOI")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "results.png", dpi=130)


def main() -> None:
    average = load_split("train")[1].mean()
    predictors = {"average": lambda s: np.full(len(s), average), "ridge": ridge()}
    for name in list(NAMES)[2:]:
        if (MODELS / f"{name}.pt").exists():
            predictors[name] = lambda s, m=load_model(name): predict(m, s)
    results = {name: {} for name in predictors}
    for split, text in SPLITS.items():
        spectrograms, true = load_split(split)
        print(f"\n{len(true)} recordings, {text}\n{'':38}  LCC   SRCC   RMSE")
        for name, predictor in predictors.items():
            predicted = predictor(spectrograms)
            m = measure(true, predicted)
            results[name][split] = {**m, "true": true.tolist(), "predicted": predicted.round(4).tolist()}
            print(f"{NAMES[name]:38}" + "".join(f"{'-' if m[k] is None else format(m[k], '.3f'):>7}" for k in m))
    plot(results)
    short = {NAMES[n]: {s: {k: v[k] for k in ("LCC", "SRCC", "RMSE")} for s, v in r.items()} for n, r in results.items()}
    (ROOT / "results.json").write_text(json.dumps(short, indent=1) + "\n")


if __name__ == "__main__":
    main()
