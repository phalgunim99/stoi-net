import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import data  # noqa: E402
from src.convert_weights import MODELS, load_model  # noqa: E402
from src.features import RATE, load_audio, spectrogram  # noqa: E402
from src.model import STOINet  # noqa: E402
from src.train import batches, loss_function  # noqa: E402

needs_weights = pytest.mark.skipif(not (MODELS / "paper_crnn_att.pt").exists(), reason="run python -m src.convert_weights")
needs_data = pytest.mark.skipif(not data.MIXTURES.exists(), reason="run python -m src.data")


@needs_weights
@pytest.mark.parametrize("kind", ["lstm", "crnn", "crnn_att"])
def test_same_numbers_as_the_original_keras_models(kind):
    """tests/keras_reference.npz holds the output of the published models, calculated with Keras."""
    reference = np.load(ROOT / "tests" / "keras_reference.npz")
    with torch.no_grad():
        average, frames = load_model(f"paper_{kind}")(torch.from_numpy(reference["x"]))
    np.testing.assert_allclose(average.numpy(), reference[f"{kind}_avg"], atol=1e-5)
    np.testing.assert_allclose(frames.numpy().ravel(), reference[f"{kind}_frames"], atol=1e-5)


@pytest.mark.parametrize("kind", ["lstm", "crnn", "crnn_att"])
def test_size_and_range(kind):
    average, frames = STOINet(kind)(torch.rand(2, 50, 257))
    assert average.shape == (2,) and frames.shape == (2, 50)
    assert 0 <= average.min() and average.max() <= 1


def test_batch_of_different_lengths_gives_the_same_score():
    """Zeros after a short recording must not change its score, except at the very edge (CNN)."""
    model = STOINet("lstm").eval()
    short, long = torch.rand(40, 257), torch.rand(90, 257)
    x = torch.nn.utils.rnn.pad_sequence([short, long], batch_first=True)
    with torch.no_grad():
        together, _ = model(x, torch.tensor([40, 90]))
        alone = [model(s[None])[0].item() for s in (short, long)]
    np.testing.assert_allclose(together.numpy(), alone, atol=1e-5)


def test_spectrogram():
    t = np.arange(RATE) / RATE
    s = spectrogram(0.1 * np.sin(2 * np.pi * 1000 * t))
    assert s.shape == (63, 257) and s.mean(0).argmax() == 32          # 1000 Hz is bin 32
    torch.testing.assert_close(s, spectrogram(0.7 * np.sin(2 * np.pi * 1000 * t)), atol=1e-3, rtol=1e-3)
    with pytest.raises(ValueError):
        spectrogram(np.zeros(RATE))
    with pytest.raises(ValueError):
        spectrogram(np.ones(10))


def test_stereo_file_with_another_rate(tmp_path):
    sf.write(tmp_path / "a.wav", np.random.default_rng(0).normal(0, 0.1, (44100, 2)), 44100)
    assert abs(len(load_audio(tmp_path / "a.wav")) - RATE) <= 1


def test_no_voice_or_noise_from_the_unseen_test_is_used_in_training():
    rows = data.plan()
    part = {s: [r for r in rows if r["split"] == s] for s in ("train", "validation", "test_seen", "test_unseen")}
    voices = {s: {data.speaker(r["speech"]) for r in p} for s, p in part.items()}
    noises = {s: {data.noise_type(r["noise"]) for r in p if r["noise"]} for s, p in part.items()}
    sentences = {s: {r["speech"] for r in p} for s, p in part.items()}
    assert not voices["test_unseen"] & (voices["train"] | voices["validation"])
    assert not noises["test_unseen"] & (noises["train"] | noises["validation"])
    assert not voices["validation"] & voices["train"]
    assert not sentences["test_seen"] & sentences["train"]
    assert data.plan() == rows                                          # the same plan every time


@needs_data
def test_mixture_has_the_right_noise_level():
    with data.MIXTURES.open(newline="") as f:
        row = next(r for r in csv.DictReader(f) if r["noise"])
    clean, noisy = data.make_mixture(row)
    snr = 10 * np.log10(np.mean(clean ** 2) / np.mean((noisy - clean) ** 2))
    assert abs(snr - float(row["snr"])) < 0.1
    assert abs(data.score(row)["stoi"] - float(row["stoi"])) < 0.002


def test_network_can_learn():
    """A small model must be able to learn a simple rule: louder input, higher score."""
    torch.manual_seed(0)
    x = [torch.full((30, 257), v) for v in np.linspace(0, 1, 16)]
    y = np.linspace(0.2, 0.9, 16)
    model = STOINet("lstm")
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = []
    import random
    for _ in range(40):
        for inputs, lengths, target in batches(x, y, 16, 30, random.Random(0)):
            loss = loss_function(*model(inputs, lengths), lengths, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
    assert losses[-1] < losses[0] / 3


@needs_weights
def test_command_line(tmp_path):
    sf.write(tmp_path / "a.wav", np.random.default_rng(0).normal(0, 0.1, RATE), RATE)
    out = subprocess.run([sys.executable, "-m", "src.predict", str(tmp_path / "a.wav"), "missing.wav"],
                         cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0 and "a.wav" in out.stdout and "missing.wav" in out.stdout
