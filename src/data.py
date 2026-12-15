"""Make the noisy speech data: python -m src.data

1. Download 70 sentences from each of 58 speakers and all noises from MS-SNSD (about 820 MB).
2. Split speakers and noises, so that one test uses only voices and noises the model never heard.
3. Mix speech and noise at a random level and calculate the true STOI score.

The result is data/mixtures.csv. It is a recipe, not audio: every mixture can be made again from it.
"""
import csv
import random
import re
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from pystoi import stoi

from .features import RATE, load_audio

VERSION = "fe61c4ba0d9ac8dd7e23d719cc79f8947e1dc742"  # fixed version of the dataset
RAW = f"https://raw.githubusercontent.com/microsoft/MS-SNSD/{VERSION}/"
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
AUDIO = DATA / "ms-snsd"
MIXTURES = DATA / "mixtures.csv"
FILE_LIST = ROOT / "src" / "files.txt"

SEED = 7
# Only used in the "unseen" test. They are kept out of training and validation completely.
UNSEEN_NOISE = {"Babble", "Cafe", "CafeTeria", "Restaurant", "Metro", "Traffic", "Typing", "VacuumCleaner"}
SNR_RANGE = (-10, 15)    # dB, from "noise much louder than speech" to "quiet background noise"
MAX_SECONDS = 8
FIELDS = ["split", "speech", "noise", "start", "snr", "stoi"]


def speaker(path: str) -> str:
    return Path(path).name.split("_")[0]


def noise_type(path: str) -> str:
    return re.split(r"[_\d]", Path(path).stem)[0]


def download() -> None:
    files = [f for f in FILE_LIST.read_text().splitlines() if f and not (AUDIO / f).exists()]
    if not files:
        return
    print(f"Downloading {len(files)} files ...")

    def get(name):
        for attempt in range(4):
            try:
                with urllib.request.urlopen(RAW + urllib.parse.quote(name), timeout=60) as r:
                    content = r.read()
                break
            except OSError:
                if attempt == 3:
                    raise
        target = AUDIO / name
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(".part")     # an interrupted download never looks complete
        part.write_bytes(content)
        part.replace(target)

    with ThreadPoolExecutor(16) as pool:
        for i, _ in enumerate(pool.map(get, files), 1):
            if i % 500 == 0:
                print(f"  {i} of {len(files)}")


def make_mixture(row: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return the clean and the noisy signal for one row of mixtures.csv."""
    clean = load_audio(AUDIO / row["speech"])[:MAX_SECONDS * RATE]
    if not row["noise"]:
        return clean, clean
    noise = load_audio(AUDIO / row["noise"])
    start = int(row["start"])
    noise = np.take(noise, range(start, start + len(clean)), mode="wrap")   # repeat short noises
    level = np.sqrt(np.mean(clean ** 2) / (np.mean(noise ** 2) + 1e-12)) / 10 ** (float(row["snr"]) / 20)
    return clean, clean + level * noise


def plan() -> list[dict]:
    """Decide which speech is mixed with which noise. The same seed always gives the same plan."""
    rng = random.Random(SEED)
    files = FILE_LIST.read_text().splitlines()
    speech = {}
    for f in files:
        if f.startswith("clean"):
            speech.setdefault(speaker(f), []).append(f)
    noises = [f for f in files if f.startswith("noise")]
    known = [n for n in noises if noise_type(n) not in UNSEEN_NOISE]
    unseen = [n for n in noises if noise_type(n) in UNSEEN_NOISE]

    people = sorted(speech)
    rng.shuffle(people)
    new_people, validation_people, training_people = people[:6], people[6:11], people[11:]

    rows = []

    def add(split, sentences, noise_files, times=1):
        # Choose the type first, so that types with many recordings are not used more often.
        types = {}
        for n in noise_files:
            types.setdefault(noise_type(n), []).append(n)
        for sentence in sentences * times:
            if rng.random() < 0.05:            # some recordings stay clean
                rows.append({"split": split, "speech": sentence, "noise": "", "start": 0, "snr": ""})
                continue
            rows.append({"split": split, "speech": sentence, "noise": rng.choice(types[rng.choice(sorted(types))]),
                         "start": rng.randrange(10 * RATE), "snr": round(rng.uniform(*SNR_RANGE), 1)})

    for person in training_people:
        rng.shuffle(speech[person])
    add("train", [s for p in training_people for s in speech[p][:60]], known, times=2)
    add("validation", [s for p in validation_people for s in speech[p]], known)
    add("test_seen", [s for p in training_people for s in speech[p][60:]], known)
    add("test_unseen", [s for p in new_people for s in speech[p]], unseen)
    return rows


def score(row: dict) -> dict:
    clean, noisy = make_mixture(row)
    return {**row, "stoi": round(float(np.clip(stoi(clean, noisy, RATE), 0, 1)), 4)}


def load_mixtures(split: str) -> list[dict]:
    if not MIXTURES.exists():
        raise FileNotFoundError("There is no data yet. Run: python -m src.data")
    with MIXTURES.open(newline="") as f:
        return [r for r in csv.DictReader(f) if r["split"] == split]


def main() -> None:
    download()
    rows = plan()
    print(f"Calculating the true STOI of {len(rows)} mixtures ...")
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(score, rows, chunksize=20))
    with MIXTURES.open("w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    for split in ("train", "validation", "test_seen", "test_unseen"):
        values = [r["stoi"] for r in rows if r["split"] == split]
        print(f"  {split:12} {len(values):5} mixtures, STOI {min(values):.2f} to {max(values):.2f}, mean {np.mean(values):.2f}")


if __name__ == "__main__":
    main()
