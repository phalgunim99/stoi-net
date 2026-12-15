"""Turn a sound file into the spectrogram that STOI-Net expects."""
from math import gcd

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

RATE = 16000
N_FFT, HOP = 512, 256                # 32 ms windows, one every 16 ms
WINDOW = torch.from_numpy(np.hamming(N_FFT).astype(np.float32))


def load_audio(path) -> np.ndarray:
    """Read a sound file as mono, 16 kHz."""
    signal, rate = sf.read(path, dtype="float32", always_2d=True)
    signal = signal.mean(axis=1)
    if rate != RATE:
        g = gcd(rate, RATE)
        signal = resample_poly(signal, RATE // g, rate // g).astype(np.float32)
    return signal


def spectrogram(signal: np.ndarray) -> torch.Tensor:
    """Magnitude spectrogram with the shape (frames, 257), after scaling the loudest sample to 1.

    These are the settings of the original code. There is no logarithm and no other normalisation,
    and the published weights only work with exactly this input.
    """
    signal = np.asarray(signal, dtype=np.float32)
    if signal.size < N_FFT:
        raise ValueError("The recording is too short")
    peak = np.abs(signal).max()
    if peak == 0:
        raise ValueError("The recording is silent")
    x = torch.from_numpy(signal / peak)
    return torch.stft(x, N_FFT, HOP, window=WINDOW, center=True, pad_mode="reflect", return_complex=True).abs().T
