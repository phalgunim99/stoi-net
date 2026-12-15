"""Web page: streamlit run src/ui.py"""
import io
import sys
from pathlib import Path

import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pystoi import stoi  # noqa: E402

from src.convert_weights import load_model  # noqa: E402
from src.data import AUDIO, MIXTURES, UNSEEN_NOISE, load_mixtures, make_mixture, noise_type  # noqa: E402
from src.features import RATE, load_audio, spectrogram  # noqa: E402
from src.predict import best_model, predict_signal  # noqa: E402

st.set_page_config(page_title="STOI-Net", layout="centered")
st.title("How understandable is this speech?")
st.write("STOI is a score from 0 to 1. It normally needs the clean recording for comparison. "
         "This neural network estimates it from the noisy recording alone.")

model = st.cache_resource(load_model)(best_model())


@st.cache_data
def unseen_examples() -> dict:
    """One sentence and one recording of each noise type that the network never heard."""
    rows = load_mixtures("test_unseen")
    noises = {}
    for r in rows:
        if r["noise"]:
            noises.setdefault(noise_type(r["noise"]), r)
    return noises


def picture(signal):
    s = np.log10(spectrogram(signal).numpy().T[::-1] + 1e-2)
    s = (s - s.min()) / (s.max() - s.min())
    st.image((s * 255).astype(np.uint8), caption="Spectrogram: time from left to right, low tones at the bottom",
             width="stretch")


mix_tab, own_tab = st.tabs(["Mix speech and noise", "Your own recording"])

with mix_tab:
    if not (MIXTURES.exists() and AUDIO.exists()):
        st.info("Run `python -m src.data` first to download the example recordings.")
    else:
        examples = unseen_examples()
        kind = st.selectbox("Noise (not used in training)", sorted(set(examples) & UNSEEN_NOISE))
        snr = st.slider("Speech level compared with the noise (dB)", -10, 15, 0)
        clean, noisy = make_mixture({**examples[kind], "snr": snr})
        st.audio(noisy / np.abs(noisy).max(), sample_rate=RATE)
        guess, true = predict_signal(model, noisy), stoi(clean, noisy, RATE)
        left, right = st.columns(2)
        left.metric("Network, noisy recording only", f"{guess:.2f}")
        right.metric("True STOI, uses the clean recording", f"{true:.2f}")
        picture(noisy)

with own_tab:
    upload = st.file_uploader("WAV, FLAC, OGG or MP3", type=["wav", "flac", "ogg", "mp3"])
    recording = st.audio_input("Or record a sentence")
    source = upload or recording
    if source:
        try:
            signal = load_audio(io.BytesIO(source.getvalue()))
            st.metric("Estimated STOI", f"{predict_signal(model, signal):.2f}")
            picture(signal)
        except (ValueError, RuntimeError) as e:
            st.error(f"This recording can't be used: {e}")
    st.caption("The network was trained with English sentences of a few seconds, recorded in a studio and mixed with "
               "noise. Echo, bad microphones and other languages were not part of the training.")
