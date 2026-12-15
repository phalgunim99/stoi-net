# STOI-Net, rebuilt in PyTorch

**How understandable is a noisy recording, if there is no clean version to compare it with?**

STOI is a common score for speech intelligibility, from 0 to 1. It needs the clean recording, which nobody has in real use.
STOI-Net (Zezario et al., 2020) is a neural network that estimates the score from the noisy recording alone.

This project rebuilds STOI-Net so that it runs on a current computer, tests it on new data and improves it.

![Screenshot of the web page](docs/screenshot.png)

## Results

Two tests with 890 recordings. LCC is the correlation with the true STOI (1 is perfect), RMSE is the typical error (0 is perfect).

| Model | Known voices and noises: LCC | RMSE | New voices and new noises: LCC | RMSE |
|---|---|---|---|---|
| Always guess the average | – | 0.136 | – | 0.151 |
| Simple statistics, no neural network | 0.759 | 0.088 | 0.684 | 0.099 |
| Published LSTM | 0.615 | 0.222 | 0.572 | 0.258 |
| Published CRNN | 0.662 | 0.109 | 0.654 | 0.112 |
| Published CRNN + attention | 0.624 | 0.110 | 0.731 | 0.097 |
| Trained from zero | 0.825 | 0.077 | 0.770 | 0.087 |
| **Published model, trained further** | **0.897** | **0.060** | **0.875** | **0.066** |

![Predicted and true STOI](docs/results.png)

- With the best model, 88% of the recordings with new voices and noises are less than 0.1 away from the true score. The largest
  error is 0.18. The 95% interval for the LCC of 0.875 is 0.85 to 0.89.
- The published weights do not transfer well to new data. A simple statistical method that knows our data is better on known voices.
- The paper reports 0.97 for known and 0.83 for new conditions. Those numbers **can't be compared directly** with the ones here,
  because the speech, the noises and the noise levels are different.

## What was difficult about the original code

1. **Old software.** It needs Python 2.7, TensorFlow 1.13 and CUDA 10.1. Here, the weights are read from the `.hdf5` files without them.
   The rebuilt models give the same output as the original Keras models (difference below 0.000001 on a test input).
2. **A hidden change in Keras.** The setup file lists Keras 2.2.4, but the models were saved with 2.3.1. Version 2.3 changed
   the default gate function of the LSTM from `hard_sigmoid` to `sigmoid`. With the listed version, the test script would load
   the weights without an error and calculate slightly different scores (0.007 to 0.026 on average, at most 0.19).
3. **The memory of the LSTM is mostly switched off.** The training code has `recurrent_constraint=max_norm(0.00001)`, so the weights that carry
   the last output to the next frame are practically zero in all three published models. The own training leaves this limit out.
4. **Missing data.** The model was trained on WSJ, which needs a licence, and the file lists are not in the repository.

## Run it

You need git and Python 3.11 or newer. On a Mac, `uv` installs the right Python for this project only:

```bash
python3 -m pip install --user uv
python3 -m uv venv --seed --python 3.13 .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m src.convert_weights      # downloads and converts the published weights
python -m src.data                 # downloads 820 MB of speech and noise, calculates the true STOI
streamlit run src/ui.py --server.address localhost
```

| Command | What it does |
|---|---|
| `python -m src.predict recording.wav` | Estimates the score of your own recording |
| `python -m src.evaluate` | Repeats the tests above |
| `python -m src.train --continue-published` | Trains the published model further (3 rounds) |
| `python -m src.train` | Trains from zero (8 rounds) |
| `jupyter notebook notebooks/` | Explains every step, good for studying |
| `python -m pytest` | Runs the checks |

Training overwrites the models in `models/`. One round took about 5 minutes on a server with two processor cores. A Mac with an
Apple chip uses its graphics part automatically, which has not been tested yet. If it fails, add `--device cpu`.

## How it works

```
recording -> spectrogram (257 frequencies, one column every 16 ms)
          -> CNN: 12 layers, finds patterns in time and frequency
          -> BLSTM: reads the recording forwards and backwards
          -> attention: mixes in information from all other frames
          -> one score per frame -> average = estimated STOI
```

| File | Content |
|---|---|
| `src/features.py` | Reads sound files and makes the spectrogram |
| `src/model.py` | The three networks |
| `src/convert_weights.py` | Keras weights to PyTorch |
| `src/data.py` | Download, split, mixing, true STOI |
| `src/train.py`, `src/evaluate.py` | Training and tests |
| `src/predict.py`, `src/ui.py` | Use the model |

**The data.** 6,880 mixtures of speech from 58 speakers and noise at -10 to 15 dB, with 5% left clean. Training uses 5,640 of them,
validation 350. Six speakers and eight kinds of noise (babble, cafe, cafeteria, restaurant, metro, traffic, typing, vacuum cleaner) are
only used in the test with new voices and noises. The validation data decided which training round was kept. The test data was
scored once, after training.

## Limits

- Recordings that are very hard to understand (true STOI below 0.6) are rated 0.06 too high on average.
- For a single sentence, the estimate can stop rising when there is little noise. The notebook shows an example.
- STOI is a calculated score. It is not the same as asking people what they understood.
- The speech is English, recorded in a studio, with noise added by computer. Echo, bad microphones and other languages were not tested.
- The paper also tests speech that was cleaned by noise reduction. That is not included here.
- Each model was trained only once. Another random start would give slightly different numbers. The training from zero was still improving
  when it stopped, so more rounds could help.

## Sources

- Paper and weights: R. E. Zezario, S.-W. Fu, C.-S. Fuh, Y. Tsao, H.-M. Wang, "STOI-Net: A Deep Learning based Non-Intrusive Speech
  Intelligibility Assessment Model", APSIPA ASC 2020. [Code](https://github.com/dhimasryan/STOI-Net), MIT licence, (c) 2023 Ryandhimas Zezario.
  `models/tuned_crnn_att.pt` is based on these weights.
- Speech and noise: [MS-SNSD](https://github.com/microsoft/MS-SNSD), Reddy et al., Interspeech 2019. The licences of the recordings are
  listed there. They are downloaded and are not part of this project.
- True STOI: [pystoi](https://github.com/mpariente/pystoi), after Taal et al., 2011.

This project was built with the help of an AI assistant.
