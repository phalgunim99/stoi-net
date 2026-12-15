"""STOI-Net in PyTorch: three versions, with the same layers as the published Keras models.

    spectrogram -> CNN -> BLSTM -> dense -> (attention) -> one score per frame -> average = STOI

Zezario et al., "STOI-Net: A Deep Learning based Non-Intrusive Speech Intelligibility Assessment
Model", APSIPA 2020.
"""
import torch
import torch.nn.functional as F
from torch import nn

BINS = 257


class CNN(nn.Module):
    """Four blocks of three convolutions. The last one in each block makes the frequency axis three
    times smaller: 257 -> 86 -> 29 -> 10 -> 4. The time axis keeps its length."""

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList()
        channels = 1
        for filters in (16, 32, 64, 128):
            for stride in (1, 1, 3):
                self.layers.append(nn.Conv2d(channels, filters, 3, stride=(1, stride)))
                channels = filters

    def forward(self, x):                                # (batch, frames, 257)
        x = x.unsqueeze(1)                               # (batch, 1, frames, 257)
        for layer in self.layers:
            # Keras "same" padding: if the padding is odd, the extra zero goes to the end.
            size, stride = x.shape[-1], layer.stride[1]
            pad = max((-(-size // stride) - 1) * stride + 3 - size, 0)
            x = F.relu(layer(F.pad(x, (pad // 2, pad - pad // 2, 1, 1))))
        return x.permute(0, 2, 3, 1).flatten(2)          # (batch, frames, 4 * 128)


class Attention(nn.Module):
    """Multiplicative self-attention: every frame looks at all other frames."""

    def __init__(self, size: int):
        super().__init__()
        self.weight = nn.Parameter(nn.init.xavier_normal_(torch.empty(size, size)))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x, mask=None):
        score = torch.sigmoid(x @ self.weight @ x.transpose(1, 2) + self.bias)
        if mask is not None:                             # ignore the zeros after short recordings
            score = score.masked_fill(~mask[:, None, :], float("-inf"))
        return torch.softmax(score, dim=-1) @ x


class STOINet(nn.Module):
    def __init__(self, kind: str = "crnn_att"):
        super().__init__()
        if kind not in ("lstm", "crnn", "crnn_att"):
            raise ValueError(f"Unknown model: {kind}")
        self.kind = kind
        self.cnn = None if kind == "lstm" else CNN()
        units, dense = (100, 50) if kind == "lstm" else (128, 128)
        self.blstm = nn.LSTM(BINS if kind == "lstm" else 4 * 128, units, batch_first=True, bidirectional=True)
        self.dense = nn.Linear(2 * units, dense)
        self.dropout = nn.Dropout(0.3)
        self.attention = Attention(dense) if kind == "crnn_att" else None
        self.frame_score = nn.Linear(dense, 1)

    def forward(self, x, lengths=None):
        """x: (batch, frames, 257). Returns the score of each recording and of each frame."""
        mask = None
        if lengths is not None:
            mask = torch.arange(x.shape[1], device=x.device)[None] < lengths.to(x.device)[:, None]
        if self.cnn is not None:
            x = self.cnn(x)
        if lengths is not None:
            x = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        x, _ = self.blstm(x)
        if lengths is not None:
            x, _ = nn.utils.rnn.pad_packed_sequence(x, batch_first=True, total_length=mask.shape[1])
        x = self.dense(x)
        x = self.dropout(F.elu(x) if self.kind == "lstm" else F.relu(x))
        if self.attention is not None:
            x = self.attention(x, mask)
        frames = torch.sigmoid(self.frame_score(x)).squeeze(-1)
        if mask is None:
            return frames.mean(1), frames
        return (frames * mask).sum(1) / mask.sum(1), frames * mask
