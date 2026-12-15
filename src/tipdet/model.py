"""A small causal CNN that reads the most recent scan lines.

"Causal" means: the output for line y is computed from lines y-32 .. y only. Every
convolution looks at the current line and earlier ones, never later ones, so the
network can be run two ways that give the same numbers:

  TipNet.forward   whole image at once (fast, for training and offline analysis)
  StreamingTipNet  one line at a time, keeping only the few past lines each layer needs
                   (what the online detector uses)

Outputs per line: 1 damage logit, 5 class logits, 1 log tip radius.
"""

from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_OUT = 7
# (out_channels, kernel_y, kernel_x, stride_x, dilation_y)
LAYERS = ((16, 3, 5, 2, 1), (32, 3, 5, 2, 1), (32, 3, 3, 1, 2), (48, 3, 3, 2, 4), (48, 3, 3, 1, 8))
IN_CHANNELS = 4
RECEPTIVE_LINES = 1 + sum((ky - 1) * dy for _, ky, _, _, dy in LAYERS)   # 33
MODEL_DIR = Path(__file__).resolve().parents[2] / "models"


def prepare(trace, retrace, pixel_size_nm):
    """Turn raw lines into network input. Works on (..., lines, columns) tensors;
    every line is processed on its own, so this is causal.

    channels: levelled contact height / 10, its slope along the line,
              trace - retrace, and a constant plane telling the pixel size.
    """
    difference = trace - retrace
    offset = difference.median(dim=-1, keepdim=True).values
    difference = difference - offset
    height = torch.minimum(trace, retrace + offset)   # drops the feedback tail of either direction
    height = height - height.median(dim=-1, keepdim=True).values
    slope = F.pad(height[..., 1:] - height[..., :-1], (0, 1))
    pitch = torch.as_tensor(pixel_size_nm, dtype=trace.dtype, device=trace.device)
    level = torch.log(pitch) / np.log(5.0)        # 0 at 1 nm/px, 1 at 5 nm/px
    if level.dim():                               # one value per scan of a batch
        level = level.reshape(-1, 1, 1)
    plane = torch.zeros_like(height) + level
    return torch.stack([height / 10.0, slope, difference, plane], dim=-3)


class TipNet(nn.Module):
    def __init__(self):
        super().__init__()
        convs, channels = [], IN_CHANNELS
        for out, ky, kx, sx, dy in LAYERS:
            convs.append(nn.Conv2d(channels, out, (ky, kx), stride=(1, sx), dilation=(dy, 1),
                                   padding=(0, kx // 2)))
            channels = out
        self.convs = nn.ModuleList(convs)
        self.head = nn.Sequential(nn.Conv1d(2 * channels, 64, 1), nn.ReLU(), nn.Conv1d(64, N_OUT, 1))

    def forward(self, x):
        """x: (batch, 4, lines, columns) -> (batch, 7, lines)."""
        for conv, (_, ky, _, _, dy) in zip(self.convs, LAYERS):
            x = F.relu(conv(F.pad(x, (0, 0, (ky - 1) * dy, 0))))   # pad earlier lines only
        pooled = torch.cat([x.amax(dim=-1), x.mean(dim=-1)], dim=1)
        return self.head(pooled)


class StreamingTipNet:
    """Line-by-line evaluation of a TipNet. step(row) takes a (4, columns) tensor."""

    def __init__(self, net):
        self.net = net.eval()
        self.buffers = [deque(maxlen=(ky - 1) * dy + 1) for _, ky, _, _, dy in LAYERS]

    @torch.no_grad()
    def step(self, row):
        x = row
        for conv, buffer, (_, ky, kx, sx, dy) in zip(self.net.convs, self.buffers, LAYERS):
            buffer.append(x)
            rows = []
            for j in range(ky):                       # oldest tap first
                back = (ky - 1 - j) * dy
                rows.append(buffer[-1 - back] if back < len(buffer) else torch.zeros_like(x))
            stacked = torch.stack(rows, dim=1).unsqueeze(0)          # (1, C, ky, W)
            x = F.relu(F.conv2d(stacked, conv.weight, conv.bias, stride=(1, sx),
                                padding=(0, kx // 2)))[0, :, 0]       # (C_out, W_out)
        pooled = torch.cat([x.amax(dim=-1), x.mean(dim=-1)]).reshape(1, -1, 1)
        return self.net.head(pooled)[0, :, 0]


def load_net(name="cnn_v1", device="cpu"):
    net = TipNet()
    net.load_state_dict(torch.load(MODEL_DIR / f"{name}.pt", map_location=device, weights_only=True))
    return net.to(device).eval()


@torch.no_grad()
def batch_outputs(net, trace, retrace, pixel_size_nm, device="cpu"):
    """Whole-image evaluation: (lines, columns) arrays -> (lines, 7) array. Offline use only;
    the result for each line still depends on that line and earlier ones only."""
    t = torch.as_tensor(np.asarray(trace), dtype=torch.float32, device=device)
    r = torch.as_tensor(np.asarray(retrace), dtype=torch.float32, device=device)
    out = net(prepare(t, r, float(pixel_size_nm)).unsqueeze(0))[0]
    return out.T.cpu().numpy()
