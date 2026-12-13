"""
classical_branch.py
====================
TUTOR NOTE:
-----------
To honestly claim "quantum helps," you cannot compare against a weak or
unfair classical baseline. This module is the classical drop-in replacement
for SpatialQuantumBranch, built to have the SAME spatial design (per-location
processing across the 4x4 grid), so the only thing that differs is HOW each
location's 4 numbers get processed:

    Quantum branch : AngleEmbedding -> QFT -> trainable VQC -> PauliZ measure
    Classical branch: 1x1 conv -> classical FFT magnitude -> 2 dense (tanh) layers

This mirrors the paper's own baseline design decision: an earlier "global
pooling" classical baseline was replaced with this per-location version
specifically because a global-vs-spatial mismatch would have made ANY
performance difference meaningless (you wouldn't know if it came from
"quantum vs classical" or just "spatial vs non-spatial" processing).
"""

import torch
import torch.nn as nn

N_FEATURES = 4  # matches N_QUBITS in the quantum branch, for fair comparison


class ClassicalFourierMLP(nn.Module):
    """
    Per-location classical processing block:
        1x1 conv (done outside, see ClassicalSpatialBranch)
        -> classical FFT magnitude (frequency-domain features, the classical
           analogue of what the QFT step does)
        -> Dense(4->8) + tanh -> Dense(8->4) + tanh
    """

    def __init__(self, n_features: int = N_FEATURES, hidden: int = 8):
        super().__init__()
        self.fc1 = nn.Linear(n_features, hidden)
        self.fc2 = nn.Linear(hidden, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, 4) real-valued features for N spatial locations (flattened batch*H*W)

        # Classical Fourier transform magnitude -- the direct classical
        # analogue of the QFT step in the quantum branch. torch.fft.fft
        # operates on the last dimension (our 4 "qubit-slot" features).
        freq = torch.fft.fft(x.to(torch.complex64), dim=-1)
        mag = freq.abs()  # (N, 4), real-valued magnitude spectrum

        out = torch.tanh(self.fc1(mag))
        out = torch.tanh(self.fc2(out))
        return out


class ClassicalSpatialBranch(nn.Module):
    """
    Classical counterpart of SpatialQuantumBranch. Same in/out shapes,
    same 4x4 spatial per-location design, same residual connection --
    only the per-location processing differs (classical FFT + MLP instead
    of QFT + trainable quantum circuit).
    """

    def __init__(self, in_channels: int = 512, grid_size: int = 4):
        super().__init__()
        self.grid_size = grid_size
        self.compress = nn.Conv2d(in_channels, N_FEATURES, kernel_size=1)
        self.fourier_mlp = ClassicalFourierMLP(N_FEATURES)
        self.expand = nn.Conv2d(N_FEATURES, in_channels, kernel_size=1)

    def forward(self, e4: torch.Tensor) -> torch.Tensor:
        B, C, H, W = e4.shape
        assert H == self.grid_size and W == self.grid_size

        compressed = self.compress(e4)  # (B, 4, 4, 4)
        flat = compressed.permute(0, 2, 3, 1).reshape(B * H * W, N_FEATURES)

        processed = self.fourier_mlp(flat)  # (B*16, 4)

        grid = processed.reshape(B, H, W, N_FEATURES).permute(0, 3, 1, 2)  # (B,4,4,4)
        expanded = self.expand(grid)  # (B, 512, 4, 4)

        return e4 + expanded
