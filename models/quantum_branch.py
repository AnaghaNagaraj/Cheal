"""
quantum_branch.py
==================
TUTOR NOTE (quantum computing, explained from zero):
-----------------------------------------------------
A "qubit" is the quantum version of a classical bit. A classical bit is 0 or
1. A qubit can be in a mix ("superposition") of 0 and 1 at the same time,
described by a point on a sphere (the "Bloch sphere"). We have 4 qubits here,
so the joint system lives in a 2^4 = 16-dimensional space -- much richer than
4 classical numbers.

What our circuit does, step by step, for ONE spatial location (a length-4
feature vector coming out of the CNN):

 1. ANGLE EMBEDDING (classical -> quantum):
    We take the 4 classical numbers and use each one as a rotation angle
    (around the Y axis of the Bloch sphere) for one qubit. This "loads" our
    classical feature vector into the quantum state. This is the ONLY step
    where classical information enters the circuit.

 2. QUANTUM FOURIER TRANSFORM (QFT):
    This is the quantum analogue of the classical Fourier Transform. Just
    like a classical FFT re-expresses a signal in terms of frequencies, the
    QFT re-expresses our quantum state in a "frequency basis" over the
    qubits. It mixes information across all 4 qubits via entangling gates
    (in PennyLane, `qml.QFT` implements this exactly, not an approximation).
    This is the step the paper calls "Quantum Fourier Transform" -- it lets
    the circuit look at spatial-frequency-like patterns in the 4 encoded
    features, similar to how JPEG/DCT compression looks at frequency content
    of an image block.

 3. VARIATIONAL QUANTUM CIRCUIT (VQC) -- the "trainable" part:
    We apply `qml.BasicEntanglerLayers`, which stacks layers of:
        - RX rotations (each with a *trainable* angle, like a weight in a
          neural network)
        - CNOT gates in a ring pattern (entangling neighboring qubits)
    These trainable angles are optimized by backpropagation exactly like the
    weights of a normal PyTorch layer -- PennyLane's TorchLayer makes the
    whole circuit differentiable and pluggable into `nn.Module`.

 4. MEASUREMENT:
    We measure the expectation value of the Pauli-Z operator on each qubit.
    This collapses the quantum information back into 4 classical numbers,
    each roughly in [-1, 1]. These 4 numbers are what continue through the
    rest of the (classical) neural network.

WHY RUN THIS PER SPATIAL LOCATION INSTEAD OF ONCE GLOBALLY?
If you only ran one quantum circuit for the WHOLE image (collapsing all
pixels into a single vector first), the output would be a single set of 4
numbers -- the same correction gets broadcast everywhere, with zero spatial
information. That cannot help localize WHERE tampering occurred. By running
16 independent circuit *evaluations* (one per 4x4 grid cell), each grid cell
gets a quantum-processed feature that depends on what's actually happening at
that location -- which is what lets the U-Net decoder later produce a
pixel-level tampering map instead of a single yes/no answer.

IMPLEMENTATION NOTE ON WEIGHT SHARING:
We use ONE shared set of trainable circuit weights across all 16 locations
(like a convolution kernel is shared across spatial positions). This keeps
the parameter count small and is the natural quantum analogue of a "1x1
convolution" applied per-location. The circuit is invoked 16 times per image
per forward pass (matching the paper's stated 16 quantum-circuit calls).
"""

import pennylane as qml
import torch
import torch.nn as nn

N_QUBITS = 4
N_VQC_LAYERS = 3  # "three layers of BasicEntanglerLayers" per the paper


def build_qft_vqc_qnode():
    """
    Construct the PennyLane QNode implementing:
        AngleEmbedding -> QFT -> BasicEntanglerLayers(3 layers) -> PauliZ measurements

    Returns a QNode function; wrap it in qml.qnn.TorchLayer to use inside
    a PyTorch nn.Module.
    """
    dev = qml.device("default.qubit", wires=N_QUBITS)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        # --- Step 1: classical -> quantum embedding ---
        qml.AngleEmbedding(inputs, wires=range(N_QUBITS), rotation="Y")

        # --- Step 2: real, exact Quantum Fourier Transform ---
        qml.QFT(wires=range(N_QUBITS))

        # --- Step 3: trainable Variational Quantum Circuit ---
        qml.BasicEntanglerLayers(weights, wires=range(N_QUBITS))

        # --- Step 4: measurement -> back to classical numbers ---
        return [qml.expval(qml.PauliZ(w)) for w in range(N_QUBITS)]

    return circuit


class SpatialQuantumBranch(nn.Module):
    """
    Applies the QFT+VQC quantum circuit independently at each spatial
    location of a (B, 512, 4, 4) feature map, and returns a quantum-enhanced
    feature map of the same shape, added residually to the input.
    """

    def __init__(self, in_channels: int = 512, grid_size: int = 4):
        super().__init__()
        self.grid_size = grid_size

        # 1x1 conv: compress 512 channels -> 4 (one value per qubit)
        self.compress = nn.Conv2d(in_channels, N_QUBITS, kernel_size=1)

        # The quantum circuit itself, wrapped as a differentiable torch layer.
        circuit = build_qft_vqc_qnode()
        weight_shapes = {"weights": (N_VQC_LAYERS, N_QUBITS)}
        self.qlayer = qml.qnn.TorchLayer(circuit, weight_shapes)

        # 1x1 conv: expand quantum output (4 channels) back to 512 channels
        self.expand = nn.Conv2d(N_QUBITS, in_channels, kernel_size=1)

    def forward(self, e4: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        e4 : torch.Tensor, shape (B, 512, 4, 4)
            The ResNet18 encoder's final spatial feature map.

        Returns
        -------
        torch.Tensor, shape (B, 512, 4, 4)
            e4 + quantum-processed correction (residual connection).
        """
        B, C, H, W = e4.shape
        assert H == self.grid_size and W == self.grid_size, \
            f"Expected a {self.grid_size}x{self.grid_size} feature grid, got {H}x{W}"

        compressed = self.compress(e4)  # (B, 4, 4, 4)

        # Reshape so every one of the B*H*W spatial locations becomes its own
        # length-4 vector, i.e. one "sample" fed through the shared quantum
        # circuit. TorchLayer batches this automatically along dim 0.
        flat = compressed.permute(0, 2, 3, 1).reshape(B * H * W, N_QUBITS)  # (B*16, 4)

        # Angle embedding expects bounded inputs; squash with tanh * pi so
        # rotation angles stay in a sensible, non-wrapping range.
        flat = torch.tanh(flat) * torch.pi

        flat_cpu = flat.cpu()

        quantum_out = self.qlayer(flat_cpu)

        quantum_out = quantum_out.to(e4.device)

        # Reassemble back into the spatial grid.
        quantum_grid = quantum_out.reshape(B, H, W, N_QUBITS).permute(0, 3, 1, 2)  # (B,4,4,4)

        expanded = self.expand(quantum_grid)  # (B, 512, 4, 4)

        # Residual connection: quantum branch REFINES e4, it doesn't replace it.
        return e4 + expanded
