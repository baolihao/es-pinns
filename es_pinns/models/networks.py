"""Fully connected networks with optional SIREN (sine) activations.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class SineActivation(nn.Module):
    """
    SIREN periodic activation function.

    Parameters
    ----------
    w0 : float
        Frequency scale.  w0=1.0 is the default; higher values shift
        the network's natural frequency upward.
    """

    def __init__(self, w0: float = 1.0) -> None:
        super().__init__()
        self.w0 = w0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.w0 * x)

    def extra_repr(self) -> str:
        return f"w0={self.w0}"


class DNN(nn.Module):
    """
    Fully-connected feed-forward network with optional SIREN activations.

    Parameters
    ----------
    layers : list[int]
        Layer widths including input and output, e.g.
        ``[2, 64, 64, 2*n_gen]``.
    use_siren : bool
        If True, use ``SineActivation``; otherwise use ``Tanh``.
    siren_w0 : float
        Frequency scale for SIREN activations.

    Examples
    --------
    >>> n_gen = 5
    >>> dnn = DNN([2, 64, 64, 64, 2*n_gen], use_siren=True, siren_w0=1.0)
    >>> x = torch.randn(32, 2)
    >>> dnn(x).shape
    torch.Size([32, 10])
    """

    def __init__(
        self,
        layers:    list[int],
        use_siren: bool  = False,
        siren_w0:  float = 1.0,
    ) -> None:
        super().__init__()

        assert len(layers) >= 2, "Need at least input + output layer."

        net = []
        for i in range(len(layers) - 1):
            linear = nn.Linear(layers[i], layers[i + 1])

            # SIREN weight initialisation (Sitzmann et al. 2020)
            if use_siren:
                if i == 0:
                    nn.init.uniform_(linear.weight,
                                     -1.0 / layers[i],
                                      1.0 / layers[i])
                else:
                    bound = np.sqrt(6.0 / layers[i]) / siren_w0
                    nn.init.uniform_(linear.weight, -bound, bound)
                nn.init.zeros_(linear.bias)

            net.append(linear)

            # Activation after every layer except the output
            if i < len(layers) - 2:
                if use_siren:
                    net.append(SineActivation(siren_w0))
                else:
                    net.append(nn.Tanh())

        self.net = nn.Sequential(*net)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
