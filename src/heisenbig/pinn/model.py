"""Multilayer perceptron T_theta(x, t) shared by the PINN and the data-only baseline."""
from __future__ import annotations

import torch
from torch import nn


class Sine(nn.Module):
    def forward(self, z):
        return torch.sin(z)


ACTIVATIONS = {"tanh": nn.Tanh, "sin": Sine, "silu": nn.SiLU, "gelu": nn.GELU}


class MLP(nn.Module):
    """Fully connected network (x, t) -> T.

    Inputs are mapped affinely from the problem domain to [-1, 1] inside the model, so the
    network sees centred inputs whatever the domain. Activations must be smooth (twice
    differentiable) because the PDE loss uses T_xx; ReLU is therefore not offered.

    Weights use Xavier (Glorot) normal initialisation with the tanh gain; biases start at 0.
    """

    def __init__(self, hidden: int = 64, layers: int = 4, activation: str = "tanh",
                 x_bounds=(0.0, 1.0), t_bounds=(0.0, 1.0)):
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {sorted(ACTIVATIONS)}")
        if layers < 1 or hidden < 1:
            raise ValueError("need at least one hidden layer with one unit")
        self.hparams = dict(hidden=hidden, layers=layers, activation=activation,
                            x_bounds=tuple(map(float, x_bounds)), t_bounds=tuple(map(float, t_bounds)))
        act = ACTIVATIONS[activation]
        mods, width = [], 2
        for _ in range(layers):
            mods += [nn.Linear(width, hidden), act()]
            width = hidden
        mods.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*mods)
        self.register_buffer("lo", torch.tensor([x_bounds[0], t_bounds[0]]))
        self.register_buffer("hi", torch.tensor([x_bounds[1], t_bounds[1]]))
        gain = nn.init.calculate_gain("tanh") if activation == "tanh" else 1.0
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight, gain=gain)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """x, t: (N, 1) or (N,) tensors -> T: (N, 1)."""
        z = torch.cat([x.reshape(-1, 1), t.reshape(-1, 1)], dim=1)
        z = 2.0 * (z - self.lo) / (self.hi - self.lo) - 1.0
        return self.net(z)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
