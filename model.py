"""
model.py
Autorska sieć splotowa CustomHistologyCNN bez warstwy AdaptiveAvgPool2d((1, 1)).
Udostępnia:
- extract_flatten(x)       -> wektor cech po spłaszczeniu h [B, 4096],
- forward_from_flatten(h)  -> surowe logity klas [B, 2],
- get_first_head_weight()  -> macierz W_1 [32, 4096] pierwszej warstwy głowy MLP.
"""

from __future__ import annotations

from typing import Sequence, Tuple, Union

import torch
import torch.nn as nn


class CustomHistologyCNN(nn.Module):
    def __init__(
        self,
        image_size: Union[int, Tuple[int, int]] = 128,
        conv_channels: Sequence[int] = (32, 64, 128, 64),
        mlp_dim: int = 32,
        num_classes: int = 2,
        dropout_p: float = 0.3,
    ) -> None:
        super().__init__()
        if isinstance(image_size, int):
            self.image_size = (image_size, image_size)
        else:
            self.image_size = (int(image_size[0]), int(image_size[1]))

        self.conv_channels = [int(c) for c in conv_channels]
        self.mlp_dim = int(mlp_dim)
        self.num_classes = int(num_classes)
        self.dropout_p = float(dropout_p)

        layers = []
        in_ch = 3
        for out_ch in self.conv_channels:
            layers.extend([
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
            ])
            in_ch = out_ch

        self.conv_blocks = nn.Sequential(*layers)
        self.flatten = nn.Flatten(start_dim=1)

        with torch.no_grad():
            dummy = torch.zeros(1, 3, self.image_size[0], self.image_size[1])
            self.flat_dim = int(self.flatten(self.conv_blocks(dummy)).shape[1])

        self.first_head_linear = nn.Linear(self.flat_dim, self.mlp_dim)
        self.classifier = nn.Sequential(
            self.first_head_linear,
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.dropout_p),
            nn.Linear(self.mlp_dim, self.num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def extract_flatten(self, x: torch.Tensor) -> torch.Tensor:
        return self.flatten(self.conv_blocks(x))

    def forward_from_flatten(self, h: torch.Tensor) -> torch.Tensor:
        return self.classifier(h)

    def get_first_head_weight(self) -> torch.Tensor:
        return self.first_head_linear.weight.detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_from_flatten(self.extract_flatten(x))


if __name__ == "__main__":
    net = CustomHistologyCNN().eval()
    sample = torch.randn(4, 3, 128, 128)
    with torch.no_grad():
        h = net.extract_flatten(sample)
        out = net(sample)
    print(
        f"Parametry: {sum(p.numel() for p in net.parameters()):,} | "
        f"Flatten: {tuple(h.shape)} | W_1: {tuple(net.get_first_head_weight().shape)} | Wyjście: {tuple(out.shape)}"
    )