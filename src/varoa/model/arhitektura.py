"""Neuronska mreža za klasifikaciju: varoa / bez varoe.

ResNet18 pretreniran na ImageNetu; zadnji sloj zamijenjen slojem sa ``broj_klasa`` izlaza
(transfer learning).
"""

from __future__ import annotations

from torch import nn
from torchvision import models


def napravi_model(ime: str = "resnet18", broj_klasa: int = 2, pretreniran: bool = True) -> nn.Module:
    """Pretrenirana mreža iz torchvision sa novim izlaznim slojem.

    Ulaz:
        ime: arhitektura; za sada samo "resnet18".
        broj_klasa: broj izlaza zadnjeg sloja (kod nas 2: bez_varoe, varoa).
        pretreniran: True = ImageNet težine; False = nasumične (za testove, bez preuzimanja).
    Izlaz:
        model (torch.nn.Module) koji za ulaz [N, 3, 224, 224] daje izlaz [N, broj_klasa].
    Greške:
        ValueError za nepoznato ime arhitekture.
    """
    if ime != "resnet18":
        raise ValueError(f"Nepoznata arhitektura: {ime!r}. Podržano: resnet18.")

    tezine = models.ResNet18_Weights.DEFAULT if pretreniran else None      # 1)
    model = models.resnet18(weights=tezine)
    model.fc = nn.Linear(model.fc.in_features, broj_klasa)                                         # 2) i 3)
    return model
