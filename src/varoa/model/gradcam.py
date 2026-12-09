"""Grad-CAM: gdje CNN gleda kad odlučuje "varoa".

Mape osobina poslije zadnjeg konvolucionog bloka (``layer4``, 512 mapa 7 × 7) saberu se,
svaka sa težinom koja kaže koliko utiče na odluku (prosječan gradijent). Rezultat je mapa
7 × 7: toplo = važno za odluku.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch


def naprijed_sa_mapama(model, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Isto što i ``model(x)`` za ResNet, ali vrati i mape osobina poslije ``layer4``.

    Ulaz:
        model: ResNet iz napravi_model / ucitaj.
        x: tenzor [N, 3, H, W].
    Izlaz:
        (mape [N, 512, h, w], izlaz [N, broj_klasa]).
    """
    x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
    x = model.layer4(model.layer3(model.layer2(model.layer1(x))))
    izlaz = model.fc(torch.flatten(model.avgpool(x), 1))
    return x, izlaz


def grad_cam(model, x: torch.Tensor, klasa: int = 1) -> tuple[np.ndarray, float]:
    """Grad-CAM mapa za jednu sliku.

    Ulaz:
        model: ResNet.
        x: tenzor [1, 3, H, W], npr. ``za_evaluaciju()(slika).unsqueeze(0)``.
        klasa: za koju klasu se pita (1 = varoa).
    Izlaz:
        (mapa h × w sa vrijednostima 0–1, vjerovatnoća te klase).
    """
    model.eval()
    x = x.to(next(model.parameters()).device)
    mape, izlaz = naprijed_sa_mapama(model, x)
    mape.retain_grad()
    model.zero_grad()
    izlaz[0, klasa].backward()

    vaznost = mape.grad[0].mean(dim=(1, 2))
    mapa = torch.relu((vaznost[:, None, None] * mape[0]).sum(0))
    mapa = (mapa / (mapa.max() + 1e-8)).detach().cpu().numpy()
    p = torch.softmax(izlaz, dim=1)[0, klasa].item()
    return mapa, p


def preklop(slika: np.ndarray, mapa: np.ndarray, providnost: float = 0.4) -> np.ndarray:
    """Obojena toplotna mapa preko slike.

    Ulaz:
        slika: RGB, uint8, oblik (visina, širina, 3).
        mapa: vrijednosti 0–1, bilo koje veličine (uvećava se na veličinu slike).
        providnost: udio mape u rezultatu (0 = samo slika, 1 = samo mapa).
    Izlaz:
        RGB, uint8, istog oblika kao slika.
    """
    visina, sirina = slika.shape[:2]
    m = cv2.resize(mapa.astype(np.float32), (sirina, visina))
    toplo = cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_JET)
    toplo = cv2.cvtColor(toplo, cv2.COLOR_BGR2RGB)
    return ((1 - providnost) * slika + providnost * toplo).astype(np.uint8)
