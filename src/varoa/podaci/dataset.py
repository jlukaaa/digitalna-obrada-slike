"""Skup slika za trening, validaciju i test.

Raspored pravi ``python -m varoa.podaci.priprema`` (vidi ``data/README.md``)::

    <putanje.dataset>/
    ├── train/{bez_varoe,varoa}/*.jpg
    ├── val/{bez_varoe,varoa}/*.jpg
    └── test/{bez_varoe,varoa}/*.jpg
"""

from __future__ import annotations

from pathlib import Path
from collections import Counter
import torch
from torchvision.datasets import ImageFolder


KLASE = ("bez_varoe", "varoa")  # indeks u ovoj listi = oznaka klase
DIJELOVI = ("train", "val", "test")


def ucitaj_skup(korijen: Path, dio: str, transformacija=None):
    """Vrati PyTorch Dataset za jedan dio skupa (``train``, ``val`` ili ``test``).

    Svaki element je ``(slika_tenzor, oznaka)``, gdje je oznaka indeks u ``KLASE``.
    """
    folder = Path(korijen) / dio
    if not folder.is_dir():
        raise FileNotFoundError(f"Nema foldera {folder}. Pokreni prvo: python -m varoa.podaci.priprema")
    skup = ImageFolder(folder, transform=transformacija)

    if tuple(skup.classes) != KLASE:
        raise ValueError(f"Očekivane klase {KLASE}, a dobivene {skup.classes}")
    return skup


def tezine_klasa(skup):
    """Tezine za funkciju gubitka, obrnuto proporcionalne broju slika klase.
    Rjedja klasa (varoa) dobija vecu tezinu, pa greska na njoj vise "kosta" u treningu
    """

    brojac = Counter(skup.targets)
    ukupno = len(skup.targets)
    broj_klasa = len(KLASE)

    tezine = [ukupno / (broj_klasa * brojac[i]) for i in range(broj_klasa)]
    return torch.tensor(tezine, dtype=torch.float32)
