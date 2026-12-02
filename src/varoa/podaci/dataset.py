"""Skup slika za trening, validaciju i test.

Raspored pravi ``python -m varoa.podaci.priprema`` (vidi ``data/README.md``)::

    <putanje.dataset>/
    ├── train/{bez_varoe,varoa}/*.jpg
    ├── val/{bez_varoe,varoa}/*.jpg
    └── test/{bez_varoe,varoa}/*.jpg
"""

from __future__ import annotations

from pathlib import Path

KLASE = ("bez_varoe", "varoa")      # indeks u ovoj listi = oznaka klase
DIJELOVI = ("train", "val", "test")


def ucitaj_skup(korijen: Path, dio: str, transformacija=None):
    """Vrati PyTorch Dataset za jedan dio skupa (``train``, ``val`` ili ``test``).

    Svaki element je ``(slika_tenzor, oznaka)``, gdje je oznaka indeks u ``KLASE``.
    """
    raise NotImplementedError
