"""Skup slika za trening, validaciju i test.

Raspored pravi ``python -m varoa.podaci.priprema`` (vidi ``data/README.md``)::

    <putanje.dataset>/
    ├── train/{bez_varoe,varoa}/*.jpg
    ├── val/{bez_varoe,varoa}/*.jpg
    └── test/{bez_varoe,varoa}/*.jpg
"""

from __future__ import annotations
from collections import Counter
from pathlib import Path


KLASE = ("bez_varoe", "varoa")  # indeks u ovoj listi = oznaka klase
DIJELOVI = ("train", "val", "test")


def ucitaj_skup(korijen: Path, dio: str, transformacija=None):
    """Vrati PyTorch Dataset za jedan dio skupa (``train``, ``val`` ili ``test``).

    Svaki element je ``(slika_tenzor, oznaka)``, gdje je oznaka indeks u ``KLASE``.
        Ulaz:
        korijen: folder pripremljenog skupa (putanje.dataset).
        dio: "train", "val" ili "test".
        transformacija: npr. za_trening() ili za_evaluaciju(); bez nje slike ostaju PIL.
    Izlaz:
        torchvision ImageFolder; elementi su (slika, oznaka).
    Greške:
        FileNotFoundError ako folder ne postoji, ValueError ako klase nisu KLASE.
    """
    from torchvision.datasets import ImageFolder

    folder = Path(korijen) / dio
    if not folder.is_dir():
        raise FileNotFoundError(f"Nema foldera {folder}. Pokreni prvo: python -m varoa.podaci.priprema")
    skup = ImageFolder(folder, transform=transformacija)

    if tuple(skup.classes) != KLASE:
        raise ValueError(f"Očekivane klase {KLASE}, a dobivene {skup.classes}")
    return skup


def tezine_klasa(skup):
    """Težine klasa za funkciju gubitka, obrnuto proporcionalne broju slika klase.

    Rjeđa klasa (varoa) dobija veću težinu, pa greška na njoj više "košta" u treningu.

    Ulaz:
        skup: Dataset iz ucitaj_skup (koristi se samo skup.targets).
    Izlaz:
        torch.Tensor dužine len(KLASE); težina klase i je
        ukupno / (broj_klasa * broj_slika_klase_i).
    """
    import torch

    brojac = Counter(skup.targets)
    ukupno = len(skup.targets)
    broj_klasa = len(KLASE)

    tezine = [ukupno / (broj_klasa * brojac[i]) for i in range(broj_klasa)]
    return torch.tensor(tezine, dtype=torch.float32)
