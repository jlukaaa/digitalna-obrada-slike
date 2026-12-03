"""Priprema skupa za učenje iz BeeAlarmed dataseta.

Ulaz (``putanje.izvor``)::

    bee_dataset/
    ├── images_300/*.jpeg
    └── data.json          {"<ime slike>": {"varroa": bool, "pollen": bool,
                                            "wasps": bool, "cooling": bool}, ...}

Izlaz (``putanje.dataset``)::

    dataset/
    ├── train/{bez_varoe,varoa}/
    ├── val/{bez_varoe,varoa}/
    ├── test/{bez_varoe,varoa}/
    └── podjela.csv        ime, klasa, dio

Pravila:

- ``varoa``: ``varroa = true``
- ``bez_varoe``: bez varoe i bez osa (zdrave, sa polenom, hlade košnicu)
- izbacuje se: ``wasps = true`` (ose nisu pčele)

Podjela je stratifikovana (isti udio klasa u svakom dijelu) i ponovljiva:
isti ``seed`` daje istu podjelu na svakom računaru.

Upotreba::

    python -m varoa.podaci.priprema [--seed 42] [--prepisi]
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from collections import Counter
from pathlib import Path

from varoa.podaci.dataset import DIJELOVI, KLASE

UDJELI = (0.70, 0.15, 0.15)     # train, val, test
SEED = 42
FOLDER_SLIKA = "images_300"
FAJL_OZNAKA = "data.json"
FAJL_PODJELE = "podjela.csv"


def klasa_slike(oznake: dict) -> str | None:
    """Klasa za jednu sliku iz ``data.json``, ili ``None`` ako se slika izbacuje."""
    if oznake.get("wasps"):
        return None
    return "varoa" if oznake.get("varroa") else "bez_varoe"


def podijeli(imena_po_klasi: dict[str, list[str]], udjeli=UDJELI, seed: int = SEED) -> list[tuple[str, str, str]]:
    """Stratifikovana podjela: svaka klasa se posebno dijeli po ``udjeli``.

    Vraća listu ``(ime, klasa, dio)``, sortiranu po imenu.
    """
    if abs(sum(udjeli) - 1) > 1e-9:
        raise ValueError(f"Udjeli moraju davati zbir 1, a daju {sum(udjeli)}.")
    rng = random.Random(seed)
    redovi = []
    for klasa in sorted(imena_po_klasi):
        imena = sorted(imena_po_klasi[klasa])   # sortiranje: ista podjela bez obzira na redoslijed u JSON-u
        rng.shuffle(imena)
        n_train = round(udjeli[0] * len(imena))
        n_val = round(udjeli[1] * len(imena))
        granice = {"train": imena[:n_train],
                   "val": imena[n_train:n_train + n_val],
                   "test": imena[n_train + n_val:]}
        for dio, dio_imena in granice.items():
            redovi += [(ime, klasa, dio) for ime in dio_imena]
    return sorted(redovi)


def pripremi(izvor: Path, cilj: Path, seed: int = SEED, prepisi: bool = False) -> Counter:
    """Napravi ``cilj/{train,val,test}/{klasa}/`` i ``cilj/podjela.csv``.

    Slike koje su u ``data.json``, a nema ih u ``images_300``, preskaču se uz upozorenje.
    Vraća broj slika po ``(dio, klasa)``.
    """
    izvor, cilj = Path(izvor), Path(cilj)
    with open(izvor / FAJL_OZNAKA, encoding="utf-8") as f:
        oznake = json.load(f)

    postojeci = [d for d in DIJELOVI if (cilj / d).exists()]
    if postojeci and not prepisi:
        raise FileExistsError(
            f"U {cilj} već postoji {', '.join(postojeci)}. Pokreni sa --prepisi za novu podjelu."
        )
    for d in postojeci:
        shutil.rmtree(cilj / d)

    imena_po_klasi: dict[str, list[str]] = {k: [] for k in KLASE}
    nedostaje, izbaceno = [], 0
    for ime, e in oznake.items():
        klasa = klasa_slike(e)
        if klasa is None:
            izbaceno += 1
        elif not (izvor / FOLDER_SLIKA / ime).is_file():
            nedostaje.append(ime)
        else:
            imena_po_klasi[klasa].append(ime)

    redovi = podijeli(imena_po_klasi, seed=seed)

    for d in DIJELOVI:
        for k in KLASE:
            (cilj / d / k).mkdir(parents=True, exist_ok=True)
    for ime, klasa, dio in redovi:
        shutil.copy2(izvor / FOLDER_SLIKA / ime, cilj / dio / klasa / ime)

    with open(cilj / FAJL_PODJELE, "w", newline="", encoding="utf-8") as f:
        pisac = csv.writer(f)
        pisac.writerow(["ime", "klasa", "dio"])
        pisac.writerows(redovi)

    if nedostaje:
        print(f"⚠️  {len(nedostaje)} slika iz {FAJL_OZNAKA} nema u {FOLDER_SLIKA}/ (preskočeno), npr. {nedostaje[0]}")
    print(f"Izbačeno (ose): {izbaceno}")
    return Counter((dio, klasa) for _, klasa, dio in redovi)


def ispisi_tabelu(brojevi: Counter) -> None:
    print(f"\n{'dio':<6}" + "".join(f"{k:>11}" for k in KLASE) + f"{'ukupno':>9}")
    for d in DIJELOVI:
        red = [brojevi[(d, k)] for k in KLASE]
        print(f"{d:<6}" + "".join(f"{n:>11}" for n in red) + f"{sum(red):>9}")
    ukupno = [sum(brojevi[(d, k)] for d in DIJELOVI) for k in KLASE]
    print(f"{'ukupno':<6}" + "".join(f"{n:>11}" for n in ukupno) + f"{sum(ukupno):>9}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Podjela BeeAlarmed slika na train/val/test.")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--prepisi", action="store_true", help="obriši postojeću podjelu i napravi novu")
    args = parser.parse_args(argv)

    from varoa.konfiguracija import ucitaj_konfiguraciju
    cfg = ucitaj_konfiguraciju()
    brojevi = pripremi(cfg["putanje"]["izvor"], cfg["putanje"]["dataset"], seed=args.seed, prepisi=args.prepisi)
    ispisi_tabelu(brojevi)
    print(f"\nGotovo: {cfg['putanje']['dataset']}")


if __name__ == "__main__":
    main()
