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
    ├── podjela.csv        ime, klasa, dio
    └── nepogodne.csv      ime, klasa, udio_tijela

Pravila:

- ``varoa``: ``varroa = true``
- ``bez_varoe``: bez varoe i bez osa (zdrave, sa polenom, hlade košnicu)
- izbacuje se: ``wasps = true`` (ose nisu pčele)
- izbacuje se: slika na kojoj tijelo pčele zauzima manje od ``kvalitet.min_udio_tijela``
  (``configs/klasicno.yaml``), npr. sklupčana pčela ili pčela na leđima; spisak ide u
  ``nepogodne.csv`` (van repoa, sadrži imena slika)

Podjela je stratifikovana (isti udio klasa u svakom dijelu) i ponovljiva:
isti ``seed`` daje istu podjelu na svakom računaru.

Upotreba::

    python -m varoa.podaci.priprema [--seed 42] [--prepisi] [--bez-provjere]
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
MAX_GRUPA = 20
PRAG_GRUPISANJA = 0.93
FOLDER_SLIKA = "images_300"
FAJL_OZNAKA = "data.json"
FAJL_PODJELE = "podjela.csv"
FAJL_NEPOGODNE = "nepogodne.csv"
FAJL_FIKSNO = "fiksno_train_76.csv"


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


def udio_tijela_slike(putanja: Path, postavke: dict) -> float:
    """Udio tijela pčele na slici: normalizacija i maska tijela iz klasične grane.

    Ulaz:
        putanja: slika.
        postavke: cijeli configs/klasicno.yaml (sekcije normalizacija i maska_tijela).
    Izlaz:
        broj od 0 do 1.
    """
    import numpy as np
    from PIL import Image

    from varoa.klasicno.predobrada import normalizuj
    from varoa.klasicno.tijelo import maska_tijela, udio_tijela

    with Image.open(putanja) as s:
        slika = np.asarray(s.convert("RGB"))
    p = postavke["normalizacija"]
    slika = normalizuj(slika, p)
    maska = maska_tijela(slika, p["referenca_pozadine"], **postavke["maska_tijela"])
    return udio_tijela(maska)


def pripremi(izvor: Path, cilj: Path, seed: int = SEED, prepisi: bool = False,
             postavke: dict | None = None, prag: float | None = PRAG_GRUPISANJA,
             max_grupa: int = MAX_GRUPA, fiksno_train=frozenset()) -> Counter:
    """Napravi ``cilj/{train,val,test}/{klasa}/`` i ``cilj/podjela.csv``.

    Slike koje su u ``data.json``, a nema ih u ``images_300``, preskaču se uz upozorenje.

    Ulaz:
        izvor: folder sa ``images_300/`` i ``data.json`` (``putanje.izvor``).
        cilj: folder pripremljenog skupa (``putanje.dataset``).
        seed: za ponovljivu podjelu.
        prepisi: obriši postojeću podjelu.
        postavke: cijeli ``configs/klasicno.yaml``; ako je zadan, izbacuju se slike sa
            premalom maskom tijela i zapisuju u ``nepogodne.csv``. ``None`` = bez provjere.
        prag: korelacija za skoro iste slike; ``None`` = bez grupisanja.
        max_grupa: veće grupe idu u train.
        fiksno_train: imena slika koje moraju u train (#51).
    Izlaz:
        broj slika po ``(dio, klasa)``.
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
    nedostaje, izbaceno, nepogodne = [], 0, []
    for ime, e in oznake.items():
        klasa = klasa_slike(e)
        putanja = izvor / FOLDER_SLIKA / ime
        if klasa is None:
            izbaceno += 1
        elif not putanja.is_file():
            nedostaje.append(ime)
        else:
            if postavke is not None:
                udio = udio_tijela_slike(putanja, postavke)
                if udio < postavke["kvalitet"]["min_udio_tijela"]:
                    nepogodne.append((ime, klasa, round(udio, 3)))
                    continue
            imena_po_klasi[klasa].append(ime)

    slike = sorted((ime, klasa) for klasa, spisak in imena_po_klasi.items() for ime in spisak)
    imena = [ime for ime, _ in slike]
    klase = [klasa for _, klasa in slike]

    grupe, parovi = grupe_slika([izvor / FOLDER_SLIKA / ime for ime in imena], prag)
    redovi = podijeli_po_grupama(imena, klase, grupe, seed=seed, max_grupa=max_grupa,
                                 fiksno_train=fiksno_train)
    curenje = parovi_izmedju_dijelova(parovi, [dio for _, _, dio in redovi])
    if curenje:
        raise RuntimeError(f"{curenje} parova skoro istih slika je u različitim dijelovima.")
    if prag is not None:
        from varoa.podaci.grupe import opis_grupa
        print(f"Grupe (korelacija ≥ {prag}): {opis_grupa(grupe, klase)}")

    for d in DIJELOVI:
        for k in KLASE:
            (cilj / d / k).mkdir(parents=True, exist_ok=True)
    for ime, klasa, dio in redovi:
        shutil.copy2(izvor / FOLDER_SLIKA / ime, cilj / dio / klasa / ime)

    with open(cilj / FAJL_PODJELE, "w", newline="", encoding="utf-8") as f:
        pisac = csv.writer(f)
        pisac.writerow(["ime", "klasa", "dio", "grupa"])
        pisac.writerows((ime, klasa, dio, int(g)) for (ime, klasa, dio), g in zip(redovi, grupe))

    if postavke is not None:
        with open(cilj / FAJL_NEPOGODNE, "w", newline="", encoding="utf-8") as f:
            pisac = csv.writer(f)
            pisac.writerow(["ime", "klasa", "udio_tijela"])
            pisac.writerows(sorted(nepogodne))
        po_klasi = Counter(klasa for _, klasa, _ in nepogodne)
        print(f"Izbačeno (tijelo < {postavke['kvalitet']['min_udio_tijela']:.0%} slike): {len(nepogodne)} "
              f"– " + ", ".join(f"{k} {po_klasi[k]}" for k in KLASE))

    if nedostaje:
        print(f"⚠️  {len(nedostaje)} slika iz {FAJL_OZNAKA} nema u {FOLDER_SLIKA}/ (preskočeno), npr. {nedostaje[0]}")
    print(f"Izbačeno (ose): {izbaceno}")
    print(f"Otisak podjele: {otisak_podjele(redovi)}  (mora biti isti na oba računara)")
    return Counter((dio, klasa) for _, klasa, dio in redovi)

def podijeli_po_grupama(imena: list[str], klase: list[str], grupe, udjeli=UDJELI, seed: int = SEED,
                        max_grupa: int = MAX_GRUPA, fiksno_train=frozenset()) -> list[tuple[str, str, str]]:
    """Stratifikovana podjela u kojoj cijela grupa skoro istih slika ide u isti dio (#76).

    - Grupa sa više od ``max_grupa`` slika, ili sa slikom iz ``fiksno_train``, ide u train.
    - Ostale grupe se, posebno za svaku klasu, nasumično poredaju (``seed``) i pune train,
      pa val, pa test, dok svaki dio ne dobije svoj udio slika te klase.
    - Klasa grupe je klasa većine njenih slika; svaka slika zadržava svoju oznaku.

    Ulaz:
        imena, klase, grupe: istim redom (grupe iz ``grupe_iz_parova``).
        fiksno_train: imena slika koje moraju u train (npr. označene u #51).
    Izlaz:
        lista ``(ime, klasa, dio)``, sortirana po imenu. Ne zavisi od redoslijeda ulaza.
    """
    if abs(sum(udjeli) - 1) > 1e-9:
        raise ValueError(f"Udjeli moraju davati zbir 1, a daju {sum(udjeli)}.")

    clanovi: dict[int, list[int]] = {}                       # grupa → indeksi njenih slika
    for k in sorted(range(len(imena)), key=lambda k: imena[k]):
        clanovi.setdefault(int(grupe[k]), []).append(k)

    def klasa_grupe(ks: list[int]) -> str:
        return Counter(klase[k] for k in ks).most_common(1)[0][0]

    rng = random.Random(seed)
    dio_grupe: dict[int, str] = {}
    for klasa in sorted(set(klase)):
        grupe_klase = sorted((g for g, ks in clanovi.items() if klasa_grupe(ks) == klasa),
                             key=lambda g: imena[clanovi[g][0]])      # stabilan redoslijed prije miješanja
        ukupno = sum(len(clanovi[g]) for g in grupe_klase)
        cilj_train = round(udjeli[0] * ukupno)
        cilj_val = round(udjeli[1] * ukupno)

        u_train, u_val, slobodne = 0, 0, []
        for g in grupe_klase:
            ks = clanovi[g]
            if len(ks) > max_grupa or any(imena[k] in fiksno_train for k in ks):
                dio_grupe[g] = "train"
                u_train += len(ks)
            else:
                slobodne.append(g)

        rng.shuffle(slobodne)
        for g in slobodne:
            n = len(clanovi[g])
            if u_train < cilj_train:
                dio_grupe[g] = "train"
                u_train += n
            elif u_val < cilj_val:
                dio_grupe[g] = "val"
                u_val += n
            else:
                dio_grupe[g] = "test"


    return sorted((imena[k], klase[k], dio_grupe[g]) for g, ks in clanovi.items() for k in ks)

def grupe_slika(putanje: list[Path], prag: float = PRAG_GRUPISANJA):
    """Grupe skoro istih slika: vektori → parovi sa korelacijom ≥ ``prag`` → povezane komponente.

    Ulaz:
        putanje: slike, redom.
        prag: ``None`` = bez grupisanja (svaka slika je svoja grupa; za testove bez pravih slika).
    Izlaz:
        (grupa za svaku sliku, parovi ili ``None``).
    """
    import numpy as np

    from varoa.podaci.duplikati import parovi_iznad_praga, vektori_slika
    from varoa.podaci.grupe import grupe_iz_parova

    if prag is None:
        return np.arange(len(putanje)), None
    parovi = parovi_iznad_praga(vektori_slika(putanje), prag)
    return grupe_iz_parova(len(putanje), zip(parovi["i"], parovi["j"])), parovi

def parovi_izmedju_dijelova(parovi, dijelovi: list[str]) -> int:
    """Koliko parova skoro istih slika je u različitim dijelovima. Poslije podjele po grupama mora biti 0."""
    import numpy as np

    if parovi is None or len(parovi) == 0:
        return 0
    d = np.asarray(dijelovi)
    return int((d[parovi["i"].to_numpy()] != d[parovi["j"].to_numpy()]).sum())


def ucitaj_fiksno_train(fajl: Path) -> frozenset[str]:
    """Imena slika iz CSV-a sa kolonom ``ime`` (npr. oznake iz #51); prazno ako fajla nema."""
    fajl = Path(fajl)
    if not fajl.is_file():
        return frozenset()
    with open(fajl, newline="", encoding="utf-8") as f:
        return frozenset(r["ime"] for r in csv.DictReader(f))

def fiksno_iz_51(fajl: Path, bez_51: bool = False) -> frozenset[str]:
    """Slike iz #51 koje moraju u train; greška ako fajla nema, osim ako je ``bez_51`` namjerno zadan."""
    fiksno = ucitaj_fiksno_train(fajl)
    if fiksno or bez_51:
        return fiksno
    raise FileNotFoundError(
        f"Nema {fajl}.\n"
        "To je zamrznut spisak slika iz #51 sa kojima je napravljena podjela (#94). Bez njega te slike "
        "mogu završiti u val/test, pa podjela nije zajednička (drugi otisak). Nabavi ga privatno ili "
        "pokreni sa --bez-51 ako to namjerno želiš."
    )

def otisak_podjele(redovi: list[tuple[str, str, str]]) -> str:
    """Kratak otisak podjele (12 znakova): isti otisak = ista podjela na oba računara."""
    import hashlib

    tekst = "".join(f"{ime},{klasa},{dio}\n" for ime, klasa, dio in redovi)
    return hashlib.sha256(tekst.encode("utf-8")).hexdigest()[:12]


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
    parser.add_argument("--bez-provjere", action="store_true", help="ne izbacuj slike sa premalom maskom tijela")
    parser.add_argument("--bez-51", action="store_true",
                        help="podjela bez fajla iz #51 – samo namjerno, to NIJE zajednička podjela")
    args = parser.parse_args(argv)

    from varoa.klasicno.oznacavanje import FOLDER
    from varoa.klasicno.predobrada import ucitaj_postavke
    from varoa.konfiguracija import ucitaj_konfiguraciju

    cfg = ucitaj_konfiguraciju()
    postavke = None if args.bez_provjere else ucitaj_postavke()

    fajl_51 = cfg["putanje"]["rezultati"] / FOLDER / FAJL_FIKSNO
    try:
        fiksno = fiksno_iz_51(fajl_51, args.bez_51)
    except FileNotFoundError as e:
        raise SystemExit(f"❌ {e}") from None
    if fiksno:
        print(f"Slike iz #51 (fiksno u train): {len(fiksno)}")
    else:
        print("⚠️  --bez-51: slike iz #51 nisu fiksirane u train; ovo NIJE zajednička podjela.")
    brojevi = pripremi(cfg["putanje"]["izvor"], cfg["putanje"]["dataset"], seed=args.seed, prepisi=args.prepisi,
                       postavke=postavke, fiksno_train=fiksno)
    ispisi_tabelu(brojevi)
    print(f"\nGotovo: {cfg['putanje']['dataset']}")


if __name__ == "__main__":
    main()
