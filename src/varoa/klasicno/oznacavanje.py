"""Ručno označavanje grinja i grudvica polena za mjerenje boje (#51).

Upotreba (iz korijena repoa, sa aktivnim .venv)::

    python -m varoa.klasicno.oznacavanje --klasa varoa
    python -m varoa.klasicno.oznacavanje --klasa polen
    python -m varoa.klasicno.oznacavanje --ponisti      # obriši oznake zadnje slike

Slike:

- samo **train** dio (iz ``podjela.csv``), da val i test ostanu za biranje i provjeru praga;
- ``varoa``: slike klase ``varoa``; ``polen``: ``bez_varoe`` sa ``pollen = true`` u ``data.json``;
- redoslijed je nasumičan, ali uvijek isti (``seed = 42``), pa svako dobija iste slike.

U prozoru je normalizovana slika (``normalizuj``), uvećana radi lakšeg označavanja:

- mišem povuci pravougaonik **tijesno** oko grinje (ili grudvice polena), pa **Enter**;
- ako ih ima više, označi sve: svaki pravougaonik pa Enter;
- kad je slika gotova: **Esc**;
- ako na slici ništa ne označiš (Esc odmah): ``p`` = preskoči (grinja se ne vidi),
  ``q`` = kraj rada, bilo koja druga tipka = ponovo ista slika.

Svaka slika se odmah upisuje u ``<putanje.rezultati>/51_boja_varoe/oznake_lokalno.csv``
(van repoa, jer sadrži imena slika). Rad se može prekinuti i nastaviti: već pregledane
slike se preskaču. Za svaku klasu se staje kad je označeno ``--broj`` slika (30).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from varoa.podaci.priprema import FAJL_OZNAKA, FAJL_PODJELE, SEED

FOLDER = "51_boja_varoe"
FAJL = "oznake_lokalno.csv"
KOLONE = ["ime", "klasa", "status", "x", "y", "sirina", "visina"]
VRSTE = ("varoa", "polen")
OZNACENO, PRESKOCENO = "oznaceno", "preskoceno"
FOLDER_KLASE = {"varoa": "varoa", "polen": "bez_varoe"}   # gdje je slika u dataset/train/


def kandidati(podjela: list[dict], oznake: dict) -> dict[str, list[str]]:
    """Imena slika iz train dijela koje dolaze u obzir, po vrsti oznake.

    Ulaz:
        podjela: redovi ``podjela.csv`` ({"ime", "klasa", "dio"}).
        oznake: ``data.json`` ({ime: {"pollen": bool, ...}}).
    Izlaz:
        {"varoa": [...], "polen": [...]}, sortirano po imenu.
    """
    train = [r for r in podjela if r["dio"] == "train"]
    return {
        "varoa": sorted(r["ime"] for r in train if r["klasa"] == "varoa"),
        "polen": sorted(r["ime"] for r in train
                        if r["klasa"] == "bez_varoe" and oznake.get(r["ime"], {}).get("pollen")),
    }


def redoslijed(imena: list[str], seed: int = SEED) -> list[str]:
    """Nasumičan, ali ponovljiv redoslijed (ne zavisi od redoslijeda ulaza)."""
    imena = sorted(imena)
    random.Random(seed).shuffle(imena)
    return imena


def ucitaj_oznake(fajl: Path) -> list[dict]:
    """Redovi lokalnog fajla sa oznakama (prazna lista ako fajl ne postoji)."""
    if not Path(fajl).exists():
        return []
    with open(fajl, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def dodaj_oznake(fajl: Path, redovi: list[dict]) -> None:
    """Dopiši redove na kraj fajla (zaglavlje se piše samo kad je fajl nov)."""
    fajl = Path(fajl)
    nov = not fajl.exists()
    fajl.parent.mkdir(parents=True, exist_ok=True)
    with open(fajl, "a", newline="", encoding="utf-8") as f:
        pisac = csv.DictWriter(f, fieldnames=KOLONE)
        if nov:
            pisac.writeheader()
        pisac.writerows(redovi)


def ponisti_zadnju(fajl: Path) -> str | None:
    """Obriši sve redove zadnje pregledane slike. Vraća njeno ime (ili None ako nema oznaka)."""
    redovi = ucitaj_oznake(fajl)
    if not redovi:
        return None
    zadnja = redovi[-1]["ime"]
    ostali = [r for r in redovi if r["ime"] != zadnja]
    Path(fajl).unlink()
    if ostali:
        dodaj_oznake(fajl, ostali)
    return zadnja


def redovi_slike(ime: str, vrsta: str, okviri) -> list[dict]:
    """Redovi za jednu sliku: jedan po pravougaoniku, ili jedan "preskoceno" ako ih nema."""
    if len(okviri) == 0:
        return [{"ime": ime, "klasa": vrsta, "status": PRESKOCENO,
                 "x": "", "y": "", "sirina": "", "visina": ""}]
    return [{"ime": ime, "klasa": vrsta, "status": OZNACENO,
             "x": int(x), "y": int(y), "sirina": int(s), "visina": int(v)} for x, y, s, v in okviri]


def stanje(redovi: list[dict], vrsta: str) -> tuple[set[str], int, int]:
    """Za jednu vrstu: (pregledane slike, broj označenih slika, broj preskočenih slika)."""
    po_slici: dict[str, str] = {}
    for r in redovi:
        if r["klasa"] == vrsta:
            po_slici[r["ime"]] = r["status"]
    oznacenih = sum(s == OZNACENO for s in po_slici.values())
    return set(po_slici), oznacenih, len(po_slici) - oznacenih


def preostale(sve: list[str], redovi: list[dict], vrsta: str, broj: int, seed: int = SEED) -> list[str]:
    """Slike koje treba pregledati, redom, dok se ne označi ``broj`` slika.

    Vraća praznu listu ako je ``broj`` već dostignut.
    """
    pregledane, oznacenih, _ = stanje(redovi, vrsta)
    if oznacenih >= broj:
        return []
    return [ime for ime in redoslijed(sve, seed) if ime not in pregledane]


def iz_prikaza(okviri, uvecanje: int, oblik: tuple[int, int]) -> list[tuple[int, int, int, int]]:
    """Pravougaonici sa uvećane slike → pikseli originalne slike (odsječeni na rub slike)."""
    visina_slike, sirina_slike = oblik
    rezultat = []
    for x, y, s, v in okviri:
        x0, y0 = max(round(x / uvecanje), 0), max(round(y / uvecanje), 0)
        x1 = min(round((x + s) / uvecanje), sirina_slike)
        y1 = min(round((y + v) / uvecanje), visina_slike)
        if x1 > x0 and y1 > y0:
            rezultat.append((x0, y0, x1 - x0, y1 - y0))
    return rezultat


def _oznaci_sliku(slika_rgb, naslov: str, uvecanje: int):
    """Prozor sa slikom; vraća pravougaonike (u pikselima uvećane slike) ili "q"/"p"."""
    import cv2
    import numpy as np

    prikaz = cv2.resize(cv2.cvtColor(slika_rgb, cv2.COLOR_RGB2BGR), None,
                        fx=uvecanje, fy=uvecanje, interpolation=cv2.INTER_NEAREST)
    while True:
        okviri = cv2.selectROIs(naslov, prikaz, showCrosshair=False, fromCenter=False)
        okviri = np.asarray(okviri).reshape(-1, 4)
        okviri = [o for o in okviri.tolist() if o[2] > 0 and o[3] > 0]
        if okviri:
            return okviri
        pitanje = prikaz.copy()
        for i, tekst in enumerate(("Nista oznaceno.", "p = preskoci", "q = kraj", "drugo = ponovo")):
            cv2.putText(pitanje, tekst, (10, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow(naslov, pitanje)
        tipka = cv2.waitKey(0) & 0xFF
        if tipka in (ord("p"), ord("q")):
            return chr(tipka)


def oznacavaj(vrsta: str, broj: int, uvecanje: int) -> None:
    """Glavna petlja označavanja jedne vrste (varoa ili polen)."""
    import cv2
    import numpy as np
    from PIL import Image

    from varoa.klasicno.predobrada import normalizuj, ucitaj_postavke
    from varoa.konfiguracija import ucitaj_konfiguraciju

    cfg = ucitaj_konfiguraciju()
    dataset, izvor = cfg["putanje"]["dataset"], cfg["putanje"]["izvor"]
    fajl = cfg["putanje"]["rezultati"] / FOLDER / FAJL
    with open(dataset / FAJL_PODJELE, newline="", encoding="utf-8") as f:
        podjela = list(csv.DictReader(f))
    with open(izvor / FAJL_OZNAKA, encoding="utf-8") as f:
        oznake = json.load(f)
    normalizacija = ucitaj_postavke()["normalizacija"]

    sve = kandidati(podjela, oznake)[vrsta]
    redovi = ucitaj_oznake(fajl)
    _, oznacenih, preskocenih = stanje(redovi, vrsta)
    print(f"{vrsta}: {len(sve)} slika u train dijelu; označeno {oznacenih}/{broj}, preskočeno {preskocenih}.")
    print(f"Oznake: {fajl}")

    for ime in preostale(sve, redovi, vrsta, broj):
        with Image.open(dataset / "train" / FOLDER_KLASE[vrsta] / ime) as s:
            slika = normalizuj(np.asarray(s.convert("RGB")), normalizacija)
        naslov = f"{vrsta} {oznacenih + 1}/{broj} - Enter po pravougaoniku, Esc kad je slika gotova"
        odgovor = _oznaci_sliku(slika, naslov, uvecanje)
        cv2.destroyAllWindows()
        if odgovor == "q":
            print("Prekinuto; sljedeći put se nastavlja odavde.")
            break
        okviri = [] if odgovor == "p" else iz_prikaza(odgovor, uvecanje, slika.shape[:2])
        dodaj_oznake(fajl, redovi_slike(ime, vrsta, okviri))
        if okviri:
            oznacenih += 1
            print(f"  {oznacenih}/{broj}: oznaka na slici: {len(okviri)}")
        else:
            preskocenih += 1
            print(f"  preskočeno ({preskocenih})")
        if oznacenih >= broj:
            break

    print(f"{vrsta}: označeno {oznacenih}/{broj}, preskočeno {preskocenih}.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--klasa", choices=VRSTE, help="šta se označava")
    parser.add_argument("--broj", type=int, default=30, help="koliko slika označiti (default 30)")
    parser.add_argument("--uvecanje", type=int, default=3, help="koliko puta uvećati sliku u prozoru")
    parser.add_argument("--ponisti", action="store_true", help="obriši oznake zadnje pregledane slike")
    args = parser.parse_args(argv)

    if args.ponisti:
        from varoa.konfiguracija import ucitaj_konfiguraciju
        fajl = ucitaj_konfiguraciju()["putanje"]["rezultati"] / FOLDER / FAJL
        ime = ponisti_zadnju(fajl)
        print(f"Obrisane oznake slike {ime}." if ime else "Nema oznaka.")
        return
    if args.klasa is None:
        parser.error("navedi --klasa varoa ili --klasa polen")
    oznacavaj(args.klasa, args.broj, args.uvecanje)


if __name__ == "__main__":
    main()
