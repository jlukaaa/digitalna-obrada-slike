"""Evaluacija klasične grane (boja + oblik) na val / test dijelu (#66).

Pravilo odluke: "varoa" ako slika ima bar ``min_kandidata`` kandidata koji prođu filtere
(boja → oblik). Metrike su iste kao za CNN (``varoa.metrike``): preciznost, odziv, F0.5, uz F1.

Upotreba (iz korijena repoa, sa aktivnim .venv)::

    python -m varoa.klasicno.evaluacija --dio val
    python -m varoa.klasicno.evaluacija --dio test        # samo JEDNOM, na kraju

Napravi tabelu po slici (ime, oznaka, broj_kandidata, povrsina_najboljeg, okruglost_najboljeg,
udio_boje_varoe) u ``<putanje.rezultati>/66_klasicno/osobine_<dio>.csv`` (van repoa, jer ima
imena slika) – to je ulaz za fuziju (#60) – i ispiše metrike za postavke iz configs/klasicno.yaml.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from varoa.klasicno.oblik import KLJUCEVI, mrlje, osobine_iz_kandidata, prolazi
from varoa.metrike import metrike
from varoa.podaci.priprema import FAJL_PODJELE

FOLDER = "66_klasicno"
VAROA = "varoa"


def slike_dijela(dataset: Path, dio: str) -> list[tuple[str, str]]:
    """(ime, klasa) za sve slike jednog dijela, redom kao u ``podjela.csv``."""
    with open(Path(dataset) / FAJL_PODJELE, newline="", encoding="utf-8") as f:
        return [(r["ime"], r["klasa"]) for r in csv.DictReader(f) if r["dio"] == dio]


def ucitaj_sliku(dataset: Path, dio: str, klasa: str, ime: str) -> np.ndarray:
    """Originalna RGB slika iz ``<dataset>/<dio>/<klasa>/<ime>``."""
    from PIL import Image

    with Image.open(Path(dataset) / dio / klasa / ime) as s:
        return np.asarray(s.convert("RGB"))


def mrlje_slike(slika: np.ndarray, postavke: dict, odsjaj: dict | None = None) -> tuple[list[dict], int, int]:
    """Sve mrlje maske boje (bez filtera oblika), pikseli maske boje i pikseli tijela.

    Ulaz:
        slika: originalna RGB slika.
        postavke: cijeli configs/klasicno.yaml.
        odsjaj: postavke uklanjanja odsjaja (kao sekcija ``odsjaj``); None = iz ``postavke``.
    Izlaz:
        (mrlje, boja_px, tijelo_px); filter oblika se primijeni kasnije (``osobine_za_filter``),
        da se ista slika ne obrađuje ponovo za svaku postavku filtera.
    """
    from varoa.klasicno.boja import maska_kandidata
    from varoa.klasicno.lokalni_izgled import ukloni_odsjaj
    from varoa.klasicno.predobrada import normalizuj
    from varoa.klasicno.tijelo import maska_tijela

    norm = postavke["normalizacija"]
    normalizovana = normalizuj(slika, norm)
    tijelo = maska_tijela(normalizovana, norm["referenca_pozadine"], **postavke["maska_tijela"])
    odsjaj = postavke.get("odsjaj") if odsjaj is None else odsjaj
    za_boju = normalizovana
    if odsjaj and odsjaj.get("ukljuceno"):
        za_boju = ukloni_odsjaj(normalizovana, **{k: v for k, v in odsjaj.items() if k != "ukljuceno"})
    boja = maska_kandidata(za_boju, tijelo, **postavke["boja_varoe"])
    return mrlje(boja), int((boja > 0).sum()), int((tijelo > 0).sum())


def osobine_za_filter(lista: list[dict], boja_px: int, tijelo_px: int, filter_oblika: dict) -> dict:
    """Osobine slike (``KLJUCEVI``) za zadani filter oblika, iz već izmjerenih mrlja."""
    return osobine_iz_kandidata([m for m in lista if prolazi(m, **filter_oblika)], boja_px, tijelo_px)


def osobine_dijela(dataset: Path, dio: str, postavke: dict | None = None, napredak: bool = True) -> pd.DataFrame:
    """Tabela po slici: ime, oznaka (1 = varoa), osobine iz ``osobine_slike`` (postavke iz configa).

    Ulaz:
        dataset: putanje["dataset"]; dio: "val" ili "test".
        postavke: cijeli configs/klasicno.yaml; None = učitaj.
    """
    from varoa.klasicno.predobrada import ucitaj_postavke

    if postavke is None:
        postavke = ucitaj_postavke()
    slike = slike_dijela(dataset, dio)
    redovi = []
    for i, (ime, klasa) in enumerate(slike, start=1):
        lista, boja_px, tijelo_px = mrlje_slike(ucitaj_sliku(dataset, dio, klasa, ime), postavke)
        redovi.append({"ime": ime, "oznaka": int(klasa == VAROA)}
                      | osobine_za_filter(lista, boja_px, tijelo_px, postavke["oblik"]))
        if napredak and i % 100 == 0:
            print(f"  {i}/{len(slike)}")
    return pd.DataFrame(redovi, columns=["ime", "oznaka", *KLJUCEVI])


def metrike_klasicne(oznake, broj_kandidata, min_kandidata: int = 1) -> dict:
    """Metrike pravila "varoa ako ima bar ``min_kandidata`` kandidata" (+ F1 uz F0.5 iz ``metrike``)."""
    m = metrike(list(oznake), list(broj_kandidata), prag=min_kandidata)
    p, r = m["preciznost"], m["odziv"]
    m["f1"] = 2 * p * r / (p + r) if p + r > 0 else 0.0
    m["min_kandidata"] = m.pop("prag")
    return m


def izaberi_postavku(tabela: pd.DataFrame, min_preciznost: float = 0.95) -> tuple[pd.Series, bool]:
    """Postavka po pravilu projekta: preciznost ≥ ``min_preciznost`` uz najveći odziv.

    Kod jednakog odziva veća preciznost, pa prva u tabeli (tabela je poredana od jednostavnije).
    Ako nijedna ne dostiže ``min_preciznost``: najveći F0.5 (pa veća preciznost, pa prva).

    Izlaz:
        (izabrani red, da li je uslov preciznosti dostignut).
    """
    if tabela.empty:
        raise ValueError("Prazna tabela postavki.")
    redoslijed = tabela.assign(_red=range(len(tabela)))
    ok = redoslijed[redoslijed["preciznost"] >= min_preciznost]
    if not ok.empty:
        return ok.sort_values(["odziv", "preciznost", "_red"], ascending=[False, False, True]).iloc[0], True
    return redoslijed.sort_values(["f05", "preciznost", "_red"], ascending=[False, False, True]).iloc[0], False


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Osobine klasične grane po slici i metrike (val / test).")
    parser.add_argument("--dio", choices=("val", "test"), required=True)
    args = parser.parse_args(argv)

    from varoa.konfiguracija import ucitaj_konfiguraciju

    putanje = ucitaj_konfiguraciju()["putanje"]
    if args.dio == "test":
        print("⚠️  Test dio: pokreće se samo JEDNOM, sa postavkama izabranim na val dijelu.")
    tabela = osobine_dijela(putanje["dataset"], args.dio)
    folder = Path(putanje["rezultati"]) / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    fajl = folder / f"osobine_{args.dio}.csv"
    tabela.to_csv(fajl, index=False)
    m = metrike_klasicne(tabela["oznaka"], tabela["broj_kandidata"])
    print(f"{args.dio}: {len(tabela)} slika → {fajl}")
    print(f"P {m['preciznost']:.3f}  R {m['odziv']:.3f}  F0.5 {m['f05']:.3f}  F1 {m['f1']:.3f}  "
          f"(tp {m['tp']}, fp {m['fp']}, fn {m['fn']}, tn {m['tn']})")


if __name__ == "__main__":
    main()
