"""Fuzija klasične grane (osobine boje i oblika) i CNN-a u konačnu odluku (#60).

Ulaz fuzije je tabela po slici: ime, oznaka, p_cnn + osobine iz klasične grane (#66).
"""

from __future__ import annotations

import argparse

from pathlib import Path

import pandas as pd

import numpy as np


FOLDER = "60_fuzija"          # u putanje.rezultati, van repoa (tabele sadrže imena slika)


def cnn_po_slici(model, meta: dict, korijen: Path, dio: str, uredjaj: str = "cpu") -> pd.DataFrame:
    """Vjerovatnoća varoe iz CNN-a za svaku sliku jednog dijela.

    Ulaz:
        model, meta: iz checkpoint.ucitaj(...).
        korijen: putanje["dataset"]; dio: "val" (test samo jednom, na kraju).
    Izlaz:
        tabela sa kolonama ime, oznaka (1 = varoa), p_cnn – redom kao u skupu.
    """
    from torch.utils.data import DataLoader

    from varoa.podaci.dataset import ucitaj_skup
    from varoa.podaci.transformacije import za_evaluaciju
    from varoa.trening import predvidi_skup

    skup = ucitaj_skup(korijen, dio, za_evaluaciju(meta["velicina_slike"]))
    loader = DataLoader(skup, batch_size=64, shuffle=False)
    oznake, p = predvidi_skup(model, loader, uredjaj)
    imena = [Path(putanja).name for putanja, _ in skup.samples]
    return pd.DataFrame({"ime": imena, "oznaka": oznake, "p_cnn": p})

def klasicno_po_slici(korijen: Path, dio: str, postavke: dict, model_k: dict,
                      napredak: bool = True) -> pd.DataFrame:
    """Skor varoe iz klasične grane (#92) za svaku sliku jednog dijela.

    Koristi ``klasicno.evaluacija.skorovi_dijela`` (#66), samo preimenuje kolonu za fuziju.

    Izlaz:
        tabela sa kolonama ime, skor_klasicno.
    """
    from varoa.klasicno.evaluacija import skorovi_dijela

    t = skorovi_dijela(korijen, dio, model_k, postavke, napredak=napredak)
    return t[["ime", "skor"]].rename(columns={"skor": "skor_klasicno"})

def spoji(cnn: pd.DataFrame, klasicno: pd.DataFrame) -> pd.DataFrame:
    """Jedna tabela po slici: ime, oznaka, p_cnn, skor_klasicno.

    Greška ako neka slika nedostaje u jednoj od tabela ili se ponavlja.
    """
    tabela = cnn.merge(klasicno, on="ime", how="inner", validate="one_to_one")
    if len(tabela) != len(cnn) or len(tabela) != len(klasicno):
        raise ValueError(f"Tabele se ne poklapaju: CNN {len(cnn)}, klasično {len(klasicno)}, "
                         f"zajedno {len(tabela)}.")
    return tabela

def prag_potvrde(tabela: pd.DataFrame, min_odziv: float = 0.95) -> float:
    """Najviši prag klasične grane pri kojem ona sama zadrži bar ``min_odziv`` varoa (bira se na val dijelu).

    U fuziji klasična grana služi kao potvrda: "na slici postoji mrlja koja liči na grinju".
    Prag se ne bira po najvećem odzivu fuzije (to bi dalo prag 0, tj. ignorisalo klasičnu granu).
    """
    skorovi = np.sort(tabela.loc[tabela["oznaka"] == 1, "skor_klasicno"].to_numpy())
    if len(skorovi) == 0:
        raise ValueError("Nema slika sa varoom: prag potvrde se ne može izabrati.")
    smije_izgubiti = int(np.floor((1 - min_odziv) * len(skorovi)))
    return float(skorovi[smije_izgubiti])


def pravilo_i(tabela: pd.DataFrame, prag_cnn: float, prag_klasicno: float) -> pd.Series:
    """Uzbuna (1) samo ako se obje grane slože: CNN kaže varoa I skor klasične grane je dovoljno visok.

    Granice su uključene (≥), isto kao u metrike.py.
    """
    cnn_kaze = tabela["p_cnn"] >= prag_cnn
    klasicno_kaze = tabela["skor_klasicno"] >= prag_klasicno
    return (cnn_kaze & klasicno_kaze).astype(int)

VAROA, NEMA, PROVJERI = "varoa", "nema varoe", "provjeri ručno"


def odluka(tabela: pd.DataFrame, prag_cnn: float, prag_klasicno: float,
           prag_sigurnog_cnn: float | None = None) -> pd.Series:
    """Tri odgovora: "varoa" kad se obje grane slože da jeste, "nema varoe" kad se slože da nije,
    a "provjeri ručno" kad se ne slažu.

    prag_sigurnog_cnn: ako je zadan, CNN ≥ tog praga je "varoa" i kad klasika kaže ne
        (samo u tom smjeru). None = isključeno (čista varijanta B).
    """
    if prag_sigurnog_cnn is not None and prag_sigurnog_cnn < prag_cnn:
        raise ValueError("prag_sigurnog_cnn mora biti ≥ prag_cnn.")
    cnn_kaze = tabela["p_cnn"] >= prag_cnn
    klasicno_kaze = tabela["skor_klasicno"] >= prag_klasicno
    rezultat = pd.Series(PROVJERI, index=tabela.index)
    rezultat[cnn_kaze & klasicno_kaze] = VAROA
    rezultat[~cnn_kaze & ~klasicno_kaze] = NEMA
    if prag_sigurnog_cnn is not None:
        rezultat[tabela["p_cnn"] >= prag_sigurnog_cnn] = VAROA
    return rezultat


def prag_slaganja(tabela: pd.DataFrame, prag_cnn: float, pragovi=None) -> float:
    """Prag klasične grane (bira se na val dijelu) uz koji je najmanje slika za ručnu provjeru."""
    if pragovi is None:
        pragovi = np.round(np.arange(0.05, 1.0, 0.01), 2)
    rucno = [int((odluka(tabela, prag_cnn, p) == PROVJERI).sum()) for p in pragovi]
    return float(pragovi[int(np.argmin(rucno))])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="CNN vjerovatnoće po slici za fuziju (val dio).")
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args(argv)

    import torch

    from varoa.konfiguracija import ucitaj_konfiguraciju
    from varoa.model.checkpoint import ucitaj

    putanje = ucitaj_konfiguraciju()["putanje"]
    uredjaj = "cuda" if torch.cuda.is_available() else "cpu"
    model, meta = ucitaj(args.model, uredjaj)
    tabela = cnn_po_slici(model, meta, putanje["dataset"], "val", uredjaj)

    folder = Path(putanje["rezultati"]) / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    tabela.to_csv(folder / "cnn_val.csv", index=False)
    print(f"{len(tabela)} slika, varoa {int(tabela['oznaka'].sum())} → {folder / 'cnn_val.csv'}")


if __name__ == "__main__":
    main()
