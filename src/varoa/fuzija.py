"""Fuzija klasične grane (osobine boje i oblika) i CNN-a u konačnu odluku (#60).

Ulaz fuzije je tabela po slici: ime, oznaka, p_cnn + osobine iz klasične grane (#66).
"""

from __future__ import annotations

import argparse

from pathlib import Path

import pandas as pd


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

    Ulaz:
        korijen: putanje["dataset"]; dio: "val" (test samo jednom, na kraju).
        postavke: configs/klasicno.yaml; model_k: iz ``skor_mrlje.ucitaj_model``.
    Izlaz:
        tabela sa kolonama ime, skor_klasicno – redom kao u podjela.csv.
    """
    from tqdm import tqdm

    from varoa.klasicno.evaluacija import slike_dijela, ucitaj_sliku
    from varoa.klasicno.skor_mrlje import skor_slike

    redovi = []
    for ime, klasa in tqdm(slike_dijela(korijen, dio), desc="klasično", disable=not napredak):
        slika = ucitaj_sliku(korijen, dio, klasa, ime)
        redovi.append({"ime": ime, "skor_klasicno": skor_slike(slika, postavke, model_k)})
    return pd.DataFrame(redovi)


def spoji(cnn: pd.DataFrame, klasicno: pd.DataFrame) -> pd.DataFrame:
    """Jedna tabela po slici: ime, oznaka, p_cnn, skor_klasicno.

    Greška ako neka slika nedostaje u jednoj od tabela ili se ponavlja.
    """
    tabela = cnn.merge(klasicno, on="ime", how="inner", validate="one_to_one")
    if len(tabela) != len(cnn) or len(tabela) != len(klasicno):
        raise ValueError(f"Tabele se ne poklapaju: CNN {len(cnn)}, klasično {len(klasicno)}, "
                         f"zajedno {len(tabela)}.")
    return tabela

def pravilo_i(tabela: pd.DataFrame, prag_cnn: float, min_kandidata: int = 1) -> pd.Series:
    """Uzbuna (1) samo ako se obje grane slože: CNN kaže varoa I klasična grana nađe kandidata.

    Ulaz:
        tabela: kolone ``p_cnn`` i ``broj_kandidata`` (iz #66).
        prag_cnn: prag CNN-a (meta["prag"]); granica uključena, isto kao u metrike.py.
        min_kandidata: koliko kandidata klasična grana mora naći.
    Izlaz:
        0/1 za svaku sliku.
    """
    cnn_kaze = tabela["p_cnn"] >= prag_cnn
    klasicno_kaze = tabela["broj_kandidata"] >= min_kandidata
    return (cnn_kaze & klasicno_kaze).astype(int)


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
