"""Fuzija klasične grane (osobine boje i oblika) i CNN-a u konačnu odluku (#60).

Ulaz fuzije je tabela po slici: ime, oznaka, p_cnn + osobine iz klasične grane (#66).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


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
