"""Snimanje i učitavanje istreniranog modela.

Modeli se čuvaju u ``putanje.modeli`` (van repoa) – ``.pt`` fajlovi nikad ne idu u git.
"""

from __future__ import annotations

from pathlib import Path

import torch

from varoa.model.arhitektura import napravi_model


def sacuvaj(model, putanja: Path, metapodaci: dict) -> None:
    """Snimi naučene težine zajedno sa podacima potrebnim za predikciju.

    Ulaz:
        model: istrenirana mreža.
        putanja: .pt fajl (folder se pravi ako ne postoji).
        metapodaci: rječnik sa bar "ime", "klase" i "velicina_slike";
            samo jednostavni tipovi (str, int, float, bool, list, dict), bez Path objekata.
    """
    putanja = Path(putanja)
    putanja.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"stanje": model.state_dict(), "metapodaci": metapodaci}, putanja)


def ucitaj(putanja: Path, uredjaj: str = "cpu"):
    """Učitaj model snimljen sa sacuvaj.

    Ulaz:
        putanja: .pt fajl.
        uredjaj: "cpu" ili "cuda".
    Izlaz:
        (model, metapodaci); model je na zadanom uređaju i u eval načinu (spreman za predikciju).
    """
    paket = torch.load(putanja, map_location=uredjaj, weights_only=True)
    meta = paket["metapodaci"]

    model = napravi_model(meta["ime"], broj_klasa=len(meta["klase"]), pretreniran=False)
    model.load_state_dict(paket["stanje"])
    model.to(uredjaj)
    model.eval()
    return model, meta
