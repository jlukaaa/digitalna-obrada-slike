"""Predikcija za jednu sliku pčele, sa pragom upisanim u model tokom evaluacije.

Upotreba::

    python -m varoa.predikcija --model <putanja do .pt> slika1.png slika2.png
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

from varoa.podaci.dataset import KLASE
from varoa.podaci.transformacije import za_evaluaciju

import yaml

from varoa.konfiguracija import KORIJEN_REPOA

import cv2
import numpy as np

PODRAZUMIJEVANI_PRAG = 0.5
FAJL_FUZIJE = KORIJEN_REPOA / "configs" / "fuzija.yaml"

@dataclass
class Rezultat:
    klasa: str            # "varoa" ili "bez_varoe"
    vjerovatnoca: float   # vjerovatnoća za varou, 0..1
    prag: float           # prag koji je korišten


def predvidi(slika: Image.Image | str | Path, model, meta: dict) -> Rezultat:
    """Klasifikuj jednu sliku pčele.

    Ulaz:
        slika: PIL slika ili putanja do nje.
        model, meta: iz checkpoint.ucitaj(...).
    Izlaz:
        Rezultat; prag je meta["prag"], a ako model nije evaluiran, 0.5.
    """
    if not isinstance(slika, Image.Image):
        slika = Image.open(slika)
    slika = slika.convert("RGB")

    uredjaj = next(model.parameters()).device
    transformacija = za_evaluaciju(meta["velicina_slike"])
    x = transformacija(slika).unsqueeze(0).to(uredjaj)

    model.eval()
    with torch.no_grad():
        p = torch.softmax(model(x), dim=1)[0, 1].item()

    prag = meta.get("prag", PODRAZUMIJEVANI_PRAG)
    klasa = KLASE[1] if p >= prag else KLASE[0]
    return Rezultat(klasa, p, prag)

@dataclass
class Modeli:
    """Sve što treba za analizu jedne pčele; učitava se jednom, pri pokretanju interfejsa."""
    cnn: torch.nn.Module
    meta: dict                 # metapodaci CNN-a; meta["prag"] upisan u evaluaciji (#86)
    klasicno: dict             # model klasične grane (#92), iz klasicno_model.json
    postavke_klasicno: dict    # configs/klasicno.yaml
    fuzija: dict               # configs/fuzija.yaml


def ucitaj_modele(putanje: dict | None = None, uredjaj: str | None = None) -> Modeli:
    """CNN, klasična grana i postavke fuzije; imena modela iz configs/fuzija.yaml, folder iz putanje.modeli."""
    from varoa.klasicno.predobrada import ucitaj_postavke
    from varoa.klasicno.skor_mrlje import ucitaj_model
    from varoa.konfiguracija import ucitaj_konfiguraciju
    from varoa.model.checkpoint import ucitaj

    putanje = putanje or ucitaj_konfiguraciju()["putanje"]
    uredjaj = uredjaj or ("cuda" if torch.cuda.is_available() else "cpu")
    with open(FAJL_FUZIJE, encoding="utf-8") as f:
        fuzija = yaml.safe_load(f)

    cnn, meta = ucitaj(Path(putanje["modeli"]) / fuzija["model_cnn"], uredjaj)
    if "prag" not in meta:
        raise ValueError("CNN model nema prag – prvo pokreni: python -m varoa.evaluacija --model <.pt>")
    klasicno = ucitaj_model(Path(putanje["modeli"]) / fuzija["model_klasicno"])
    return Modeli(cnn, meta, klasicno, ucitaj_postavke(), fuzija)

@dataclass
class Analiza:
    """Rezultat za jednu pčelu (slika u BeeAlarmed formatu)."""
    p_cnn: float               # vjerovatnoća varoe iz CNN-a
    skor_klasicno: float       # skor varoe iz klasične grane (najveći skor mrlje)
    odluka: str                # "varoa" / "nema varoe" / "provjeri ručno" (fuzija.odluka)
    udio_tijela: float         # udio slike koji zauzima tijelo pčele (maska klasične grane)
    pogodna: bool              # udio_tijela ≥ min_udio_tijela (configs/klasicno.yaml)
    kandidati: list[dict]      # mrlje klasične grane: {"skor", "okvir": (x, y, w, h)}, najjači prvi


def analiziraj_pcelu(slika: np.ndarray, modeli: Modeli) -> Analiza:
    """CNN + klasična grana + odluka fuzije za jednu sliku pčele (RGB uint8, BeeAlarmed format)."""
    import pandas as pd

    from varoa.fuzija import odluka
    from varoa.klasicno.skor_mrlje import koraci_skora

    p_cnn = predvidi(Image.fromarray(slika), modeli.cnn, modeli.meta).vjerovatnoca
    k = koraci_skora(slika, modeli.postavke_klasicno, modeli.klasicno)

    f = modeli.fuzija
    tabela = pd.DataFrame({"p_cnn": [p_cnn], "skor_klasicno": [k["skor"]]})
    o = odluka(tabela, modeli.meta["prag"], f["prag_klasicno"], f["prag_sigurnog_cnn"]).iloc[0]

    udio = float((k["tijelo"] > 0).mean())
    kandidati = sorted(
        ({"skor": m["skor"], "okvir": tuple(int(v) for v in cv2.boundingRect(m["pikseli"].astype(np.uint8)))}
         for m in k["mrlje"]),
        key=lambda c: c["skor"], reverse=True,
    )
    minimum = modeli.postavke_klasicno["kvalitet"]["min_udio_tijela"]
    return Analiza(p_cnn, k["skor"], o, udio, pogodna=udio >= minimum, kandidati=kandidati)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("slike", type=Path, nargs="+")
    args = parser.parse_args(argv)

    from varoa.model.checkpoint import ucitaj
    model, meta = ucitaj(args.model, "cuda" if torch.cuda.is_available() else "cpu")
    for putanja in args.slike:
        r = predvidi(putanja, model, meta)
        print(f"{putanja.name:<40} {r.klasa:<10} p={r.vjerovatnoca:.3f} (prag {r.prag:.3f})")


if __name__ == "__main__":
    main()
