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
