"""Treniranje CNN klasifikatora (ResNet18) za varoa / bez varoe.

Upotreba::

    python -m varoa.trening --config configs/trening.yaml
"""

import argparse
import csv
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from varoa.konfiguracija import KORIJEN_REPOA
from varoa.metrike import metrike
from varoa.model.arhitektura import napravi_model
from varoa.model.checkpoint import sacuvaj
from varoa.podaci.dataset import KLASE, tezine_klasa, ucitaj_skup
from varoa.podaci.transformacije import za_evaluaciju, za_trening


def postavi_seed(seed: int) -> None:
    """Isti seed → isti nasumični brojevi → isti rezultat pri ponovnom pokretanju."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def jedna_epoha(model, loader, kriterij, optimizator, uredjaj) -> float:
    """Jedan prolaz kroz sve slike treninga.

    Ulaz:
        model, loader (DataLoader za train), kriterij (funkcija gubitka), optimizator, uredjaj.
    Izlaz:
        prosječan gubitak po slici u ovoj epohi.
    """
    model.train()
    ukupno, broj = 0.0, 0
    for x, y in loader:
        x, y = x.to(uredjaj), y.to(uredjaj)
        gubitak = kriterij(model(x), y)
        optimizator.zero_grad()
        gubitak.backward()
        optimizator.step()
        ukupno += gubitak.item() * len(y)
        broj += len(y)
    return ukupno / broj


def predvidi_skup(model, loader, uredjaj) -> tuple[list[int], list[float]]:
    """Vjerovatnoća za varou za svaku sliku u skupu (bez učenja).

    Ulaz:
        model, loader (DataLoader za val ili test), uredjaj.
    Izlaz:
        (oznake, vjerovatnoce) – dvije liste iste dužine.
    """
    model.eval()
    oznake, vjerovatnoce = [], []
    with torch.no_grad():
        for x, y in loader:
            p = torch.softmax(model(x.to(uredjaj)), dim=1)[:, 1]
            vjerovatnoce += p.cpu().tolist()
            oznake += y.tolist()
    return oznake, vjerovatnoce


def treniraj(postavke: dict, putanje: dict, uredjaj: str | None = None, folder_toka: Path | None = None) -> Path:
    """Istreniraj model; najbolji po val F0.5 snimi u putanje["modeli"].

    Ulaz:
        postavke: configs/trening.yaml (model, podaci, trening).
        putanje: iz config_lokalno.yaml (koriste se "dataset" i "modeli").
        uredjaj: "cuda" ili "cpu"; bez njega cuda ako postoji.
        folder_toka: gdje ide CSV sa tokom treninga; bez njega results/ u repou.
    Izlaz:
        putanja do snimljenog najboljeg modela (.pt).
    """
    t = postavke["trening"]
    postavi_seed(t["seed"])
    uredjaj = uredjaj or ("cuda" if torch.cuda.is_available() else "cpu")
    velicina = postavke["podaci"]["velicina_slike"]
    radnici = t.get("radnici", 0)

    train = ucitaj_skup(putanje["dataset"], "train", za_trening(velicina))
    val = ucitaj_skup(putanje["dataset"], "val", za_evaluaciju(velicina))
    train_loader = DataLoader(train, batch_size=t["batch"], shuffle=True, num_workers=radnici)
    val_loader = DataLoader(val, batch_size=t["batch"], shuffle=False, num_workers=radnici)

    model = napravi_model(postavke["model"]["ime"], len(KLASE), postavke["model"]["pretreniran"]).to(uredjaj)
    kriterij = nn.CrossEntropyLoss(weight=tezine_klasa(train).to(uredjaj))
    optimizator = torch.optim.AdamW(model.parameters(), lr=t["lr"])

    oznaka = datetime.now().strftime("%Y%m%d_%H%M")              # npr. 20261206_1130
    putanja_modela = Path(putanje["modeli"]) / f"{postavke['model']['ime']}_{oznaka}.pt"
    tok, najbolji_f05 = [], -1.0

    for epoha in range(1, t["epohe"] + 1):
        gubitak = jedna_epoha(model, train_loader, kriterij, optimizator, uredjaj)
        oznake, vjerovatnoce = predvidi_skup(model, val_loader, uredjaj)
        m = metrike(oznake, vjerovatnoce, prag=0.5)
        tok.append({"epoha": epoha, "gubitak": round(gubitak, 4), "preciznost": round(m["preciznost"], 4),
                    "odziv": round(m["odziv"], 4), "f05": round(m["f05"], 4), "tp": m["tp"], "fp": m["fp"],
                    "fn": m["fn"], "tn": m["tn"]})

        napomena = ""
        if m["f05"] > najbolji_f05:
            najbolji_f05 = m["f05"]
            sacuvaj(model, putanja_modela, {
                "ime": postavke["model"]["ime"], "klase": list(KLASE), "velicina_slike": velicina,
                "pretreniran": postavke["model"]["pretreniran"], "epoha": epoha,
                "val_f05": m["f05"], "trening": dict(t),
            })
            napomena = "  ← najbolji, snimljen"
        print(f"epoha {epoha:2}/{t['epohe']}: gubitak {gubitak:.3f}  val P {m['preciznost']:.3f}  "
              f"R {m['odziv']:.3f}  F0.5 {m['f05']:.3f}{napomena}")

    folder_toka = Path(folder_toka) if folder_toka else KORIJEN_REPOA / "results"
    folder_toka.mkdir(parents=True, exist_ok=True)
    with open(folder_toka / f"trening_{oznaka}.csv", "w", newline="", encoding="utf-8") as f:
        pisac = csv.DictWriter(f, fieldnames=list(tok[0]))
        pisac.writeheader()
        pisac.writerows(tok)
    return putanja_modela


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/trening.yaml"))
    args = parser.parse_args(argv)

    from varoa.konfiguracija import ucitaj_konfiguraciju
    with open(args.config, encoding="utf-8") as f:
        postavke = yaml.safe_load(f)
    putanja = treniraj(postavke, ucitaj_konfiguraciju()["putanje"])
    print(f"\nNajbolji model: {putanja}")

if __name__ == "__main__":
    main()
