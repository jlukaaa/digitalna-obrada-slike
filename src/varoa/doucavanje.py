"""Doučavanje CNN-a na našim pčelama iz košnice (#117).

    python -m varoa.doucavanje --model <resnet18_....pt> --varijanta fc
    python -m varoa.doucavanje --model <resnet18_....pt> --varijanta layer4

Uči na mješavini BeeAlarmed train + naši izrezi (train dio iz podjela_kosnica.csv, lokalno).
Najbolja epoha i prag se biraju na NAŠEM val dijelu; BeeAlarmed val se samo prati.
Test (Košnica 6) se ovdje ne dira – to radi procjena, jednom, na kraju.
"""

from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from varoa.konfiguracija import KORIJEN_REPOA
from varoa.metrike import izaberi_prag, metrike
from varoa.model.checkpoint import sacuvaj, ucitaj
from varoa.podaci.dataset import ucitaj_skup
from varoa.podaci.transformacije import za_evaluaciju, za_trening
from varoa.trening import postavi_seed, predvidi_skup

VARIJANTE = ("fc", "layer4")
NASTAVAK = "_prevod.png"


def nadji_izreze(folder: Path) -> dict[str, Path]:
    """Ime izreza -> putanja do prevedene slike (traži u svim podfolderima odluka)."""
    return {f.name[:-len(NASTAVAK)]: f for f in Path(folder).rglob(f"*{NASTAVAK}")}   # ime bez "_prevod.png"


class SkupKosnice(Dataset):
    """Naše prevedene pčele iz jednog dijela podjele; elementi su (slika, oznaka) kao u ucitaj_skup."""

    def __init__(self, podjela: pd.DataFrame, izrezi: dict[str, Path], transformacija=None):
        nedostaju = sorted(set(podjela.izrez) - set(izrezi))
        if nedostaju:
            raise FileNotFoundError(f"nema prevedene slike za {len(nedostaju)} izreza, npr. {nedostaju[0]}")
        self.putanje = [izrezi[i] for i in podjela.izrez]
        self.targets = [int(o) for o in podjela.oznaka]
        self.transformacija = transformacija

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, i):
        slika = Image.open(self.putanje[i]).convert("RGB")
        if self.transformacija:
            slika = self.transformacija(slika)
        return slika, self.targets[i]


def mjesavina(beealarmed: Dataset, kosnica: SkupKosnice, ponavljanje: int) -> tuple[ConcatDataset, list[int]]:
    """BeeAlarmed + naše pčele ponovljene `ponavljanje` puta (naših je ~13 puta manje); vraća i sve oznake."""
    skup = ConcatDataset([beealarmed] + [kosnica] * ponavljanje)
    return skup, list(beealarmed.targets) + list(kosnica.targets) * ponavljanje


def tezine(oznake: list[int]) -> torch.Tensor:
    """Težine klasa obrnuto proporcionalne broju primjera (kao tezine_klasa u dataset.py)."""
    broj = torch.bincount(torch.tensor(oznake), minlength=2).float()
    return len(oznake) / (2 * broj)


def zamrzni(model: nn.Module, varijanta: str) -> list[nn.Module]:
    """Sve zamrzni osim slojeva koji se doučavaju; vraća te slojeve."""
    if varijanta not in VARIJANTE:
        raise ValueError(f"nepoznata varijanta {varijanta!r}, moguće: {VARIJANTE}")
    for p in model.parameters():
        p.requires_grad = False
    uce = [model.fc] if varijanta == "fc" else [model.layer4, model.fc]
    for sloj in uce:
        for p in sloj.parameters():
            p.requires_grad = True
    return uce


def nacin_ucenja(model: nn.Module, uce: list[nn.Module]) -> None:
    """Zamrznuti dio ostaje u eval načinu – inače BatchNorm mijenja svoje prosjeke iako je 'zamrznut'."""
    model.eval()
    for sloj in uce:
        sloj.train()


def najbolja_f05(oznake, vjerovatnoce) -> float:
    """Najveća F0.5 preko svih pragova – za izbor epohe, nezavisno od praga."""
    return max(metrike(oznake, vjerovatnoce, p)["f05"] for p in sorted(set(vjerovatnoce)))


def prag_kosnice(oznake, vjerovatnoce, min_preciznost: float = 0.95) -> dict:
    """Kao za BeeAlarmed: najveći odziv uz P >= min_preciznost; ako takvog nema, prag sa najvećom F0.5."""
    izbor = izaberi_prag(oznake, vjerovatnoce, min_preciznost)
    if izbor is not None:
        return {**izbor, "pravilo": f"P >= {min_preciznost}"}
    najbolji = max((metrike(oznake, vjerovatnoce, p) for p in sorted(set(vjerovatnoce))), key=lambda m: m["f05"])
    return {**najbolji, "pravilo": "max F0.5"}


def doucaj(model, train_loader, val_loader, kriterij, varijanta: str, epohe: int, lr: float, uredjaj: str,
           beealarmed_val_loader=None) -> tuple[nn.Module, list[dict]]:
    """Doučavanje; vraća model iz najbolje epohe (po F0.5 na našem val dijelu) i tok po epohama."""
    uce = zamrzni(model, varijanta)
    optimizator = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    najbolji, najbolja, tok = None, -1.0, []

    for epoha in range(1, epohe + 1):
        nacin_ucenja(model, uce)
        ukupno, broj = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(uredjaj), y.to(uredjaj)
            gubitak = kriterij(model(x), y)
            optimizator.zero_grad()
            gubitak.backward()
            optimizator.step()
            ukupno += gubitak.item() * len(y)
            broj += len(y)

        oznake, p = predvidi_skup(model, val_loader, uredjaj)
        red = {"epoha": epoha, "gubitak": round(ukupno / broj, 4), "kosnica_val_f05": round(najbolja_f05(oznake, p), 4)}
        if beealarmed_val_loader is not None:
            o_ba, p_ba = predvidi_skup(model, beealarmed_val_loader, uredjaj)
            red["beealarmed_val_f05"] = round(najbolja_f05(o_ba, p_ba), 4)
        tok.append(red)
        if red["kosnica_val_f05"] > najbolja:
            najbolja, najbolji = red["kosnica_val_f05"], copy.deepcopy(model.state_dict())
        print(f"epoha {epoha:2}/{epohe}: " + "  ".join(f"{k} {v}" for k, v in red.items() if k != "epoha"))

    model.load_state_dict(najbolji)
    model.eval()
    return model, tok


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", type=Path, required=True, help="polazni model (.pt)")
    ap.add_argument("--varijanta", choices=VARIJANTE, required=True)
    ap.add_argument("--epohe", type=int, default=8)
    ap.add_argument("--lr", type=float, default=None, help="bez njega: 1e-4 za fc, 1e-5 za layer4")
    ap.add_argument("--ponavljanje", type=int, default=5, help="koliko puta se naše pčele ponove u mješavini")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    arg = ap.parse_args(argv)

    from varoa.konfiguracija import ucitaj_konfiguraciju
    putanje = ucitaj_konfiguraciju()["putanje"]
    rezultati = Path(putanje["rezultati"])
    postavi_seed(arg.seed)
    uredjaj = "cuda" if torch.cuda.is_available() else "cpu"
    lr = arg.lr or (1e-4 if arg.varijanta == "fc" else 1e-5)

    model, meta = ucitaj(arg.model, uredjaj)
    velicina = meta["velicina_slike"]
    podjela = pd.read_csv(rezultati / "117_kosnica" / "podjela_kosnica.csv", encoding="utf-8-sig")
    izrezi = nadji_izreze(rezultati / "105_kosnica" / "izrezi")

    kos_train = SkupKosnice(podjela[podjela.dio == "train"], izrezi, za_trening(velicina))
    kos_val = SkupKosnice(podjela[podjela.dio == "val"], izrezi, za_evaluaciju(velicina))
    ba_train = ucitaj_skup(putanje["dataset"], "train", za_trening(velicina))
    ba_val = ucitaj_skup(putanje["dataset"], "val", za_evaluaciju(velicina))
    skup, oznake = mjesavina(ba_train, kos_train, arg.ponavljanje)

    model, tok = doucaj(
        model,
        DataLoader(skup, batch_size=arg.batch, shuffle=True),
        DataLoader(kos_val, batch_size=64),
        nn.CrossEntropyLoss(weight=tezine(oznake).to(uredjaj)),
        arg.varijanta, arg.epohe, lr, uredjaj,
        beealarmed_val_loader=DataLoader(ba_val, batch_size=64),
    )

    o_val, p_val = predvidi_skup(model, DataLoader(kos_val, batch_size=64), uredjaj)
    izbor = prag_kosnice(o_val, p_val)
    oznaka = datetime.now().strftime("%Y%m%d_%H%M")
    putanja = Path(putanje["modeli"]) / f"resnet18_doucan_{arg.varijanta}_{oznaka}.pt"
    sacuvaj(model, putanja, {
        **meta, "prag": izbor["prag"], "prag_izvor": "kosnica val (#117)",
        "doucavanje": {"polazni": arg.model.name, "varijanta": arg.varijanta, "epohe": arg.epohe, "lr": lr,
                       "ponavljanje": arg.ponavljanje, "seed": arg.seed},
    })

    with open(KORIJEN_REPOA / "results" / f"doucavanje_{arg.varijanta}_{oznaka}.csv", "w", newline="",
              encoding="utf-8") as f:
        pisac = csv.DictWriter(f, fieldnames=list(tok[0]))
        pisac.writeheader()
        pisac.writerows(tok)
    print(f"\nprag na našem val dijelu: {izbor['prag']:.4f} ({izbor['pravilo']}), "
          f"P {izbor['preciznost']:.3f}  R {izbor['odziv']:.3f}  (tp {izbor['tp']}, fp {izbor['fp']})")
    print(f"model: {putanja}")


if __name__ == "__main__":
    main()
