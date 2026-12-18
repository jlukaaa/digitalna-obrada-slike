"""Evaluacija CNN-a: prag na val dijelu, metrike na val ili (jednom, na kraju) na test dijelu.

    Upotreba::

        python -m varoa.evaluacija --model <putanja do .pt>            # val (razvoj)
        python -m varoa.evaluacija --model <putanja do .pt> --test     # test – samo jednom, na kraju
    """

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from varoa.konfiguracija import KORIJEN_REPOA
from varoa.metrike import izaberi_prag, metrike
from varoa.model.checkpoint import sacuvaj, ucitaj
from varoa.podaci.dataset import ucitaj_skup
from varoa.podaci.transformacije import za_evaluaciju
from varoa.trening import predvidi_skup

MIN_PRECIZNOST = 0.95


def vjerovatnoce_na_dijelu(model, meta: dict, korijen: Path, dio: str, uredjaj: str):
        """(oznake, vjerovatnoće za varou) za jedan dio skupa."""
        skup = ucitaj_skup(korijen, dio, za_evaluaciju(meta["velicina_slike"]))
        loader = DataLoader(skup, batch_size=64, shuffle=False)
        return predvidi_skup(model, loader, uredjaj)


def evaluiraj(putanja_modela: Path, putanje: dict, test: bool = False, uredjaj: str | None = None,
                folder: Path | None = None, min_preciznost: float = MIN_PRECIZNOST) -> list[dict]:
        """Izaberi prag na val dijelu, upiši ga u model i izračunaj metrike.

        Ulaz:
            putanja_modela: .pt iz treninga (prag se upisuje u njegove metapodatke).
            putanje: iz config_lokalno.yaml (koristi se "dataset").
            test: True = i test dio (samo jednom, na kraju).
            uredjaj: "cuda" ili "cpu"; bez njega cuda ako postoji.
            folder: gdje ide CSV; bez njega results/ u repou.
            min_preciznost: tražena preciznost za klasu varoa na val dijelu.
        Izlaz:
            lista redova (dio, pravilo, prag, tp, fp, fn, tn, preciznost, odziv, f05).
        Greške:
            ValueError ako nijedan prag ne postiže min_preciznost na val dijelu.
        """
        uredjaj = uredjaj or ("cuda" if torch.cuda.is_available() else "cpu")
        model, meta = ucitaj(putanja_modela, uredjaj)

        oznake_val, p_val = vjerovatnoce_na_dijelu(model, meta, putanje["dataset"], "val", uredjaj)
        izbor = izaberi_prag(oznake_val, p_val, min_preciznost)
        if izbor is None:
            raise ValueError(f"Nijedan prag ne daje preciznost >= {min_preciznost} na val dijelu.")
        prag = izbor["prag"]

        meta["prag"] = prag
        meta["min_preciznost"] = min_preciznost
        sacuvaj(model, putanja_modela, meta)

        redovi = [
            {"dio": "val", "pravilo": "prag 0.5", **metrike(oznake_val, p_val, 0.5)},
            {"dio": "val", "pravilo": f"P >= {min_preciznost}", **izbor},
        ]
        if test:
            oznake_t, p_t = vjerovatnoce_na_dijelu(model, meta, putanje["dataset"], "test", uredjaj)
            redovi += [
                {"dio": "test", "pravilo": "prag 0.5", **metrike(oznake_t, p_t, 0.5)},
                {"dio": "test", "pravilo": "prag sa val", **metrike(oznake_t, p_t, prag)},
            ]

        folder = Path(folder) if folder else KORIJEN_REPOA / "results"
        folder.mkdir(parents=True, exist_ok=True)
        ime = "cnn_metrike_test.csv" if test else "cnn_metrike_val.csv"
        with open(folder / ime, "w", newline="", encoding="utf-8") as f:
            pisac = csv.DictWriter(f, fieldnames=list(redovi[0]))
            pisac.writeheader()
            pisac.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in redovi)

        print(f"\n{'dio':<5} {'pravilo':<18} {'prag':>6} {'P':>6} {'R':>6} {'F0.5':>6} "
            f"{'tp':>4} {'fp':>4} {'fn':>4} {'tn':>5}")
        for r in redovi:
            print(f"{r['dio']:<5} {r['pravilo']:<18} {r['prag']:6.3f} {r['preciznost']:6.3f} {r['odziv']:6.3f} "
                f"{r['f05']:6.3f} {r['tp']:4} {r['fp']:4} {r['fn']:4} {r['tn']:5}")
        return redovi


def main(argv: list[str] | None = None) -> None:
        parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
        parser.add_argument("--model", type=Path, required=True)
        parser.add_argument("--test", action="store_true", help="i test dio – samo jednom, na kraju")
        args = parser.parse_args(argv)

        from varoa.konfiguracija import ucitaj_konfiguraciju
        evaluiraj(args.model, ucitaj_konfiguraciju()["putanje"], test=args.test)


if __name__ == "__main__":
        main()
