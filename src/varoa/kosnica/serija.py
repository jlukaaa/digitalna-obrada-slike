"""Lanac #103 na mnogo slika iz košnice (#105): izrezi i tabele LOKALNO, u putanje.rezultati/105_kosnica.

    python -m varoa.kosnica.serija --folder "<folder sa slikama>" --korak 10

Uzima svaku k-tu sliku iz svakog foldera (susjedni kadrovi su skoro isti). Prekid sa Ctrl+C je bezbjedan:
ponovno pokretanje preskače slike koje su već u slike.csv.
"""

import argparse
import re
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

VRIJEME = re.compile(r"(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})")
EKSTENZIJE = {".jpg", ".jpeg", ".png"}
RAZLOZI = ["spojene", "rub", "premala", "izduzena", "mutna"]


def spisak_slika(korijen: Path, korak: int) -> list[Path]:
    """Svaka k-ta slika iz svakog foldera, po vremenu snimanja (iz imena fajla)."""
    po_folderu = {}
    for f in korijen.rglob("*"):
        if f.suffix.lower() in EKSTENZIJE and VRIJEME.search(f.name):
            po_folderu.setdefault(f.parent, []).append(f)
    spisak = []
    for _, fajlovi in sorted(po_folderu.items()):
        fajlovi.sort(key=lambda f: VRIJEME.search(f.name).groups())
        spisak += fajlovi[::korak]
    return spisak


def dopisi(fajl: Path, redovi: list[dict]) -> None:
    if redovi:
        pd.DataFrame(redovi).to_csv(fajl, mode="a", header=not fajl.exists(), index=False, encoding="utf-8-sig")


def main():
    from varoa.interfejs import analiziraj_sliku
    from varoa.konfiguracija import ucitaj_konfiguraciju
    from varoa.kosnica.izdvajanje import ucitaj_postavke as postavke_izdvajanja
    from varoa.kosnica.prevodjenje import ucitaj_postavke as postavke_prevoda
    from varoa.predikcija import ucitaj_modele

    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True, type=Path, help="folder sa slikama iz košnice (i podfolderima)")
    ap.add_argument("--korak", type=int, default=10, help="svaka k-ta slika (susjedni kadrovi su skoro isti)")
    ap.add_argument("--max", type=int, default=None, help="najviše slika u ovom pokretanju (za probu)")
    arg = ap.parse_args()

    izlaz = ucitaj_konfiguraciju()["putanje"]["rezultati"] / "105_kosnica"
    izlaz.mkdir(parents=True, exist_ok=True)
    f_slike, f_pcele = izlaz / "slike.csv", izlaz / "pcele.csv"
    gotove = set(pd.read_csv(f_slike, encoding="utf-8-sig")["original"]) if f_slike.exists() else set()

    spisak = [f for f in spisak_slika(arg.folder, arg.korak) if str(f.relative_to(arg.folder)) not in gotove]
    if arg.max:
        spisak = spisak[:arg.max]
    print(f"za obradu: {len(spisak)} slika (već obrađeno {len(gotove)})")

    modeli = ucitaj_modele()
    pi, pp = postavke_izdvajanja(), postavke_prevoda()
    t0 = time.time()
    for n, f in enumerate(spisak, 1):
        rel = f.relative_to(arg.folder)
        kosnica, folder = rel.parts[0], f.parent.name
        dan, h, m, _ = VRIJEME.search(f.name).groups()
        osnova = {"original": str(rel), "kosnica": kosnica, "folder": folder, "dan": dan, "vrijeme": f"{h}:{m}"}
        try:
            slika = np.asarray(Image.open(f).convert("RGB"))
            pcele = analiziraj_sliku(slika, modeli, post_izdvajanja=pi, post_prevoda=pp)
        except Exception as e:                                       # pokvaren fajl i sl. – zapiši i idi dalje
            dopisi(f_slike, [{**osnova, "greska": str(e)}])
            continue

        redovi = []
        for j, pc in enumerate(pc for pc in pcele if pc.analiza):
            a = pc.analiza
            ime = f"{kosnica.replace(' ', '')}_{folder}_{f.stem}_{j}"
            podfolder = izlaz / "izrezi" / a.odluka.replace(" ", "_")
            podfolder.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(podfolder / f"{ime}_prevod.png"), cv2.cvtColor(pc.prevod.slika, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(podfolder / f"{ime}_original.jpg"), cv2.cvtColor(pc.izrez.slika, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
            redovi.append({**osnova, "izrez": ime, "okvir": pc.izrez.okvir, "odluka": a.odluka,
                           "p_cnn": round(a.p_cnn, 4), "skor_klasicno": round(a.skor_klasicno, 4),
                           "udio_tijela": round(a.udio_tijela, 3), "pogodna": a.pogodna})
        dopisi(f_pcele, redovi)
        broj = {r: sum(pc.razlog == r for pc in pcele) for r in RAZLOZI}
        dopisi(f_slike, [{**osnova, "dobre": len(redovi), **broj, "greska": ""}])

        if n % 100 == 0:
            s = (time.time() - t0) / n
            print(f"{n}/{len(spisak)}  {s:.2f} s/slika, još ~{(len(spisak) - n) * s / 60:.0f} min")
    print(f"gotovo: {izlaz}")


if __name__ == "__main__":
    main()
