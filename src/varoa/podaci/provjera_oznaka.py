"""Ručna provjera oznaka iz data.json na uzorku test slika (#59).

Upotreba (iz korijena repoa, sa aktivnim .venv)::

    python -m varoa.podaci.provjera_oznaka               # uzorak: 100 varoa + 100 bez_varoe iz testa
    python -m varoa.podaci.provjera_oznaka --dodatno     # posebno: lažne uzbune klasične grane na val (#66)
    python -m varoa.podaci.provjera_oznaka --ponisti     # obriši odgovor za zadnju sliku
    python -m varoa.podaci.provjera_oznaka --ponovo 12 57   # ponovo pregledaj slike sa tim rednim brojevima

Pregled je **naslijepo**: prozor prikazuje originalnu i normalizovanu sliku, ali ne i oznaku. Slike
obje klase su izmiješane (``seed = 42``), pa se iz redoslijeda ne vidi klasa. Tipke:

- ``v`` = varoa jasno vidljiva, ``n`` = nema varoe, ``d`` = djelimično vidljiva / nesigurno;
- zatim napomena: ``p`` polen, ``s`` sjena, ``z`` zamućeno, ``k`` ispod krila, ``r`` rub slike,
  ``o`` ostalo, ``Enter`` ili razmak = bez napomene (``Esc`` = ponovo ista slika);
- ``b`` = nazad (briše odgovor za prethodnu sliku iz ovog pokretanja i ponovo je prikaže),
  ``q`` = kraj rada (nastavlja se gdje je stalo).

Odgovori se odmah upisuju u ``<putanje.rezultati>/59_provjera_oznaka/pregled.csv`` (van repoa, jer
sadrži imena slika). ``--ponovo`` briše odgovore za navedene redne brojeve i pokaže te
slike ponovo (naslijepo); novi odgovor se označi kao ponovljen (``ponovljeno = da``, uz prvobitnu
procjenu), jer drugi pogled više nije potpuno naslijepo – broj ponovljenih se navodi u rezultatu.

Neslaganje: ``v`` kod slike označene "bez varoe" ili ``n`` kod slike označene "varoa"; ``d`` se broji
posebno kao "nesigurno".
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path

from varoa.podaci.priprema import FAJL_PODJELE, SEED

FOLDER = "59_provjera_oznaka"
FAJL = "pregled.csv"
KOLONE = ["redni", "skup", "dio", "ime", "oznaka", "procjena", "napomena", "ponovljeno", "prvobitna_procjena"]
PROCJENE = {"v": "varoa", "n": "bez_varoe", "d": "nesigurno"}
NAPOMENE = {"p": "polen", "s": "sjena", "z": "zamućeno", "k": "ispod krila", "r": "rub slike", "o": "ostalo"}
UZORAK, DODATNO = "uzorak", "dodatno"
PO_KLASI = 100


# ---------- izbor slika ----------

def uzorak(podjela: list[dict], po_klasi: int = PO_KLASI, dio: str = "test", seed: int = SEED) -> list[dict]:
    """Nasumičan uzorak ``po_klasi`` slika svake klase iz ``dio``, izmiješan (obje klase zajedno).

    Ulaz:
        podjela: redovi ``podjela.csv`` ({"ime", "klasa", "dio"}).
    Izlaz:
        [{"redni", "skup", "dio", "ime", "oznaka"}], redni 1..2·po_klasi; isti seed → isti uzorak.
    """
    rng = random.Random(seed)
    izabrane = []
    for klasa in ("varoa", "bez_varoe"):
        imena = sorted(r["ime"] for r in podjela if r["dio"] == dio and r["klasa"] == klasa)
        if len(imena) < po_klasi:
            raise ValueError(f"U dijelu '{dio}' ima samo {len(imena)} slika klase {klasa} (traženo {po_klasi}).")
        izabrane += [(ime, klasa) for ime in rng.sample(imena, po_klasi)]
    rng.shuffle(izabrane)
    return [{"redni": i, "skup": UZORAK, "dio": dio, "ime": ime, "oznaka": klasa}
            for i, (ime, klasa) in enumerate(izabrane, start=1)]


def dodatne(imena: list[str], podjela: list[dict], dio: str = "val", prvi_redni: int = 1001) -> list[dict]:
    """Posebne slike van uzorka (npr. lažne uzbune klasične grane), sa oznakom iz ``podjela.csv``."""
    klase = {r["ime"]: r["klasa"] for r in podjela if r["dio"] == dio}
    nepoznate = [ime for ime in imena if ime not in klase]
    if nepoznate:
        raise ValueError(f"Slike nisu u dijelu '{dio}': {nepoznate[:3]}")
    return [{"redni": prvi_redni + i, "skup": DODATNO, "dio": dio, "ime": ime, "oznaka": klase[ime]}
            for i, ime in enumerate(imena)]


# ---------- fajl sa odgovorima ----------

def ucitaj(fajl: Path) -> list[dict]:
    fajl = Path(fajl)
    if not fajl.is_file():
        return []
    with open(fajl, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def snimi(fajl: Path, redovi: list[dict]) -> None:
    """Snimi sve odgovore (cijeli fajl iznova; redoslijed po rednom broju)."""
    fajl = Path(fajl)
    fajl.parent.mkdir(parents=True, exist_ok=True)
    with open(fajl, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, KOLONE, restval="")
        w.writeheader()
        w.writerows(sorted(redovi, key=lambda r: int(r["redni"])))


def upisi(fajl: Path, slika: dict, procjena: str, napomena: str = "") -> None:
    """Upiši (ili zamijeni) odgovor za jednu sliku; ``ponovljeno`` i prvobitna procjena se prenose iz ``slika``."""
    if procjena not in PROCJENE.values():
        raise ValueError(f"Nepoznata procjena '{procjena}'.")
    redovi = [r for r in ucitaj(fajl) if not (r["skup"] == slika["skup"] and r["ime"] == slika["ime"])]
    redovi.append({**{k: slika[k] for k in ("redni", "skup", "dio", "ime", "oznaka")},
                   "procjena": procjena, "napomena": napomena,
                   "ponovljeno": slika.get("ponovljeno", ""),
                   "prvobitna_procjena": slika.get("prvobitna_procjena", "")})
    snimi(fajl, redovi)


def za_ponovni_pregled(fajl: Path, slike: list[dict], redni: list[int]) -> list[dict]:
    """Obriši odgovore za ``redni`` i vrati te slike (označene kao ponovljene, sa prvobitnom procjenom)."""
    trazeni = {int(r) for r in redni}
    redovi = ucitaj(fajl)
    po_rednom = {int(r["redni"]): r for r in redovi}
    nepoznati = sorted(trazeni - set(po_rednom))
    if nepoznati:
        raise ValueError(f"Nema odgovora za redne brojeve {nepoznati}.")
    snimi(fajl, [r for r in redovi if int(r["redni"]) not in trazeni])
    rezultat = []
    for s in slike:
        if int(s["redni"]) in trazeni:
            stari = po_rednom[int(s["redni"])]
            prvobitna = stari.get("prvobitna_procjena") or stari["procjena"]
            rezultat.append({**s, "ponovljeno": "da", "prvobitna_procjena": prvobitna})
    return rezultat


def obrisi(fajl: Path, slika: dict) -> None:
    """Obriši odgovor za jednu sliku (ako postoji)."""
    snimi(fajl, [r for r in ucitaj(fajl) if not (r["skup"] == slika["skup"] and r["ime"] == slika["ime"])])


def ponisti_zadnju(fajl: Path, skup: str | None = None) -> str | None:
    """Obriši odgovor sa najvećim rednim brojem (u ``skup``, ako je zadan); vrati ime slike ili None."""
    redovi = ucitaj(fajl)
    kandidati = [r for r in redovi if skup is None or r["skup"] == skup]
    if not kandidati:
        return None
    zadnji = max(kandidati, key=lambda r: int(r["redni"]))
    snimi(fajl, [r for r in redovi if r is not zadnji])
    return zadnji["ime"]


def preostale(slike: list[dict], fajl: Path) -> list[dict]:
    """Slike bez odgovora, redom."""
    gotove = {(r["skup"], r["ime"]) for r in ucitaj(fajl)}
    return [s for s in slike if (s["skup"], s["ime"]) not in gotove]


# ---------- rezultat ----------

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilsonov interval pouzdanosti za udio k/n."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    imenilac = 1 + z ** 2 / n
    sredina = (p + z ** 2 / (2 * n)) / imenilac
    poluraspon = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / imenilac
    return (max(0.0, sredina - poluraspon), min(1.0, sredina + poluraspon))


def rezime(redovi: list[dict]) -> list[dict]:
    """Po klasi (oznaci iz data.json): pregledano, slaže se, ne slaže se, nesigurno, udio neslaganja + interval.

    Neslaganje = procjena je suprotna klasa; "nesigurno" se ne broji kao neslaganje.
    """
    rezultat = []
    for klasa in ("varoa", "bez_varoe"):
        r = [x for x in redovi if x["oznaka"] == klasa]
        n = len(r)
        ne = sum(x["procjena"] not in (klasa, "nesigurno") for x in r)
        nes = sum(x["procjena"] == "nesigurno" for x in r)
        od, do = wilson(ne, n)
        rezultat.append({"oznaka": klasa, "pregledano": n, "slaze_se": n - ne - nes, "ne_slaze_se": ne,
                         "nesigurno": nes, "udio_neslaganja": round(ne / n, 4) if n else float("nan"),
                         "interval_od": round(od, 4), "interval_do": round(do, 4)})
    return rezultat


# ---------- pregled u prozoru ----------

def _prikaz(slika_rgb, normalizovana, uvecanje: int, linije: list[str]):
    import cv2
    import numpy as np

    lijevo = cv2.resize(slika_rgb, None, fx=uvecanje, fy=uvecanje, interpolation=cv2.INTER_CUBIC)
    desno = cv2.resize(normalizovana, None, fx=uvecanje, fy=uvecanje, interpolation=cv2.INTER_CUBIC)
    razmak = np.full((lijevo.shape[0], 8, 3), 255, np.uint8)
    slika = np.hstack([lijevo, razmak, desno])
    traka = np.full((26 * len(linije) + 10, slika.shape[1], 3), 255, np.uint8)
    for i, t in enumerate(linije):
        cv2.putText(traka, t, (8, 24 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return cv2.cvtColor(np.vstack([traka, slika]), cv2.COLOR_RGB2BGR)


def pregledaj(slike: list[dict], dataset: Path, fajl: Path, uvecanje: int = 3) -> None:
    """Pregled naslijepo u OpenCV prozoru; odgovori se odmah upisuju u ``fajl``."""
    import cv2
    import numpy as np
    from PIL import Image

    from varoa.klasicno.predobrada import normalizuj, ucitaj_postavke

    postavke = ucitaj_postavke()["normalizacija"]
    naslov = "Provjera oznaka (#59) - lijevo original, desno normalizovano"
    ukupno = len(slike)
    istorija = []                                   # slike odgovorene u ovom pokretanju, za "b" = nazad
    red = preostale(slike, fajl)
    while red:
        s = red[0]
        with Image.open(Path(dataset) / s["dio"] / s["oznaka"] / s["ime"]) as f:
            rgb = np.asarray(f.convert("RGB"))
        normalizovana = normalizuj(rgb, postavke)
        osnovno = [f"slika {ukupno - len(red) + 1}/{ukupno}    v = varoa vidljiva    n = nema varoe    "
                   "d = djelimicno / nesigurno", "b = nazad    q = kraj rada"]
        cv2.imshow(naslov, _prikaz(rgb, normalizovana, uvecanje, osnovno))
        tipka = chr(cv2.waitKey(0) & 0xFF).lower()
        if tipka == "q":
            break
        if tipka == "b":
            if istorija:
                obrisi(fajl, istorija.pop())
                print("  nazad")
            else:
                print("  nema prethodne slike u ovom pokretanju")
            red = preostale(slike, fajl)
            continue
        if tipka not in PROCJENE:
            continue
        uputa = [f"procjena: {PROCJENE[tipka]}    napomena: " + "  ".join(f"{k} = {v}" for k, v in NAPOMENE.items()),
                 "Enter ili razmak = bez napomene    Esc = ponovo ova slika"]
        cv2.imshow(naslov, _prikaz(rgb, normalizovana, uvecanje, uputa))
        t2 = cv2.waitKey(0) & 0xFF
        if t2 == 27:
            continue
        upisi(fajl, s, PROCJENE[tipka], NAPOMENE.get(chr(t2).lower(), ""))
        istorija.append(s)
        red = preostale(slike, fajl)
    cv2.destroyAllWindows()
    gotovo = ukupno - len(preostale(slike, fajl))
    print(f"Pregledano {gotovo}/{ukupno}" + (" – gotovo." if gotovo == ukupno else " – nastavi istom komandom."))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Ručna provjera oznaka na uzorku test slika (#59).")
    parser.add_argument("--dodatno", action="store_true",
                        help="posebno: lažne uzbune klasične grane na val dijelu (#66), van uzorka")
    parser.add_argument("--ponisti", action="store_true", help="obriši odgovor za zadnju sliku")
    parser.add_argument("--ponovo", type=int, nargs="+", metavar="REDNI",
                        help="ponovo pregledaj slike sa ovim rednim brojevima (npr. --ponovo 12 57)")
    parser.add_argument("--uvecanje", type=int, default=3)
    args = parser.parse_args(argv)

    from varoa.konfiguracija import ucitaj_konfiguraciju

    putanje = ucitaj_konfiguraciju()["putanje"]
    fajl = Path(putanje["rezultati"]) / FOLDER / FAJL
    skup = DODATNO if args.dodatno else UZORAK
    if args.ponisti:
        ime = ponisti_zadnju(fajl, skup)
        print("Obrisan zadnji odgovor." if ime else "Nema odgovora za brisanje.")
        return
    with open(Path(putanje["dataset"]) / FAJL_PODJELE, newline="", encoding="utf-8") as f:
        podjela = list(csv.DictReader(f))
    if args.dodatno:
        fajl_66 = Path(putanje["rezultati"]) / "66_klasicno" / "greske_skor_lazne.csv"
        if not fajl_66.is_file():
            raise SystemExit(f"Nema {fajl_66}: napravi ga notebook 66 (dio 2).")
        with open(fajl_66, newline="", encoding="utf-8") as f:
            imena = [r["ime"] for r in csv.DictReader(f)]
        slike = dodatne(imena, podjela, "val")
        print(f"Dodatno (van uzorka): {len(slike)} lažnih uzbuna klasične grane na val dijelu.")
    else:
        slike = uzorak(podjela)
        print(f"Uzorak: {len(slike)} test slika ({PO_KLASI} varoa + {PO_KLASI} bez varoe), izmiješano, naslijepo.")
    if args.ponovo:
        slike = za_ponovni_pregled(fajl, slike, args.ponovo)
        print(f"Ponovni pregled: {len(slike)} slika (rezultat ih označava kao ponovljene).")
    pregledaj(slike, putanje["dataset"], fajl, args.uvecanje)


if __name__ == "__main__":
    main()
