"""Ručno mjerenje pčela klikovima (#99): 4 klika po pčeli → elipsa tijela.

Upotreba (iz korijena repoa, sa aktivnim .venv; u ``config_lokalno.yaml`` putanje.kosnica = folder
sa slikama uzorka i ``kosnica_uzorak.csv``)::

    python -m varoa.kosnica.klikovi                 # sve cijele pčele na slikama iz košnice
    python -m varoa.kosnica.klikovi --beealarmed    # 20 BeeAlarmed train slika (provjera automatskih mjera)
    python -m varoa.kosnica.klikovi --slika 17      # ponovo otvori sliku broj 17 (kolona br; i kad je završena)
    python -m varoa.kosnica.klikovi --pregled       # snimi sve slike sa ucrtanim pčelama (za pregled)
    python -m varoa.kosnica.klikovi --markiraj 17 2 bijela   # pčela 2 na slici 17 je markirana (bijela oznaka)

**Slika iz košnice:** prozor prikazuje cijelu sliku umanjeno; izmjerene pčele su zelene elipse.

- klik na pčelu → otvori se uvećan dio slike oko nje;
- ``n`` = sve cijele pčele na ovoj slici su izmjerene → sljedeća slika (i kad na slici nema cijelih pčela);
- ``b`` = obriši zadnju pčelu na ovoj slici, ``q`` = kraj rada (nastavlja se gdje je stalo);
- ``--sirina 1100`` ako prozor ne stane na ekran.

**Uvećan dio (i BeeAlarmed slika):** dio slike oko klika (1000 × 1000 originalnih px, prikazan da stane
na ekran; ``v`` = još veći dio ako je pčela odsječena). 4 klika redom: **vrh glave**, **vrh zatka**, pa dvije tačke na
**najširem dijelu** tijela (lijevo i desno). Zatim:

- ``Enter`` = sačuvaj; ``m`` = markirana pčela (obojena tačka), pa boja oznake: ``c`` crvena/roza,
  ``b`` bijela, ``p`` plava, ``z`` zelena, ``y`` žuta, ``o`` ostalo;
- ``v`` = veći dio slike (ako je pčela odsječena), ``r`` = ponovo klikovi, ``Esc`` = odustani od ove pčele.

Mjeri se samo **cijela** pčela (ne uz rub slike i ne spojena sa drugom tako da joj se ne vide glava i
zadak). Klikovi se odmah upisuju u ``<putanje.rezultati>/99_kosnica/klikovi.csv`` (van repoa).
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

FOLDER = "99_kosnica"
FAJL_KLIKOVA = "klikovi.csv"
FAJL_GOTOVIH = "gotove_slike.csv"
FAJL_UZORKA = "kosnica_uzorak.csv"
KOLONE = ["izvor", "slika", "pcela", "gx", "gy", "rx", "ry", "b1x", "b1y", "b2x", "b2y", "markirana", "boja_oznake"]
BOJE_OZNAKE = {"c": "crvena/roza", "b": "bijela", "p": "plava", "z": "zelena", "y": "žuta", "o": "ostalo"}
KOSNICA, BEEALARMED = "kosnica", "beealarmed"
BROJ_BEEALARMED = 20
SIRINA_PREGLEDA = 1500          # px: cijela slika košnice se prikazuje umanjeno na ovu širinu
POLA_IZREZA = 500               # px: uvećan dio je 1000 × 1000 originalnih piksela oko klika
EKRAN_IZREZA = 800              # px: uvećan dio se prikazuje najviše ovoliko velik (umanjen ako treba)
VECE = "vece"                   # odgovor izmjeri_pcelu kad se traži veći dio slike


# ---------- fajlovi ----------

def _citaj(fajl: Path) -> list[dict]:
    if not Path(fajl).is_file():
        return []
    with open(fajl, newline="", encoding="utf-8-sig") as f:      # -sig: i fajlovi sa BOM-om (npr. iz Excela)
        return [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]


def _pisi(fajl: Path, kolone: list[str], redovi: list[dict]) -> None:
    Path(fajl).parent.mkdir(parents=True, exist_ok=True)
    with open(fajl, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, kolone, restval="")
        w.writeheader()
        w.writerows(redovi)


def ucitaj_klikove(folder: Path) -> list[dict]:
    return _citaj(Path(folder) / FAJL_KLIKOVA)


def dodaj_pcelu(folder: Path, izvor: str, slika: str, tacke, markirana: bool = False, boja: str = "") -> int:
    """Upiši pčelu (tacke = glava, zadak, bok1, bok2, svaka (x, y) u originalnim pikselima); vrati njen broj."""
    redovi = ucitaj_klikove(folder)
    broj = 1 + max((int(r["pcela"]) for r in redovi if r["izvor"] == izvor and r["slika"] == slika), default=0)
    (gx, gy), (rx, ry), (b1x, b1y), (b2x, b2y) = tacke
    redovi.append({"izvor": izvor, "slika": slika, "pcela": broj, "gx": round(gx, 1), "gy": round(gy, 1),
                   "rx": round(rx, 1), "ry": round(ry, 1), "b1x": round(b1x, 1), "b1y": round(b1y, 1),
                   "b2x": round(b2x, 1), "b2y": round(b2y, 1), "markirana": "da" if markirana else "",
                   "boja_oznake": boja})
    _pisi(Path(folder) / FAJL_KLIKOVA, KOLONE, redovi)
    return broj


def obrisi_zadnju_pcelu(folder: Path, izvor: str, slika: str) -> bool:
    redovi = ucitaj_klikove(folder)
    na_slici = [r for r in redovi if r["izvor"] == izvor and r["slika"] == slika]
    if not na_slici:
        return False
    zadnja = max(na_slici, key=lambda r: int(r["pcela"]))
    _pisi(Path(folder) / FAJL_KLIKOVA, KOLONE, [r for r in redovi if r is not zadnja])
    return True


def gotove_slike(folder: Path) -> set[tuple[str, str]]:
    return {(r["izvor"], r["slika"]) for r in _citaj(Path(folder) / FAJL_GOTOVIH)}


def vrati_sliku(folder: Path, izvor: str, slika: str) -> None:
    """Skini oznaku "gotova" sa slike, da se ponovo otvori (izmjerene pčele ostaju)."""
    redovi = [r for r in _citaj(Path(folder) / FAJL_GOTOVIH) if (r["izvor"], r["slika"]) != (izvor, slika)]
    _pisi(Path(folder) / FAJL_GOTOVIH, ["izvor", "slika"], redovi)


def nadji_u_uzorku(uzorak: list[dict], broj_ili_ime: str) -> dict:
    """Red uzorka po broju (kolona br) ili imenu slike."""
    trazeno = str(broj_ili_ime).strip()
    for r in uzorak:
        if str(r.get("br", "")).strip() == trazeno or trazeno in (r["ime"], Path(r["ime"]).stem):
            return r
    raise SystemExit(f"Slika '{broj_ili_ime}' nije u uzorku (kolona br ili ime).")


def markiraj(folder: Path, izvor: str, slika: str, pcela: int, boja: str) -> None:
    """Naknadno označi izmjerenu pčelu kao markiranu (boja oznake iz ``BOJE_OZNAKE`` ili "" = nije markirana)."""
    if boja and boja not in BOJE_OZNAKE.values():
        raise SystemExit(f"Boja oznake mora biti jedna od: {', '.join(BOJE_OZNAKE.values())} (ili prazno).")
    redovi = ucitaj_klikove(folder)
    nadjene = [r for r in redovi if (r["izvor"], r["slika"], int(r["pcela"])) == (izvor, slika, int(pcela))]
    if not nadjene:
        raise SystemExit(f"Nema pčele {pcela} na slici {slika}.")
    nadjene[0]["markirana"], nadjene[0]["boja_oznake"] = ("da" if boja else ""), boja
    _pisi(Path(folder) / FAJL_KLIKOVA, KOLONE, redovi)


def snimi_pregled(folder_slika: Path, uzorak: list[dict], izlaz: Path, sirina: int = 1600) -> Path:
    """Svaka slika iz košnice sa ucrtanim izmjerenim pčelama (elipsa, glava, broj pčele) → ``izlaz/pregled/``."""
    import cv2
    import numpy as np
    from PIL import Image

    from varoa.kosnica.razlike import elipsa_iz_klikova

    folder = Path(izlaz) / "pregled"
    folder.mkdir(parents=True, exist_ok=True)
    klikovi = [r for r in ucitaj_klikove(izlaz) if r["izvor"] == KOSNICA]
    gotove = gotove_slike(izlaz)
    for red in uzorak:
        with Image.open(Path(folder_slika) / red["ime"]) as f:
            rgb = np.asarray(f.convert("RGB"))
        faktor = sirina / rgb.shape[1]
        p = np.ascontiguousarray(cv2.resize(rgb, None, fx=faktor, fy=faktor, interpolation=cv2.INTER_AREA))
        pcele = [r for r in klikovi if r["slika"] == red["ime"]]
        for r in pcele:
            t = tacke_reda(r)
            e = elipsa_iz_klikova(*t)
            boja = (255, 0, 255) if r["markirana"] == "da" else (0, 220, 0)
            cv2.ellipse(p, (int(e["cx"] * faktor), int(e["cy"] * faktor)),
                        (max(1, int(e["sirina"] * faktor / 2)), max(1, int(e["duzina"] * faktor / 2))), e["ugao"],
                        0, 360, boja, 2)
            cv2.circle(p, (int(t[0][0] * faktor), int(t[0][1] * faktor)), 5, (255, 0, 0), -1)      # glava
            oznaka = r["pcela"] + (f" ({r['boja_oznake']})" if r["markirana"] == "da" else "")
            cv2.putText(p, oznaka, (int(e["cx"] * faktor) + 8, int(e["cy"] * faktor)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (255, 255, 0), 2, cv2.LINE_AA)
        status = "zavrsena" if (KOSNICA, red["ime"]) in gotove else "NIJE zavrsena"
        naslov = (f"slika br. {red.get('br', '?')} | izmjereno {len(pcele)} "
                  f"(priblizno {red.get('priblizno_pcela', '?')}) | {status} | napomena: {red.get('napomena', '')}")
        p = np.vstack([_traka(p.shape[1], [naslov, "zeleno = pcela, ljubicasto = markirana, plava tacka = glava"]), p])
        Image.fromarray(p).save(folder / f"{str(red.get('br', '')).zfill(2)}_{Path(red['ime']).stem}.jpg", quality=90)
    return folder


def oznaci_gotovu(folder: Path, izvor: str, slika: str) -> None:
    redovi = _citaj(Path(folder) / FAJL_GOTOVIH)
    if (izvor, slika) not in {(r["izvor"], r["slika"]) for r in redovi}:
        redovi.append({"izvor": izvor, "slika": slika})
    _pisi(Path(folder) / FAJL_GOTOVIH, ["izvor", "slika"], redovi)


def tacke_reda(r: dict) -> list[tuple[float, float]]:
    return [(float(r[f"{t}x"]), float(r[f"{t}y"])) for t in ("g", "r", "b1", "b2")]


# ---------- spiskovi slika ----------

def putanja_kosnice(putanje: dict) -> Path:
    """Folder sa slikama uzorka iz košnice (putanje.kosnica u config_lokalno.yaml)."""
    if not putanje.get("kosnica"):
        raise SystemExit("U config_lokalno.yaml nedostaje putanje.kosnica (folder sa slikama uzorka iz košnice).")
    folder = Path(putanje["kosnica"]).expanduser()
    if not folder.is_dir():
        raise SystemExit(f"Folder putanje.kosnica ne postoji: {folder}")
    return folder


def ucitaj_uzorak(folder: Path) -> list[dict]:
    """Redovi ``kosnica_uzorak.csv`` (u folderu uzorka ili folderu iznad njega)."""
    for f in (Path(folder) / FAJL_UZORKA, Path(folder).parent / FAJL_UZORKA):
        if f.is_file():
            return _citaj(f)
    raise SystemExit(f"Nema {FAJL_UZORKA} u {folder} ni u {Path(folder).parent}.")


def slike_beealarmed(podjela: list[dict], broj: int = BROJ_BEEALARMED, seed: int = 42) -> list[dict]:
    """``broj`` nasumičnih train slika (obje klase), za ručnu provjeru automatskih mjera."""
    train = sorted((r["ime"], r["klasa"]) for r in podjela if r["dio"] == "train")
    return [{"ime": ime, "klasa": klasa} for ime, klasa in random.Random(seed).sample(train, broj)]


# ---------- prozori ----------

class _Mis:
    """Bilježi klikove lijevim dugmetom, u koordinatama slike ispod trake sa uputstvom (visine ``pomak``)."""

    def __init__(self, pomak: int = 0, najvise: int | None = None):
        self.klikovi = []
        self.pomak = pomak
        self.najvise = najvise

    def __call__(self, dogadjaj, x, y, *_):
        import cv2

        if dogadjaj != cv2.EVENT_LBUTTONDOWN or y < self.pomak:
            return
        if self.najvise is None or len(self.klikovi) < self.najvise:
            self.klikovi.append((x, y - self.pomak))


NAZIVI_TACAKA = ["vrh glave", "vrh zatka", "najsiri dio - lijevo", "najsiri dio - desno"]


def _traka(sirina: int, linije: list[str]):
    import cv2
    import numpy as np

    t = np.full((24 * len(linije) + 8, sirina, 3), 255, np.uint8)
    for i, s in enumerate(linije):
        cv2.putText(t, s, (6, 20 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return t


def izmjeri_pcelu(slika_rgb, naslov: str, uvecanje: float = 1.0, moze_vece: bool = False):
    """4 klika na ``slika_rgb`` (prikazana puta ``uvecanje``); vrati (tačke u pikselima slike, markirana, boja),
    None (odustala) ili ``VECE`` (tipka v, ako je ``moze_vece``)."""
    import cv2
    import numpy as np

    from varoa.kosnica.razlike import elipsa_iz_klikova

    prikaz = cv2.resize(slika_rgb, None, fx=uvecanje, fy=uvecanje, interpolation=cv2.INTER_CUBIC)
    mis = _Mis(pomak=_traka(10, ["", ""]).shape[0], najvise=4)
    cv2.namedWindow(naslov)
    cv2.setMouseCallback(naslov, mis)
    while True:
        p = prikaz.copy()
        for i, (x, y) in enumerate(mis.klikovi[:4]):
            cv2.circle(p, (x, y), 4, (255, 0, 0) if i < 2 else (0, 0, 255), -1)
        if len(mis.klikovi) >= 2:
            cv2.line(p, mis.klikovi[0], mis.klikovi[1], (255, 0, 0), 1)
        n = len(mis.klikovi)
        if n >= 4:
            e = elipsa_iz_klikova(*mis.klikovi[:4])
            cv2.ellipse(p, (int(e["cx"]), int(e["cy"])), (int(e["sirina"] / 2), int(e["duzina"] / 2)), e["ugao"],
                        0, 360, (0, 200, 0), 2)
            uputa = ["Enter = sacuvaj    m = markirana pcela (pa boja oznake)", "r = ponovo    Esc = odustani"]
        else:
            uputa = [f"klik {n + 1}/4: {NAZIVI_TACAKA[n]}",
                     "r = ponovo    Esc = odustani" + ("    v = veci dio slike" if moze_vece else "")]
        cv2.imshow(naslov, cv2.cvtColor(np.vstack([_traka(p.shape[1], uputa), p]), cv2.COLOR_RGB2BGR))
        tipka = cv2.waitKey(30) & 0xFF
        if tipka == 27:
            cv2.destroyWindow(naslov)
            return None
        if tipka == ord("r"):
            mis.klikovi.clear()
            continue
        if tipka == ord("v") and moze_vece:
            cv2.destroyWindow(naslov)
            return VECE
        if n >= 4 and tipka in (13, 10, ord("m")):
            boja, markirana = "", tipka == ord("m")
            if markirana:
                cv2.imshow(naslov, cv2.cvtColor(np.vstack([_traka(p.shape[1], [
                    "boja oznake: " + "  ".join(f"{k} = {v}" for k, v in BOJE_OZNAKE.items()), "Esc = nazad"]), p]),
                    cv2.COLOR_RGB2BGR))
                t2 = chr(cv2.waitKey(0) & 0xFF).lower()
                if t2 not in BOJE_OZNAKE:
                    continue
                boja = BOJE_OZNAKE[t2]
            cv2.destroyWindow(naslov)
            return [(x / uvecanje, y / uvecanje) for x, y in mis.klikovi[:4]], markirana, boja


def mjeri_kosnicu(folder_slika: Path, uzorak: list[dict], izlaz: Path, sirina_pregleda: int = SIRINA_PREGLEDA,
                  pola_izreza: int = POLA_IZREZA) -> None:
    """Prolazak kroz slike iz košnice: klik na pčelu → 4 klika u uvećanom dijelu."""
    import cv2
    import numpy as np
    from PIL import Image

    from varoa.kosnica.razlike import elipsa_iz_klikova

    naslov = "Kosnica (#99) - klik na cijelu pcelu"
    gotove = gotove_slike(izlaz)
    preostale = [r for r in uzorak if (KOSNICA, r["ime"]) not in gotove]
    print(f"Slika: {len(uzorak)}, preostalo: {len(preostale)}")
    for red in preostale:
        ime = red["ime"]
        with Image.open(Path(folder_slika) / ime) as f:
            rgb = np.asarray(f.convert("RGB"))
        faktor = sirina_pregleda / rgb.shape[1]
        manja = cv2.resize(rgb, None, fx=faktor, fy=faktor, interpolation=cv2.INTER_AREA)
        mis = _Mis(pomak=_traka(10, ["", ""]).shape[0])
        cv2.namedWindow(naslov)
        cv2.setMouseCallback(naslov, mis)
        while True:
            p = manja.copy()
            pcele = [r for r in ucitaj_klikove(izlaz) if r["izvor"] == KOSNICA and r["slika"] == ime]
            for r in pcele:
                e = elipsa_iz_klikova(*tacke_reda(r))
                cv2.ellipse(p, (int(e["cx"] * faktor), int(e["cy"] * faktor)),
                            (max(1, int(e["sirina"] * faktor / 2)), max(1, int(e["duzina"] * faktor / 2))), e["ugao"],
                            0, 360, (0, 220, 0), 2)
            uputa = [f"slika br. {red.get('br', '?')}  ({red.get('priblizno_pcela', '?')} pcela priblizno; "
                     f"izmjereno {len(pcele)})",
                     "klik na pcelu = uvecaj    n = sve cijele pcele izmjerene    b = obrisi zadnju    q = kraj"]
            cv2.imshow(naslov, cv2.cvtColor(np.vstack([_traka(p.shape[1], uputa), p]), cv2.COLOR_RGB2BGR))
            tipka = cv2.waitKey(30) & 0xFF
            if tipka == ord("q"):
                cv2.destroyAllWindows()
                print("Prekinuto – nastavi istom komandom.")
                return
            if tipka == ord("n"):
                oznaci_gotovu(izlaz, KOSNICA, ime)
                break
            if tipka == ord("b"):
                obrisi_zadnju_pcelu(izlaz, KOSNICA, ime)
                continue
            if mis.klikovi:
                x, y = mis.klikovi.pop()
                mis.klikovi.clear()
                cx, cy = int(x / faktor), int(y / faktor)
                pola = pola_izreza
                while True:
                    x0, y0 = max(cx - pola, 0), max(cy - pola, 0)
                    dio = rgb[y0:cy + pola, x0:cx + pola]
                    uvecanje = min(1.5, EKRAN_IZREZA / max(dio.shape[:2]))
                    rezultat = izmjeri_pcelu(dio, "Pcela - 4 klika", uvecanje=uvecanje, moze_vece=True)
                    if rezultat != VECE:
                        break
                    pola = int(pola * 1.5)
                if rezultat:
                    tacke, markirana, boja = rezultat
                    dodaj_pcelu(izlaz, KOSNICA, ime, [(tx + x0, ty + y0) for tx, ty in tacke], markirana, boja)
    cv2.destroyAllWindows()
    print("Sve slike su pregledane.")


def mjeri_beealarmed(dataset: Path, slike: list[dict], izlaz: Path, uvecanje: float = 3.0) -> None:
    """4 klika na svakoj od ``slike`` (BeeAlarmed train), za poređenje sa automatskom elipsom."""
    import numpy as np
    from PIL import Image

    gotove = gotove_slike(izlaz)
    preostale = [s for s in slike if (BEEALARMED, s["ime"]) not in gotove]
    print(f"BeeAlarmed: {len(slike)} slika, preostalo: {len(preostale)}")
    for s in preostale:
        with Image.open(Path(dataset) / "train" / s["klasa"] / s["ime"]) as f:
            rgb = np.asarray(f.convert("RGB"))
        rezultat = izmjeri_pcelu(rgb, "BeeAlarmed - 4 klika (Esc = kraj rada)", uvecanje)
        if rezultat is None:
            print("Prekinuto – nastavi istom komandom.")
            return
        tacke, markirana, boja = rezultat
        dodaj_pcelu(izlaz, BEEALARMED, s["ime"], tacke, markirana, boja)
        oznaci_gotovu(izlaz, BEEALARMED, s["ime"])
    print("Sve BeeAlarmed slike su izmjerene.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Ručno mjerenje pčela klikovima (#99).")
    parser.add_argument("--beealarmed", action="store_true", help=f"{BROJ_BEEALARMED} BeeAlarmed train slika")
    parser.add_argument("--slika", metavar="BROJ",
                        help="ponovo otvori samo ovu sliku iz košnice (broj iz kolone br), i kad je već završena")
    parser.add_argument("--pregled", action="store_true",
                        help="snimi sve slike sa ucrtanim pčelama u 99_kosnica/pregled")
    parser.add_argument("--markiraj", nargs=3, metavar=("SLIKA", "PCELA", "BOJA"),
                        help="naknadno označi pčelu kao markiranu: broj slike, broj pčele, boja oznake")
    parser.add_argument("--sirina", type=int, default=SIRINA_PREGLEDA,
                        help="širina prikaza cijele slike iz košnice (px); manje ako prozor ne stane na ekran")
    parser.add_argument("--izrez", type=int, default=2 * POLA_IZREZA,
                        help="početna veličina uvećanog dijela oko pčele (originalni px); tipka v ga povećava")
    args = parser.parse_args(argv)

    from varoa.konfiguracija import ucitaj_konfiguraciju
    from varoa.podaci.priprema import FAJL_PODJELE

    putanje = ucitaj_konfiguraciju()["putanje"]
    izlaz = Path(putanje["rezultati"]) / FOLDER
    if args.beealarmed:
        with open(Path(putanje["dataset"]) / FAJL_PODJELE, newline="", encoding="utf-8") as f:
            podjela = list(csv.DictReader(f))
        mjeri_beealarmed(putanje["dataset"], slike_beealarmed(podjela), izlaz)
    else:
        folder = putanja_kosnice(putanje)
        uzorak = ucitaj_uzorak(folder)
        if args.pregled:
            print(f"Slike za pregled → {snimi_pregled(folder, uzorak, izlaz)}")
            return
        if args.markiraj:
            slika, pcela, boja = args.markiraj
            red = nadji_u_uzorku(uzorak, slika)
            markiraj(izlaz, KOSNICA, red["ime"], int(pcela), boja)
            print(f"Slika br. {red.get('br')}, pčela {pcela}: markirana, oznaka {boja}.")
            return
        if args.slika:
            red = nadji_u_uzorku(uzorak, args.slika)
            vrati_sliku(izlaz, KOSNICA, red["ime"])
            uzorak = [red]
        mjeri_kosnicu(folder, uzorak, izlaz, args.sirina, args.izrez // 2)


if __name__ == "__main__":
    main()
