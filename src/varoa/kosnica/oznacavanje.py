"""Označavanje varoe na slikama iz košnice (#114) – tri koraka, sve lokalno (van repoa).

Upotreba (iz korijena repoa, sa aktivnim .venv; u ``config_lokalno.yaml`` putanje.kosnica_sve = folder sa
slikama iz košnice, u podfolderima po košnici i danu)::

    python -m varoa.kosnica.oznacavanje stanje              # koliko je slika i pčela označeno
    python -m varoa.kosnica.oznacavanje slike               # korak 1: cijela slika – ima li varoe?
    python -m varoa.kosnica.oznacavanje slike --po-grupi 50 # dodaj slike (prvih 30 ostaje, ista nasumičnost)
    python -m varoa.kosnica.oznacavanje slike --sve --grupa "Kosnica 1 01-08-2026"   # SVE slike jedne košnice, redom
    python -m varoa.kosnica.oznacavanje pcele               # korak 2: svaka pčela sa slika "v" i "a"
    python -m varoa.kosnica.oznacavanje skup                # korak 3: prevedene pčele + podjela.csv
    python -m varoa.kosnica.oznacavanje kandidati           # BRŽE: samo isječci pčela iz pcele.csv (#105)
    python -m varoa.kosnica.oznacavanje provjera            # pregled nasumičnih "bez varoe" iz podjele #117
    python -m varoa.kosnica.oznacavanje podjela             # podjela #117 sa provjerenim oznakama → #114
    python -m varoa.kosnica.oznacavanje grinje              # krug oko svake grinje (train pčele sa varoom)

**Korak 1 – slike.** Grupa je folder prvog nivoa (košnica i dan, npr. "Kosnica 1 31-08-2026"), a podgrupa
folder u kojem je slika (npr. ".../Slike6"). Iz svake podgrupe uzme se ``--po-grupi`` nasumičnih slika
(seed 42; povećanje broja samo dodaje nove). Sa ``--sve`` se uzimaju **sve** slike, redom po vremenu
(``--grupa`` ograniči na jednu košnicu i dan; ostale se dodaju kasnije istom komandom). Prozor pokazuje
cijelu sliku umanjeno:

- ``v`` = na slici ima varoe, ``n`` = nema, ``a`` = nisam sigurna (ide i u korak 2);
- klik mišem = uvećan dio slike oko klika (bilo koja tipka ga zatvara);
- ``b`` = nazad (poništi zadnju oznaku), ``q`` = kraj (nastavlja se gdje je stalo).

**Korak 2 – pčele.** Za slike označene ``v`` ili ``a``: izdvajanje (#100) i prevođenje (#101); za svaku
pčelu prozor pokazuje gdje je na slici (crveni okvir), uvećan isječak i prevedenu sliku (BeeAlarmed format):

- ``v`` = ova pčela ima varou, ``n`` = nema, ``a`` = ne vidi se;
- ``b`` = nazad, ``q`` = kraj. ``--i-odbacene``: i pčele koje je #100 odbacio (rub, mutna, spojene...).

Pčele sa slika označenih ``n`` su bez varoe i ne označavaju se pojedinačno.

**Korak 3 – skup.** Prevedene pčele (``v`` → varoa, ``n`` → bez_varoe; ``a`` se izostavlja) se snime u
``<rezultati>/114_kosnica/skup/<dio>/<klasa>/`` sa ``podjela.csv`` u istom obliku kao BeeAlarmed dataset,
pa postojeći alati (``slike_dijela``, ``ucitaj_sliku``, evaluacija) rade i na njemu. Podjela na
train / val / test ide **po grupi** (košnica i dan – svi njeni podfolderi zajedno), jer se ista pčela
vidi na više uzastopnih slika.

**Kandidati (brži put).** Umjesto cijelih slika, prikazuju se samo isječci pčela iz ``pcele.csv``
(izlaz #105: original, okvir, p_cnn, skor_klasicno), redom: naizmjenično najsumnjivije po CNN-u, po
klasičnoj grani i ``--nasumicnih`` nasumičnih (seed 42; one služe za pošten test, jer pčele birane
po modelu daju prelijep rezultat za taj model). Skorovi se NE prikazuju (slijepo označavanje, kao #59).
``v`` / ``n`` / ``a`` po pčeli, ``z`` = veći isječak, ``b`` = nazad, ``q`` = kraj.

**Provjera podjele (#117).** U zajedničkoj podjeli (``podjela_kosnica.csv``, ``varoa.kosnica.podjela``)
nasumični negativni (izvor "nasumicno") su "bez varoe" samo po odluci modela. ``provjera`` ih prikazuje
jednog po jednog (test pa val pa train, unutar dijela nasumično), isto kao ``kandidati``; ``podjela`` zatim
upiše provjerene oznake: ``v`` → 1, ``n`` → 0, ``a`` se izbacuje; pčele iz ručnog pregleda (#105) ostaju.
Pravila ocjene (#105, sa pčelarom): sitne roze ili crvene tačke, odsjaji i narandžaste mrlje (polen) NISU grinja.

**Krugovi oko grinja.** Za analizu osobina (notebook 114) treba znati GDJE je grinja. ``grinje`` prikaže
svaku **train** pčelu sa varoom (pregled #105 i provjera ``v``) i oko svake grinje se nacrta krug: pritisni
mišem u centar grinje i povuci do ruba. ``n`` = gotovo sa ovom pčelom (sljedeća), ``c`` = obriši krugove
ove pčele, ``a`` = ne vidim grinju (pčela se izostavlja), ``z`` = veći isječak, ``b`` = nazad, ``q`` = kraj.
Val i test pčele se namjerno ne prikazuju (ostaju netaknute za procjenu).

Sve oznake su u ``<putanje.rezultati>/114_kosnica/`` (imena slika – van repoa).
"""

from __future__ import annotations

import argparse
import csv
import random
from datetime import datetime
from pathlib import Path

FOLDER = "114_kosnica"
FAJL_IZBORA = "izbor_slika.csv"
FAJL_SLIKA = "oznake_slika.csv"
FAJL_PCELA = "oznake_pcela.csv"
FOLDER_SKUPA = "skup"
FAJL_KANDIDATA = "oznake_kandidata.csv"
FAJL_KRUGOVA = "grinje_krugovi.csv"
FAJL_PCELA_105 = "pcele.csv"
FAJL_PODJELE_117 = "podjela_kosnica.csv"
FAJL_PODJELE_114 = "podjela_114.csv"
REDOSLIJED_DIJELOVA = ("test", "val", "train")
NASUMICNIH = 150
IZVORI = ("cnn", "klasicna", "nasumicno")
FAJL_PODJELE = "podjela.csv"

OZNAKE = {"v": "varoa", "n": "bez_varoe", "a": "nesigurno"}
KLASE = ("bez_varoe", "varoa")
EKSTENZIJE = (".jpg", ".jpeg", ".png")
PO_GRUPI = 30
SIRINA_PREGLEDA = 1500          # px: cijela slika košnice umanjena na ovu širinu
POLA_IZREZA = 500               # px: uvećan dio je 1000 × 1000 originalnih piksela oko klika
EKRAN_IZREZA = 800              # px: uvećan dio se prikazuje najviše ovoliko velik


# ---------- fajlovi ----------

def _citaj(fajl: Path) -> list[dict]:
    if not Path(fajl).is_file():
        return []
    with open(fajl, newline="", encoding="utf-8-sig") as f:
        return [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]


def _pisi(fajl: Path, kolone: list[str], redovi: list[dict]) -> None:
    Path(fajl).parent.mkdir(parents=True, exist_ok=True)
    with open(fajl, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, kolone, extrasaction="ignore")
        w.writeheader()
        w.writerows(redovi)


def putanja_svih(putanje: dict) -> Path:
    """Folder sa svim slikama iz košnice (putanje.kosnica_sve u config_lokalno.yaml)."""
    if not putanje.get("kosnica_sve"):
        raise SystemExit("U config_lokalno.yaml nedostaje putanje.kosnica_sve (folder sa slikama iz košnice).")
    folder = Path(putanje["kosnica_sve"]).expanduser()
    if not folder.is_dir():
        raise SystemExit(f"Folder putanje.kosnica_sve ne postoji: {folder}")
    return folder


# ---------- korak 1: izbor i oznake slika ----------

def nadji_slike(korijen: Path) -> list[dict]:
    """Sve slike ispod ``korijen`` (rekurzivno): {"slika": relativna putanja sa "/", "grupa": folder prvog
    nivoa (košnica i dan; "." za slike u samom korijenu), "podgrupa": folder u kojem je slika}."""
    korijen = Path(korijen)
    slike = []
    for p in sorted(korijen.rglob("*")):
        if p.is_file() and p.suffix.lower() in EKSTENZIJE:
            rel = p.relative_to(korijen)
            grupa = rel.parts[0] if len(rel.parts) > 1 else "."
            slike.append({"slika": rel.as_posix(), "grupa": grupa, "podgrupa": rel.parent.as_posix()})
    return slike


def izaberi_slike(slike: list[dict], po_grupi: int | None, seed: int = 42) -> list[dict]:
    """Do ``po_grupi`` nasumičnih slika iz svake podgrupe; ``None`` = sve slike, redom po putanji (po vremenu).
    Redoslijed unutar podgrupe zavisi samo od seed-a
    i podgrupe, pa veći ``po_grupi`` daje iste slike kao manji, plus nove. Izlaz je izmiješan po podgrupama
    (da se pri označavanju ne gleda dugo ista košnica), takođe ponovljivo."""
    if po_grupi is None:
        return sorted(slike, key=lambda s: s["slika"])
    podgrupe: dict[str, list[dict]] = {}
    for s in slike:
        podgrupe.setdefault(s.get("podgrupa", s["grupa"]), []).append(s)
    izbor = []
    for g in sorted(podgrupe):
        redom = sorted(podgrupe[g], key=lambda s: s["slika"])
        random.Random(f"{seed}-{g}").shuffle(redom)
        izbor += [dict(s, redni=i, kljuc=g) for i, s in enumerate(redom[:po_grupi])]
    izbor.sort(key=lambda s: (s["redni"], random.Random(f"{seed}-{s['kljuc']}").random()))
    return [{k: v for k, v in s.items() if k != "kljuc"} for s in izbor]


def ucitaj_izbor(folder: Path) -> list[dict]:
    return _citaj(Path(folder) / FAJL_IZBORA)


def dopuni_izbor(folder: Path, korijen: Path, po_grupi: int | None, seed: int = 42,
                 grupa: str | None = None) -> list[dict]:
    """Izbor slika za označavanje; postojeći izbor ostaje, dodaju se samo nove slike (veći ``po_grupi``,
    ``None`` = sve). ``grupa``: samo slike te košnice i dana (folder prvog nivoa)."""
    staro = ucitaj_izbor(folder)
    imena = {r["slika"] for r in staro}
    slike = nadji_slike(korijen)
    if grupa is not None:
        slike = [s for s in slike if s["grupa"] == grupa]
        if not slike:
            grupe = sorted({s["grupa"] for s in nadji_slike(korijen)})
            raise SystemExit(f"Nema grupe '{grupa}'. Postoje: {', '.join(grupe)}")
    novo = [s for s in izaberi_slike(slike, po_grupi, seed) if s["slika"] not in imena]
    izbor = staro + [{"slika": s["slika"], "grupa": s["grupa"], "podgrupa": s["podgrupa"]} for s in novo]
    _pisi(Path(folder) / FAJL_IZBORA, ["slika", "grupa", "podgrupa"], izbor)
    return izbor


def ucitaj_oznake_slika(folder: Path) -> dict[str, str]:
    """{slika: oznaka}; kasnija oznaka iste slike vrijedi."""
    return {r["slika"]: r["oznaka"] for r in _citaj(Path(folder) / FAJL_SLIKA)}


def dodaj_oznaku_slike(folder: Path, slika: str, oznaka: str) -> None:
    if oznaka not in OZNAKE.values():
        raise ValueError(f"Nepoznata oznaka '{oznaka}'.")
    redovi = _citaj(Path(folder) / FAJL_SLIKA)
    redovi.append({"slika": slika, "oznaka": oznaka, "vrijeme": datetime.now().isoformat(timespec="seconds")})
    _pisi(Path(folder) / FAJL_SLIKA, ["slika", "oznaka", "vrijeme"], redovi)


def ponisti_zadnju(folder: Path, fajl: str) -> dict | None:
    """Obriši zadnji red fajla oznaka (tipka b); vrati obrisani red ili None."""
    redovi = _citaj(Path(folder) / fajl)
    if not redovi:
        return None
    zadnji = redovi.pop()
    _pisi(Path(folder) / fajl, list(zadnji), redovi)
    return zadnji


def neoznacene(izbor: list[dict], oznake: dict[str, str]) -> list[dict]:
    return [s for s in izbor if s["slika"] not in oznake]


# ---------- korak 2: oznake pčela ----------

def ucitaj_oznake_pcela(folder: Path) -> dict[tuple[str, int], dict]:
    """{(slika, izrez): red}; kasnija oznaka iste pčele vrijedi."""
    return {(r["slika"], int(r["izrez"])): r for r in _citaj(Path(folder) / FAJL_PCELA)}


KOLONE_PCELA = ["slika", "izrez", "x", "y", "w", "h", "razlog", "oznaka", "vrijeme"]


def dodaj_oznaku_pcele(folder: Path, slika: str, izrez: int, okvir, razlog: str | None, oznaka: str) -> None:
    if oznaka not in OZNAKE.values():
        raise ValueError(f"Nepoznata oznaka '{oznaka}'.")
    redovi = _citaj(Path(folder) / FAJL_PCELA)
    x, y, w, h = (int(v) for v in okvir)
    redovi.append({"slika": slika, "izrez": izrez, "x": x, "y": y, "w": w, "h": h, "razlog": razlog or "",
                   "oznaka": oznaka, "vrijeme": datetime.now().isoformat(timespec="seconds")})
    _pisi(Path(folder) / FAJL_PCELA, KOLONE_PCELA, redovi)


def slike_za_pcele(oznake_slika: dict[str, str]) -> list[str]:
    """Slike čije se pčele označavaju pojedinačno: "varoa" i "nesigurno"."""
    return sorted(s for s, o in oznake_slika.items() if o in (OZNAKE["v"], OZNAKE["a"]))


def izrezi_za_oznacavanje(izrezi, i_odbacene: bool = False) -> list[tuple[int, object]]:
    """(redni broj izreza u izlazu #100, izrez) za pčele koje se označavaju."""
    return [(i, iz) for i, iz in enumerate(izrezi) if i_odbacene or iz.razlog is None]


# ---------- korak 3: skup podataka ----------

def klasa_pcele(oznaka_slike: str, oznaka_pcele: str | None) -> str | None:
    """Klasa pčele za skup: sa slike "bez_varoe" → bez_varoe; inače oznaka pčele; "nesigurno" → None."""
    if oznaka_slike == OZNAKE["n"]:
        return "bez_varoe"
    if oznaka_pcele in KLASE:
        return oznaka_pcele
    return None


def podijeli_grupe(grupe: list[str], udjeli=(0.6, 0.2, 0.2), seed: int = 42) -> dict[str, str]:
    """Grupa → dio ("train" / "val" / "test"): grupe se izmiješaju i dijele po broju, cijela grupa u
    jednom dijelu (bez curenja iste pčele između dijelova). Svaki dio dobije bar jednu grupu kad ih ima ≥ 3."""
    if abs(sum(udjeli) - 1) > 1e-9:
        raise ValueError("Udjeli moraju davati 1.")
    redom = sorted(set(grupe))
    random.Random(seed).shuffle(redom)
    n = len(redom)
    n_val = max(1, round(udjeli[1] * n)) if n >= 3 else 0
    n_test = max(1, round(udjeli[2] * n)) if n >= 3 else 0
    n_train = n - n_val - n_test
    dio = {}
    for i, g in enumerate(redom):
        dio[g] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
    return dio


def ime_u_skupu(slika: str, izrez: int) -> str:
    """Jedinstveno ime prevedene pčele: putanja slike bez ekstenzije, "/" → "__", plus redni broj izreza."""
    return f"{Path(slika).with_suffix('').as_posix().replace('/', '__')}__{izrez:02d}.png"


def brojevi_skupa(podjela: list[dict]) -> list[dict]:
    """Broj pčela i grupa po dijelu i klasi (za results/ – bez imena slika)."""
    zbir: dict[tuple[str, str], dict] = {}
    for r in podjela:
        z = zbir.setdefault((r["dio"], r["klasa"]), {"dio": r["dio"], "klasa": r["klasa"], "pcela": 0,
                                                      "grupa": set()})
        z["pcela"] += 1
        z["grupa"].add(r["grupa"])
    red = {"train": 0, "val": 1, "test": 2}
    return [{"dio": z["dio"], "klasa": z["klasa"], "pcela": z["pcela"], "grupa": len(z["grupa"])}
            for _, z in sorted(zbir.items(), key=lambda kv: (red.get(kv[0][0], 9), kv[0][1]))]


def napravi_skup(korijen: Path, folder: Path, udjeli=(0.6, 0.2, 0.2), seed: int = 42,
                 postavke_prevoda: dict | None = None) -> list[dict]:
    """Korak 3: prevedene pčele sa oznakom u ``<folder>/skup/<dio>/<klasa>/`` i ``podjela.csv``.

    Slike "bez_varoe": sve dobre pčele (#100); slike "varoa" / "nesigurno": pčele sa oznakom v / n.
    """
    import numpy as np
    from PIL import Image

    from varoa.kosnica.izdvajanje import izdvoji_pcele
    from varoa.kosnica.prevodjenje import balans_za, u_beealarmed
    from varoa.kosnica.prevodjenje import ucitaj_postavke as postavke_prevoda_iz_fajla

    pp = postavke_prevoda or postavke_prevoda_iz_fajla()
    folder = Path(folder)
    grupe = {r["slika"]: r["grupa"] for r in ucitaj_izbor(folder)}
    oznake_s = ucitaj_oznake_slika(folder)
    oznake_p = ucitaj_oznake_pcela(folder)
    dio_grupe = podijeli_grupe([grupe[s] for s in oznake_s], udjeli, seed)
    skup = folder / FOLDER_SKUPA
    podjela = []
    for slika, oznaka_s in sorted(oznake_s.items()):
        if oznaka_s == OZNAKE["n"]:
            trebaju = None                                       # sve dobre pčele
        else:
            trebaju = {i: r["oznaka"] for (s, i), r in oznake_p.items() if s == slika}
            if not any(klasa_pcele(oznaka_s, o) for o in trebaju.values()):
                continue
        with Image.open(Path(korijen) / slika) as f:
            cijela = np.asarray(f.convert("RGB"))
        izrezi = izdvoji_pcele(cijela)
        for i, iz in enumerate(izrezi):
            if trebaju is None and iz.razlog is not None:
                continue
            klasa = klasa_pcele(oznaka_s, None if trebaju is None else trebaju.get(i))
            if klasa is None:
                continue
            dio = dio_grupe[grupe[slika]]
            ime = ime_u_skupu(slika, i)
            cilj = skup / dio / klasa / ime
            cilj.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(u_beealarmed(iz, pp, balans_za(cijela, pp)).slika).save(cilj)
            podjela.append({"ime": ime, "klasa": klasa, "dio": dio, "grupa": grupe[slika]})
    _pisi(skup / FAJL_PODJELE, ["ime", "klasa", "dio", "grupa"], podjela)
    return podjela


# ---------- stanje ----------

def stanje(folder: Path) -> dict:
    izbor = ucitaj_izbor(folder)
    os_ = ucitaj_oznake_slika(folder)
    op = ucitaj_oznake_pcela(folder)
    po_oznaci_s = {o: sum(v == o for v in os_.values()) for o in OZNAKE.values()}
    po_oznaci_p = {o: sum(r["oznaka"] == o for r in op.values()) for o in OZNAKE.values()}
    gotove_za_pcele = {s for s, _ in op}
    po_grupi = {}
    for r in izbor:
        g = po_grupi.setdefault(r["grupa"], {"izabrano": 0, "oznaceno": 0, "varoa": 0})
        g["izabrano"] += 1
        g["oznaceno"] += r["slika"] in os_
        g["varoa"] += os_.get(r["slika"]) == OZNAKE["v"]
    return {"po_grupi": po_grupi, "izabrano_slika": len(izbor), "oznaceno_slika": len(os_), "slike": po_oznaci_s,
            "slika_za_pcele": len(slike_za_pcele(os_)),
            "slika_sa_oznacenim_pcelama": len(gotove_za_pcele), "pcele": po_oznaci_p}


# ---------- prozori ----------

def _traka(sirina: int, linije: list[str]):
    import cv2
    import numpy as np

    t = np.full((24 * len(linije) + 8, sirina, 3), 255, np.uint8)
    for i, s in enumerate(linije):
        cv2.putText(t, s, (6, 20 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return t


def _umanji(slika, sirina: int):
    import cv2

    f = min(1.0, sirina / slika.shape[1])
    return cv2.resize(slika, (round(slika.shape[1] * f), round(slika.shape[0] * f)), interpolation=cv2.INTER_AREA), f


def _uvecan_dio(slika, x: int, y: int):
    """Dio 1000 × 1000 originalnih px oko (x, y), prikazan najviše EKRAN_IZREZA px."""
    h, w = slika.shape[:2]
    x0, y0 = max(0, x - POLA_IZREZA), max(0, y - POLA_IZREZA)
    dio = slika[y0:min(h, y + POLA_IZREZA), x0:min(w, x + POLA_IZREZA)]
    return _umanji(dio, EKRAN_IZREZA)[0]


def _tipka(cv2, cekaj: int = 30) -> str:
    k = cv2.waitKey(cekaj) & 0xFF
    return "" if k == 255 else chr(k).lower()


def oznaci_slike(korijen: Path, folder: Path, po_grupi: int | None = PO_GRUPI, sirina: int = SIRINA_PREGLEDA,
                 grupa: str | None = None) -> None:
    """Korak 1 (prozor): v / n / a po slici, klik = uvećan dio, b = nazad, q = kraj."""
    import cv2
    import numpy as np
    from PIL import Image

    izbor = dopuni_izbor(folder, korijen, po_grupi, grupa=grupa)
    if grupa is not None:
        izbor = [s for s in izbor if s["grupa"] == grupa]
    naslov = "Oznacavanje slika (v / n / a)"
    while True:
        oznake = ucitaj_oznake_slika(folder)
        ostale = neoznacene(izbor, oznake)
        if not ostale:
            print(f"Sve izabrane slike su označene ({len(izbor)}).")
            break
        s = ostale[0]
        with Image.open(Path(korijen) / s["slika"]) as f:
            slika = np.asarray(f.convert("RGB"))
        prikaz, faktor = _umanji(slika, sirina)
        uputa = [f"slika {len(oznake) + 1}/{len(izbor)}  |  {s.get('podgrupa') or s['grupa']}",
                 "v = ima varoe   n = nema   a = nisam sigurna   klik = uvecaj   b = nazad   q = kraj"]
        traka = _traka(prikaz.shape[1], uputa)
        klik = []
        cv2.namedWindow(naslov)
        cv2.setMouseCallback(naslov, lambda d, x, y, *_: klik.append((x, y - traka.shape[0]))
                             if d == cv2.EVENT_LBUTTONDOWN and y >= traka.shape[0] else None)
        cv2.imshow(naslov, cv2.cvtColor(np.vstack([traka, prikaz]), cv2.COLOR_RGB2BGR))
        while True:
            t = _tipka(cv2)
            if klik:
                x, y = klik.pop()
                cv2.imshow("Uvecano (bilo koja tipka)", cv2.cvtColor(
                    _uvecan_dio(slika, round(x / faktor), round(y / faktor)), cv2.COLOR_RGB2BGR))
                cv2.waitKey(0)
                cv2.destroyWindow("Uvecano (bilo koja tipka)")
            if t in OZNAKE:
                dodaj_oznaku_slike(folder, s["slika"], OZNAKE[t])
                break
            if t == "b":
                zadnji = ponisti_zadnju(folder, FAJL_SLIKA)
                print("Poništeno:" if zadnji else "Nema šta poništiti.", zadnji["slika"] if zadnji else "")
                break
            if t == "q":
                cv2.destroyAllWindows()
                print(stanje(folder))
                return
    cv2.destroyAllWindows()


def _prikaz_pcele(slika, iz, prevod, sirina: int):
    """Gore: cijela slika umanjeno sa crvenim okvirom pčele; dolje: isječak (visina 600) i prevod (2×)."""
    import cv2
    import numpy as np

    pregled, f = _umanji(slika, sirina)
    x, y, w, h = iz.okvir
    cv2.rectangle(pregled, (round(x * f), round(y * f)), (round((x + w) * f), round((y + h) * f)), (230, 0, 0), 3)
    isjecak = iz.slika
    isjecak = cv2.resize(isjecak, (max(1, round(isjecak.shape[1] * 600 / isjecak.shape[0])), 600))
    prev = cv2.resize(prevod, (300, 600), interpolation=cv2.INTER_NEAREST)
    dolje = np.hstack([isjecak, np.full((600, 10, 3), 255, np.uint8), prev])
    dolje, _ = _umanji(dolje, pregled.shape[1])
    sir = max(pregled.shape[1], dolje.shape[1])
    pad = [np.pad(p, ((0, 6), (0, sir - p.shape[1]), (0, 0)), constant_values=255) for p in (pregled, dolje)]
    return np.vstack(pad)


def oznaci_pcele(korijen: Path, folder: Path, i_odbacene: bool = False, sirina: int = 1100) -> None:
    """Korak 2 (prozor): v / n / a po pčeli na slikama "varoa" i "nesigurno", b = nazad, q = kraj."""
    import cv2
    import numpy as np
    from PIL import Image

    from varoa.kosnica.izdvajanje import izdvoji_pcele
    from varoa.kosnica.prevodjenje import balans_za, u_beealarmed, ucitaj_postavke

    pp = ucitaj_postavke()
    naslov = "Oznacavanje pcela (v / n / a)"
    slike = slike_za_pcele(ucitaj_oznake_slika(folder))
    for k, ime in enumerate(slike, 1):
        with Image.open(Path(korijen) / ime) as f:
            cijela = np.asarray(f.convert("RGB"))
        pcele = izrezi_za_oznacavanje(izdvoji_pcele(cijela), i_odbacene)
        j = 0
        while j < len(pcele):
            gotove = ucitaj_oznake_pcela(folder)
            i, iz = pcele[j]
            if (ime, i) in gotove:
                j += 1
                continue
            prevod = u_beealarmed(iz, pp, balans_za(cijela, pp)).slika
            p = _prikaz_pcele(cijela, iz, prevod, sirina)
            uputa = [f"slika {k}/{len(slike)}  |  pcela {j + 1}/{len(pcele)}" +
                     (f"  |  odbacena: {iz.razlog}" if iz.razlog else ""),
                     "v = ima varou   n = nema   a = ne vidi se   b = nazad   q = kraj"]
            cv2.imshow(naslov, cv2.cvtColor(np.vstack([_traka(p.shape[1], uputa), p]), cv2.COLOR_RGB2BGR))
            t = _tipka(cv2, 0)
            if t in OZNAKE:
                dodaj_oznaku_pcele(folder, ime, i, iz.okvir, iz.razlog, OZNAKE[t])
                j += 1
            elif t == "b":
                zadnji = ponisti_zadnju(folder, FAJL_PCELA)
                if zadnji and zadnji["slika"] == ime:
                    j = max(0, j - 1)
            elif t == "q":
                cv2.destroyAllWindows()
                print(stanje(folder))
                return
    cv2.destroyAllWindows()
    print("Sve pčele su označene.", stanje(folder))


# ---------- kandidati iz pcele.csv (#105) ----------

def procitaj_okvir(tekst: str) -> tuple[int, int, int, int]:
    """"(2032, 148, 424, 544)" → (2032, 148, 424, 544)."""
    x, y, w, h = (int(round(float(v))) for v in str(tekst).strip("()[] ").split(","))
    return x, y, w, h


def ucitaj_pcele_105(fajl: Path) -> list[dict]:
    redovi = _citaj(fajl)
    if not redovi:
        raise SystemExit(f"Nema fajla ili je prazan: {fajl}")
    for r in redovi:
        for k in ("p_cnn", "skor_klasicno"):
            if r.get(k) not in (None, ""):
                r[k] = float(r[k])
        r["original"] = r["original"].replace("\\", "/")
    return redovi


def red_provjere(podjela: list[dict], seed: int = 42) -> list[dict]:
    """Nasumični negativni iz podjele #117 za provjeru: test, pa val, pa train; unutar dijela nasumično.
    ``izvor`` = "nasumicno_<dio>", ``rang`` = redni broj unutar dijela."""
    red = []
    for d in REDOSLIJED_DIJELOVA:
        dio = sorted((r for r in podjela if r.get("izvor") == "nasumicno" and r["dio"] == d), key=lambda r: r["izrez"])
        random.Random(f"{seed}-{d}").shuffle(dio)
        red += [dict(r, izvor=f"nasumicno_{d}", rang=i + 1) for i, r in enumerate(dio)]
    return red


def provjerena_podjela(podjela: list[dict], oznake: dict[str, dict]) -> tuple[list[dict], dict]:
    """Podjela #117 sa provjerenim oznakama nasumičnih: v → 1, n → 0, a ili neoznačeno → izbačeno.
    Pčele iz ručnog pregleda (#105) ostaju kakve jesu. Vraća (redovi, broj po dijelu)."""
    izlaz, broj = [], {}
    for r in podjela:
        b = broj.setdefault(r["dio"], {"dio": r["dio"], "varoa_pregled": 0, "bez_varoe_pregled": 0,
                                       "nasumicnih": 0, "provjereno": 0, "nadjena_varoa": 0, "bez_varoe": 0,
                                       "nesigurno": 0, "neprovjereno": 0})
        if r.get("izvor") != "nasumicno":
            b["varoa_pregled" if str(r["oznaka"]) == "1" else "bez_varoe_pregled"] += 1
            izlaz.append(dict(r, provjera="pregled_105"))
            continue
        b["nasumicnih"] += 1
        o = oznake.get(r["izrez"], {}).get("oznaka")
        if o is None:
            b["neprovjereno"] += 1
            continue
        b["provjereno"] += 1
        if o == OZNAKE["a"]:
            b["nesigurno"] += 1
            continue
        b["nadjena_varoa" if o == OZNAKE["v"] else "bez_varoe"] += 1
        izlaz.append(dict(r, oznaka=1 if o == OZNAKE["v"] else 0, provjera="provjera_114"))
    return izlaz, [broj[d] for d in REDOSLIJED_DIJELOVA[::-1] if d in broj]


def red_kandidata(pcele: list[dict], nasumicnih: int = NASUMICNIH, seed: int = 42) -> list[dict]:
    """Redoslijed za označavanje: naizmjenično CNN (p_cnn opadajuće), klasična (skor opadajuće) i
    nasumično; svaka pčela jednom. ``izvor`` je prva lista u kojoj se pojavi, osim što su sve nasumično
    izabrane označene "nasumicno" (da je nasumični skup potpun); ``rang`` je mjesto u toj listi."""
    po_cnn = sorted(pcele, key=lambda r: (-r["p_cnn"], r["izrez"]))
    po_kl = sorted(pcele, key=lambda r: (-r["skor_klasicno"], r["izrez"]))
    nas = random.Random(seed).sample(sorted(pcele, key=lambda r: r["izrez"]), min(nasumicnih, len(pcele)))
    nasumicna = {r["izrez"] for r in nas}
    liste = {"cnn": po_cnn, "klasicna": po_kl, "nasumicno": nas}
    red, vidjene = [], set()
    for i in range(len(pcele)):
        for izvor, lista in liste.items():
            if i < len(lista) and lista[i]["izrez"] not in vidjene:
                r = lista[i]
                vidjene.add(r["izrez"])
                red.append(dict(r, izvor="nasumicno" if r["izrez"] in nasumicna else izvor, rang=i + 1))
    return red


KOLONE_KANDIDATA = ["izrez", "original", "okvir", "izvor", "rang", "oznaka", "vrijeme"]


def ucitaj_oznake_kandidata(folder: Path) -> dict[str, dict]:
    return {r["izrez"]: r for r in _citaj(Path(folder) / FAJL_KANDIDATA)}


def dodaj_oznaku_kandidata(folder: Path, kandidat: dict, oznaka: str) -> None:
    if oznaka not in OZNAKE.values():
        raise ValueError(f"Nepoznata oznaka '{oznaka}'.")
    redovi = _citaj(Path(folder) / FAJL_KANDIDATA)
    redovi.append({"izrez": kandidat["izrez"], "original": kandidat["original"], "okvir": kandidat["okvir"],
                   "izvor": kandidat["izvor"], "rang": kandidat["rang"], "oznaka": oznaka,
                   "vrijeme": datetime.now().isoformat(timespec="seconds")})
    _pisi(Path(folder) / FAJL_KANDIDATA, KOLONE_KANDIDATA, redovi)


def isjecak(slika, okvir, margina: float = 0.3):
    """Dio slike oko okvira, proširen za ``margina`` × veća stranica okvira na svaku stranu."""
    x, y, w, h = okvir
    m = round(margina * max(w, h))
    H, W = slika.shape[:2]
    return slika[max(0, y - m):min(H, y + h + m), max(0, x - m):min(W, x + w + m)]


def stanje_kandidata(folder: Path) -> dict:
    """Broj označenih po izvoru i oznaci; za CNN i klasičnu i koliko je varoe u zadnjih 30 označenih."""
    oz = list(ucitaj_oznake_kandidata(folder).values())
    izlaz = {}
    for izvor in sorted({r["izvor"] for r in oz} | set(IZVORI)):
        d = [r for r in oz if r["izvor"] == izvor]
        d.sort(key=lambda r: int(r["rang"]))
        izlaz[izvor] = {"oznaceno": len(d), **{o: sum(r["oznaka"] == o for r in d) for o in OZNAKE.values()},
                        "varoa_u_zadnjih_30": sum(r["oznaka"] == OZNAKE["v"] for r in d[-30:])}
    return izlaz


def oznaci_kandidate(korijen: Path, folder: Path, fajl_pcela: Path | None, nasumicnih: int = NASUMICNIH,
                     visina: int = 650, red: list[dict] | None = None) -> None:
    """Prozor: isječak pčele (bez skorova), v / n / a, z = veći isječak, b = nazad, q = kraj."""
    import cv2
    import numpy as np
    from PIL import Image

    if red is None:
        red = red_kandidata(ucitaj_pcele_105(fajl_pcela), nasumicnih)
    nema = sorted({k["original"] for k in red if not (Path(korijen) / k["original"]).is_file()})
    if nema:
        red = [k for k in red if k["original"] not in set(nema)]
        print(f"Nema {len(nema)} slika u {korijen} (npr. {nema[0]}) – njihove pčele se preskaču; "
              f"ostaje {len(red)} pčela.")
        if not red:
            raise SystemExit("Nijedna slika nije nađena – provjeri putanje.kosnica_sve u config_lokalno.yaml.")
    naslov = "Oznacavanje pcela (v / n / a)"
    ucitana = {"ime": None, "slika": None}
    vece = False
    while True:
        gotove = ucitaj_oznake_kandidata(folder)
        ostali = [k for k in red if k["izrez"] not in gotove]
        if not ostali:
            print("Sve pčele iz ovog spiska su označene.")
            break
        k = ostali[0]
        if ucitana["ime"] != k["original"]:
            with Image.open(Path(korijen) / k["original"]) as f:
                ucitana = {"ime": k["original"], "slika": np.asarray(f.convert("RGB"))}
        dio = isjecak(ucitana["slika"], procitaj_okvir(k["okvir"]), 0.8 if vece else 0.3)
        dio = cv2.resize(dio, (max(1, round(dio.shape[1] * visina / dio.shape[0])), visina))
        st = stanje_kandidata(folder)
        ovdje = sum(k2["izrez"] in gotove for k2 in red)
        uputa = [f"pcela {ovdje + 1}/{len(red)}  ({k['izvor']})  |  varoa do sada: "
                 f"{sum(v[OZNAKE['v']] for v in st.values())}",
                 "v = ima varou   n = nema   a = ne vidi se   z = veci isjecak   b = nazad   q = kraj",
                 "NIJE grinja: sitne roze/crvene tacke, odsjaji, narandzaste mrlje (polen)"]
        sirina = max(dio.shape[1], 620)
        dio = np.pad(dio, ((0, 0), (0, sirina - dio.shape[1]), (0, 0)), constant_values=255)
        cv2.imshow(naslov, cv2.cvtColor(np.vstack([_traka(sirina, uputa), dio]), cv2.COLOR_RGB2BGR))
        t = _tipka(cv2, 0)
        if t in OZNAKE:
            dodaj_oznaku_kandidata(folder, k, OZNAKE[t])
            vece = False
        elif t == "z":
            vece = not vece
        elif t == "b":
            ponisti_zadnju(folder, FAJL_KANDIDATA)
            vece = False
        elif t == "q":
            break
    cv2.destroyAllWindows()
    print(stanje_kandidata(folder))


# ---------- krugovi oko grinja ----------

KOLONE_KRUGOVA = ["izrez", "original", "okvir", "dio", "cx", "cy", "r", "vrijeme"]


def red_grinja(podjela: list[dict], oznake: dict[str, dict], dijelovi=("train",)) -> list[dict]:
    """Pčele sa varoom iz ``dijelovi``: iz ručnog pregleda (oznaka 1) i nasumične provjerene sa ``v``."""
    red = []
    for r in sorted(podjela, key=lambda r: r["izrez"]):
        if r["dio"] not in dijelovi:
            continue
        if r.get("izvor") == "nasumicno":
            if oznake.get(r["izrez"], {}).get("oznaka") == OZNAKE["v"]:
                red.append(dict(r, izvor="provjera_114"))
        elif str(r["oznaka"]) == "1":
            red.append(dict(r))
    return red


def ucitaj_krugove(folder: Path) -> list[dict]:
    """Redovi ``grinje_krugovi.csv``; pčela bez kruga ("ne vidim grinju") ima prazne cx, cy, r."""
    return _citaj(Path(folder) / FAJL_KRUGOVA)


def dodaj_krugove(folder: Path, pcela: dict, krugovi: list[tuple[float, float, float]]) -> None:
    """Krugovi (cx, cy, r) u px ORIGINALNE slike; prazna lista = ne vidim grinju (jedan red bez kruga)."""
    redovi = ucitaj_krugove(folder)
    t = datetime.now().isoformat(timespec="seconds")
    osnova = {"izrez": pcela["izrez"], "original": pcela["original"], "okvir": pcela["okvir"],
              "dio": pcela["dio"], "vrijeme": t}
    for cx, cy, r in krugovi or [("", "", "")]:
        redovi.append(dict(osnova, cx=cx if cx == "" else round(cx, 1), cy=cy if cy == "" else round(cy, 1),
                           r=r if r == "" else round(r, 1)))
    _pisi(Path(folder) / FAJL_KRUGOVA, KOLONE_KRUGOVA, redovi)


def ponisti_zadnju_pcelu(folder: Path) -> str | None:
    """Obriši sve krugove zadnje unesene pčele (tipka b); vrati njen izrez ili None."""
    redovi = ucitaj_krugove(folder)
    if not redovi:
        return None
    zadnja = redovi[-1]["izrez"]
    while redovi and redovi[-1]["izrez"] == zadnja:
        redovi.pop()
    _pisi(Path(folder) / FAJL_KRUGOVA, KOLONE_KRUGOVA, redovi)
    return zadnja


def isjecak_sa_pocetkom(slika, okvir, margina: float = 0.3):
    """Kao ``isjecak``, ali vraća i (x0, y0) – gornji lijevi ugao isječka u originalnoj slici."""
    x, y, w, h = okvir
    m = round(margina * max(w, h))
    x0, y0 = max(0, x - m), max(0, y - m)
    return isjecak(slika, okvir, margina), (x0, y0)


def ekran_u_original(tacka, pocetak, faktor: float) -> tuple[float, float]:
    """Tačka na ekranu (uvećan isječak) → px originalne slike."""
    return pocetak[0] + tacka[0] / faktor, pocetak[1] + tacka[1] / faktor


def oznaci_grinje(korijen: Path, folder: Path, red: list[dict], visina: int = 650) -> None:
    """Prozor: isječak train pčele sa varoom; povuci mišem od centra grinje do ruba = krug."""
    import cv2
    import numpy as np
    from PIL import Image

    nema = sorted({k["original"] for k in red if not (Path(korijen) / k["original"].replace("\\", "/")).is_file()})
    red = [k for k in red if k["original"] not in set(nema)]
    if nema:
        print(f"Nema {len(nema)} slika (npr. {nema[0]}) – te pčele se preskaču; ostaje {len(red)}.")
    naslov = "Krug oko grinje (povuci misem od centra do ruba)"
    cv2.namedWindow(naslov)
    stanje = {"krugovi": [], "pritisak": None, "trenutno": None}

    def mis(dogadjaj, x, y, flags, _):
        if dogadjaj == cv2.EVENT_LBUTTONDOWN:
            stanje["pritisak"] = (x, y)
        elif dogadjaj == cv2.EVENT_MOUSEMOVE and stanje["pritisak"]:
            stanje["trenutno"] = (x, y)
        elif dogadjaj == cv2.EVENT_LBUTTONUP and stanje["pritisak"]:
            (px, py), r = stanje["pritisak"], float(np.hypot(x - stanje["pritisak"][0], y - stanje["pritisak"][1]))
            if r >= 2:
                stanje["krugovi"].append((px, py, r))
            stanje["pritisak"] = stanje["trenutno"] = None

    cv2.setMouseCallback(naslov, mis)
    ucitana = {"ime": None, "slika": None}
    vece = False
    while True:
        gotove = {r["izrez"] for r in ucitaj_krugove(folder)}
        ostali = [k for k in red if k["izrez"] not in gotove]
        if not ostali:
            print("Sve pčele sa varoom su obrađene.")
            break
        k = ostali[0]
        putanja = Path(korijen) / k["original"].replace("\\", "/")
        if ucitana["ime"] != k["original"]:
            with Image.open(putanja) as f:
                ucitana = {"ime": k["original"], "slika": np.asarray(f.convert("RGB"))}
        dio, pocetak = isjecak_sa_pocetkom(ucitana["slika"], procitaj_okvir(k["okvir"]), 0.8 if vece else 0.3)
        faktor = visina / dio.shape[0]
        dio = cv2.resize(dio, (max(1, round(dio.shape[1] * faktor)), visina))
        uputa = [f"pcela {len(red) - len(ostali) + 1}/{len(red)}  |  krugova na ovoj pceli: {len(stanje['krugovi'])}",
                 "misem: centar grinje -> rub   n = gotovo   c = obrisi krugove   a = ne vidim grinju",
                 "z = veci isjecak   b = nazad   q = kraj"]
        sirina = max(dio.shape[1], 620)
        traka = _traka(sirina, uputa)
        while True:
            prikaz = np.pad(dio, ((0, 0), (0, sirina - dio.shape[1]), (0, 0)), constant_values=255).copy()
            krugovi = list(stanje["krugovi"])
            if stanje["pritisak"] and stanje["trenutno"]:
                p, t = stanje["pritisak"], stanje["trenutno"]
                krugovi.append((p[0], p[1], float(np.hypot(t[0] - p[0], t[1] - p[1]))))
            for cx, cy, r in krugovi:
                cv2.circle(prikaz, (int(cx), int(cy - traka.shape[0])), max(1, int(r)), (0, 255, 255), 2)
            cv2.imshow(naslov, cv2.cvtColor(np.vstack([traka, prikaz]), cv2.COLOR_RGB2BGR))
            t = _tipka(cv2, 30)
            if t:
                break
        if t == "n":
            if not stanje["krugovi"]:
                print("Nema kruga – nacrtaj krug oko grinje ili pritisni a.")
                continue
            orig = []
            for cx, cy, r in stanje["krugovi"]:
                x, y = ekran_u_original((cx, cy - traka.shape[0]), pocetak, faktor)
                orig.append((x, y, r / faktor))
            dodaj_krugove(folder, k, orig)
            stanje["krugovi"], vece = [], False
        elif t == "a":
            dodaj_krugove(folder, k, [])
            stanje["krugovi"], vece = [], False
        elif t == "c":
            stanje["krugovi"] = []
        elif t == "z":
            vece, stanje["krugovi"] = not vece, []
        elif t == "b":
            stanje["krugovi"] = []
            ponisti_zadnju_pcelu(folder)
        elif t == "q":
            break
    cv2.destroyAllWindows()
    kr = ucitaj_krugove(folder)
    print(f"pčela obrađeno: {len({r['izrez'] for r in kr})}, krugova: {sum(r['r'] != '' for r in kr)}, "
          f"ne vidi se: {sum(r['r'] == '' for r in kr)}")


def main(argv: list[str] | None = None) -> None:
    from varoa.konfiguracija import KORIJEN_REPOA, ucitaj_konfiguraciju

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    pod = parser.add_subparsers(dest="korak", required=True)
    pod.add_parser("stanje", help="koliko je označeno")
    s = pod.add_parser("slike", help="korak 1: ima li varoe na slici")
    s.add_argument("--po-grupi", type=int, default=PO_GRUPI)
    s.add_argument("--sve", action="store_true", help="sve slike, redom po vremenu (umjesto --po-grupi)")
    s.add_argument("--grupa", help='samo jedna košnica i dan, npr. "Kosnica 1 01-08-2026"')
    s.add_argument("--sirina", type=int, default=SIRINA_PREGLEDA)
    p = pod.add_parser("pcele", help="korak 2: svaka pčela sa slika v i a")
    p.add_argument("--i-odbacene", action="store_true")
    p.add_argument("--sirina", type=int, default=1100)
    k = pod.add_parser("skup", help="korak 3: prevedene pčele + podjela.csv")
    k.add_argument("--udjeli", type=float, nargs=3, default=(0.6, 0.2, 0.2), metavar=("TRAIN", "VAL", "TEST"))
    c = pod.add_parser("kandidati", help="brže: isječci pčela iz pcele.csv (#105), najsumnjivije prvo")
    c.add_argument("--csv", type=Path, help="pcele.csv iz #105 (zadano: <rezultati>/114_kosnica/pcele.csv)")
    c.add_argument("--nasumicnih", type=int, default=NASUMICNIH)
    c.add_argument("--visina", type=int, default=650, help="visina isječka na ekranu (px)")
    v = pod.add_parser("provjera", help="pregled nasumičnih 'bez varoe' iz podjele #117 (test, val, train)")
    v.add_argument("--csv", type=Path, help="podjela_kosnica.csv (zadano: <rezultati>/114_kosnica/podjela_kosnica.csv)")
    v.add_argument("--visina", type=int, default=650)
    j = pod.add_parser("podjela", help="podjela #117 sa provjerenim oznakama → podjela_114.csv")
    j.add_argument("--csv", type=Path, help="podjela_kosnica.csv")
    g = pod.add_parser("grinje", help="krug oko svake grinje na train pčelama sa varoom (za notebook 114)")
    g.add_argument("--csv", type=Path, help="podjela_kosnica.csv")
    g.add_argument("--visina", type=int, default=650)
    args = parser.parse_args(argv)

    putanje = ucitaj_konfiguraciju()["putanje"]
    folder = Path(putanje["rezultati"]) / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    if args.korak == "stanje":
        print(stanje(folder))
        print("kandidati:", stanje_kandidata(folder))
        return
    if args.korak == "podjela":
        podjela = _citaj(args.csv or folder / FAJL_PODJELE_117)
        redovi, broj = provjerena_podjela(podjela, ucitaj_oznake_kandidata(folder))
        _pisi(folder / FAJL_PODJELE_114, list(redovi[0]), redovi)
        _pisi(KORIJEN_REPOA / "results" / "kosnica_podjela_114.csv", list(broj[0]), broj)
        for b in broj:
            print(b)
        print("lokalno:", folder / FAJL_PODJELE_114)
        return
    korijen = putanja_svih(putanje)
    if args.korak == "slike":
        oznaci_slike(korijen, folder, None if args.sve else args.po_grupi, args.sirina, args.grupa)
    elif args.korak == "provjera":
        red = red_provjere(ucitaj_pcele_105(args.csv or folder / FAJL_PODJELE_117))
        oznaci_kandidate(korijen, folder, None, visina=args.visina, red=red)
    elif args.korak == "grinje":
        red = red_grinja(_citaj(args.csv or folder / FAJL_PODJELE_117), ucitaj_oznake_kandidata(folder))
        oznaci_grinje(korijen, folder, red, args.visina)
    elif args.korak == "kandidati":
        oznaci_kandidate(korijen, folder, args.csv or folder / FAJL_PCELA_105, args.nasumicnih, args.visina)
    elif args.korak == "pcele":
        oznaci_pcele(korijen, folder, args.i_odbacene, args.sirina)
    else:
        podjela = napravi_skup(korijen, folder, tuple(args.udjeli))
        brojevi = brojevi_skupa(podjela)
        _pisi(KORIJEN_REPOA / "results" / "kosnica_skup.csv", ["dio", "klasa", "pcela", "grupa"], brojevi)
        for b in brojevi:
            print(b)
        print("skup:", folder / FOLDER_SKUPA)


if __name__ == "__main__":
    main()
