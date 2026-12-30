"""Poređenje verzija odluke za košnicu (#114) – za pokretanje kod Luke (ima sve slike).

    python -m varoa.kosnica.verzije                 # označene train + val pčele, pa SVE pčele iz #105
    python -m varoa.kosnica.verzije --bez-sve       # samo označene train + val
    python -m varoa.kosnica.verzije --test          # JEDNOM, na kraju, za izabranu verziju (vidi ispod)

Verzije (p_cnn i stari skor klasične grane su iz #105, nova grana se računa ovdje):

1. ``samo_cnn``: CNN ≥ prag → varoa, inače nema varoe;
2. ``stara_fuzija``: CNN + stara klasična grana (``fuzija.odluka``, prag 0.93) – kako radi sada;
3. ``cnn_nova``: CNN da i nova grana da → varoa; CNN da i nova ne → provjeri ručno; CNN ne → nema varoe;
4. ``cnn_nova_plus``: kao 3, a uz to CNN ne i nova da → provjeri ručno;
5. ``cnn_<varijanta>``: kao 3, za svaku varijantu nove grane iz ``varijante`` u
   ``configs/kosnica_klasicno.yaml`` (300 px + CLAHE, pa uz to izduženost, okruglost, sjaj); varijanta bez
   pravila se preskače.

6. ``cnn_provjera``: CNN ≥ prag → provjeri ručno, inače nema varoe – **odluka sistema poslije testa**
   (``odluka_sistema`` u konfiguraciji; dodata poslije testa, ništa se na njoj ne podešava).

Jedna komanda radi sve (označene train i val pčele, pa sve pčele iz #105); ``--bez-sve`` preskače drugi dio.

Označene pčele: podjela #117 (``podjela_kosnica.csv``) sa provjerom nasumičnih (``oznake_kandidata.csv``,
``oznacavanje provjera``): v → 1, n → 0, nesigurne i neprovjerene se izbacuju.

**Test (Košnica 6) se koristi jednom**: verzija se bira na train i val, a ``--test`` se pokreće tek kad
je izbor gotov – inače test postaje skup za biranje i rezultat je uljepšan.

Izlaz: ``results/kosnica_verzije_114.csv`` (metrike po verziji i dijelu, bez imena), sa ``--sve`` i
``results/kosnica_verzije_114_sve.csv`` (broj odluka, bez kopija iz ``FajloviSaZelenimZutim`` kao u
``varoa.kosnica.provjera``); po pčeli lokalno u ``<rezultati>/114_kosnica/``.

Napomena za tumačenje: sve grinje iz pregleda #105 su među pčelama gdje je CNN već rekao da, pa verzije u
kojima CNN odlučuje ne mogu propustiti nijednu od njih – odziv 1,0 je tu posljedica izbora. Verzije se zato
porede po lažnim "varoa" i broju ručnih provjera (val), a propuštene grinje se vide samo među provjerenim
nasumičnim pčelama.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from varoa.fuzija import NEMA, PROVJERI, VAROA
from varoa.kosnica.provjera import KOPIJE

OSNOVNE = ("samo_cnn", "stara_fuzija", "cnn_nova", "cnn_nova_plus", "cnn_provjera")


def varijante() -> dict[str, str]:
    """Kolona → ime varijante nove grane: "nova" = osnovna, "nova_<ime>" za svaku iz konfiguracije."""
    from varoa.kosnica.klasicno import ucitaj_postavke

    return {"nova": "osnovna", **{f"nova_{k}": k for k in ucitaj_postavke().get("varijante", {})}}


def verzije_tabele(tabela: pd.DataFrame) -> list[str]:
    return [v for v in tabela.columns if v in OSNOVNE or (v.startswith("cnn_") and v not in OSNOVNE)]
FAJL_NOVE = "nova_grana_pcele.csv"          # lokalno: izrez → nova grana da/ne (nastavlja se ako se prekine)


def odluke(p_cnn: float, skor_stari: float, nova: bool, prag_cnn: float, prag_klasicno: float,
           ostale: dict[str, bool] | None = None) -> dict:
    """Odluka svake verzije za jednu pčelu; ``ostale`` = {ime varijante: nova grana da/ne} → "cnn_<ime>"."""
    from varoa.kosnica.klasicno import odluka_cnn_nova, odluka_kosnica

    cnn = p_cnn >= prag_cnn
    stari = skor_stari >= prag_klasicno
    v3 = odluka_cnn_nova(p_cnn, prag_cnn, nova)
    izlaz = {
        "samo_cnn": VAROA if cnn else NEMA,
        "stara_fuzija": VAROA if cnn and stari else (NEMA if not cnn and not stari else PROVJERI),
        "cnn_nova": v3,
        "cnn_nova_plus": PROVJERI if (not cnn and nova) else v3,
        "cnn_provjera": odluka_kosnica(p_cnn, prag_cnn),
    }
    for ime, n in (ostale or {}).items():
        izlaz[f"cnn_{ime}"] = odluka_cnn_nova(p_cnn, prag_cnn, n)
    return izlaz


def metrike(tabela: pd.DataFrame) -> pd.DataFrame:
    """tabela: kolone dio, oznaka (1/0) i jedna kolona po verziji. Po (dio, verzija): brojevi i
    preciznost "varoa", odziv "varoa" i odziv "nije propušteno" (varoa ili provjeri ručno)."""
    red = []
    for dio, d in tabela.groupby("dio", sort=False):
        g, b = d[d.oznaka == 1], d[d.oznaka == 0]
        for v in verzije_tabele(d):
            tp, fp = int((g[v] == VAROA).sum()), int((b[v] == VAROA).sum())
            red.append({
                "dio": dio, "verzija": v, "grinja": len(g), "bez_grinje": len(b),
                "grinja_varoa": tp, "grinja_provjeri": int((g[v] == PROVJERI).sum()),
                "grinja_propusteno": int((g[v] == NEMA).sum()),
                "lazno_varoa": fp, "lazno_provjeri": int((b[v] == PROVJERI).sum()),
                "preciznost_varoa": round(tp / (tp + fp), 3) if tp + fp else np.nan,
                "odziv_varoa": round(tp / len(g), 3) if len(g) else np.nan,
                "odziv_nije_propusteno": round(int((g[v] != NEMA).sum()) / len(g), 3) if len(g) else np.nan,
                "za_rucnu_provjeru": int((d[v] == PROVJERI).sum()),
            })
    return pd.DataFrame(red)


def broj_odluka(tabela: pd.DataFrame) -> pd.DataFrame:
    """Za neoznačene pčele: koliko odluka koje vrste daje svaka verzija (i udio)."""
    red = []
    for v in verzije_tabele(tabela):
        c = tabela[v].value_counts()
        red.append({"verzija": v, "pcela": len(tabela), **{o: int(c.get(o, 0)) for o in (VAROA, PROVJERI, NEMA)},
                     "udio_varoa": round(c.get(VAROA, 0) / max(len(tabela), 1), 4),
                     "udio_provjeri": round(c.get(PROVJERI, 0) / max(len(tabela), 1), 4)})
    return pd.DataFrame(red)


def bez_kopija(tabela: pd.DataFrame) -> pd.DataFrame:
    """Bez kopija slika iz foldera KOPIJE (markirane pčele, #105) – po koloni folder ili po putanji."""
    m = tabela["original"].astype(str).str.replace("\\", "/").str.contains(f"/{KOPIJE}/|^{KOPIJE}/", regex=True)
    if "folder" in tabela:
        m |= tabela["folder"].astype(str) == KOPIJE
    return tabela[~m]


def nova_za_pcele(pcele: list[dict], korijen: Path, folder: Path, ime_fajla: str = FAJL_NOVE) -> dict[str, dict]:
    """Nova grana u svakoj podešenoj varijanti za svaku pčelu (izrez → {"nova": bool, "nova_<ime>": bool});
    već izračunate se čitaju iz lokalnog fajla (prekid je bezbjedan)."""
    from varoa.kosnica import klasicno as nk
    from varoa.kosnica.osobine import izrezi_pcela
    from varoa.kosnica.prevodjenje import ucitaj_postavke as pp

    postavke = nk.ucitaj_postavke()
    imena = varijante()
    var = {k: nk.varijanta(postavke, ime) for k, ime in imena.items()}
    var = {k: v for k, v in var.items() if v is not None}
    nepodesene = [imena[k] for k in imena if k not in var]
    if nepodesene:
        print("varijante bez pravila (preskaču se):", nepodesene)
    fajl = Path(folder) / ime_fajla
    gotove: dict[str, dict] = {}
    if fajl.is_file():
        for r in pd.read_csv(fajl, encoding="utf-8-sig").to_dict("records"):
            gotove[str(r["izrez"])] = {k: bool(r[k]) for k in var if k in r and pd.notna(r[k])}
    ostale = [p for p in pcele if set(var) - set(gotove.get(p["izrez"], {}))]
    if ostale:
        print(f"nova grana: {len(pcele) - len(ostale)} već izračunato, računam još {len(ostale)}")
    post_prevoda = pp()
    novi = []
    for p, iz in izrezi_pcela(ostale, korijen):
        r = gotove.setdefault(p["izrez"], {})
        pripremljene = {}                                            # isto prevođenje i predobrada → jednom
        for k, v in var.items():
            if k in r:
                continue
            kljuc = (int(v["duzina_tijela"]), tuple(v.get("predobrada") or []))
            if kljuc not in pripremljene:
                pripremljene[kljuc] = nk.pripremi_izrez(iz, v, post_prevoda)
            slika, tijelo = pripremljene[kljuc]
            r[k] = nk.procijeni(slika, tijelo, v)["varoa"]
        novi.append(p["izrez"])
        if len(novi) >= 200:
            _snimi(fajl, gotove)
            novi = []
    _snimi(fajl, gotove)
    return gotove


def _snimi(fajl: Path, gotove: dict[str, dict]) -> None:
    pd.DataFrame([{"izrez": k, **v} for k, v in gotove.items()]).to_csv(fajl, index=False, encoding="utf-8-sig")


def tabela_odluka(pcele: list[dict], nova: dict[str, dict], prag_cnn: float, prag_klasicno: float) -> pd.DataFrame:
    red = []
    for p in pcele:
        n = nova.get(p["izrez"])
        if not n or "nova" not in n:
            continue
        red.append({"izrez": p["izrez"], "dio": p.get("dio", ""), "oznaka": p.get("oznaka"), **n,
                    **odluke(float(p["p_cnn"]), float(p["skor_klasicno"]), n["nova"], prag_cnn, prag_klasicno,
                             {k[5:]: v for k, v in n.items() if k.startswith("nova_")})})
    return pd.DataFrame(red)


def main(argv: list[str] | None = None) -> None:
    import yaml

    from varoa.konfiguracija import KORIJEN_REPOA, ucitaj_konfiguraciju
    from varoa.kosnica.oznacavanje import (FAJL_PCELA_105, FAJL_PODJELE_117, FOLDER, _citaj, provjerena_podjela,
                                           putanja_svih, ucitaj_oznake_kandidata)
    from varoa.model.checkpoint import ucitaj
    from varoa.predikcija import FAJL_FUZIJE

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--test", action="store_true", help="JEDNOM, na kraju: i test dio (Košnica 6)")
    ap.add_argument("--bez-sve", action="store_true", help="preskoči sve pčele iz pcele.csv (#105)")
    ap.add_argument("--uzorak", type=int, default=None,
                    help="za sve pčele: samo N nasumičnih (seed 42), ako bi svih ~12 800 trajalo predugo")
    ap.add_argument("--csv", type=Path, help="podjela_kosnica.csv (zadano: <rezultati>/114_kosnica/)")
    ap.add_argument("--pcele", type=Path, help="pcele.csv iz #105 za --sve (zadano: <rezultati>/105_kosnica/)")
    a = ap.parse_args(argv)

    putanje = ucitaj_konfiguraciju()["putanje"]
    folder = Path(putanje["rezultati"]) / FOLDER
    korijen = putanja_svih(putanje)
    with open(FAJL_FUZIJE, encoding="utf-8") as f:
        fuzija = yaml.safe_load(f)
    _, meta = ucitaj(Path(putanje["modeli"]) / fuzija["model_cnn"], "cpu")
    prag_cnn, prag_kl = float(meta["prag"]), float(fuzija["prag_klasicno"])
    print(f"prag CNN {prag_cnn}, prag stare klasične {prag_kl}")

    podjela = _citaj(a.csv or folder / FAJL_PODJELE_117)
    oznacene, broj = provjerena_podjela(podjela, ucitaj_oznake_kandidata(folder))
    for b in broj:
        print(b)
    dijelovi = ("train", "val", "test") if a.test else ("train", "val")
    if a.test:
        print("⚠️  TEST se koristi jednom – pokreni samo za verziju izabranu na train i val.")
    oznacene = [dict(r, oznaka=int(r["oznaka"])) for r in oznacene if r["dio"] in dijelovi]
    for r in oznacene:
        r["original"] = r["original"].replace("\\", "/")

    nova = nova_za_pcele(oznacene, korijen, folder)
    t = tabela_odluka(oznacene, nova, prag_cnn, prag_kl)
    t.to_csv(folder / ("verzije_pcele_test.csv" if a.test else "verzije_pcele.csv"), index=False,
             encoding="utf-8-sig")
    m = metrike(t)
    ime = "kosnica_verzije_114_test.csv" if a.test else "kosnica_verzije_114.csv"
    m.to_csv(KORIJEN_REPOA / "results" / ime, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(m.to_string(index=False))
    from varoa.kosnica.klasicno import ucitaj_postavke as postavke_nove

    izabrana = postavke_nove().get("izabrana_verzija")
    if izabrana:
        print(f"\nizabrana verzija (prije testa): {izabrana}")
        if a.test:
            print(m[m.verzija == izabrana].to_string(index=False))

    if not a.bez_sve and not a.test:
        fajl = a.pcele or Path(putanje["rezultati"]) / "105_kosnica" / FAJL_PCELA_105
        tabela_sve = pd.read_csv(fajl, encoding="utf-8-sig")
        n_prije = len(tabela_sve)
        tabela_sve = bez_kopija(tabela_sve)
        print(f"pcele.csv: {n_prije} pčela, bez kopija iz {KOPIJE}: {len(tabela_sve)}")
        sve = tabela_sve.to_dict("records")
        for r in sve:
            r["original"] = str(r["original"]).replace("\\", "/")
            r["izrez"] = str(r["izrez"])
        if a.uzorak and a.uzorak < len(sve):
            import random
            sve = random.Random(42).sample(sorted(sve, key=lambda r: r["izrez"]), a.uzorak)
        print(f"sve pčele: {len(sve)} (traje dugo – prekid sa Ctrl+C je bezbjedan, nastavlja se)")
        nova_sve = nova_za_pcele(sve, korijen, folder, "nova_grana_sve.csv")
        b = broj_odluka(tabela_odluka(sve, nova_sve, prag_cnn, prag_kl))
        b.to_csv(KORIJEN_REPOA / "results" / "kosnica_verzije_114_sve.csv", index=False)
        print(b.to_string(index=False))


if __name__ == "__main__":
    main()
