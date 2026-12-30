"""Označavanje varoe na slikama iz košnice (#114) – logika bez prozora i skup na umjetnim slikama."""

import csv

import pytest
from PIL import Image

from test_izdvajanje import dodaj_pcelu, drvo
from varoa.kosnica.oznacavanje import (
    FAJL_PCELA, FAJL_SLIKA, FOLDER_SKUPA, OZNAKE, brojevi_skupa, dodaj_oznaku_pcele, dodaj_oznaku_slike,
    dopuni_izbor, ime_u_skupu, izaberi_slike, klasa_pcele, nadji_slike, napravi_skup, neoznacene, podijeli_grupe,
    ponisti_zadnju, slike_za_pcele, stanje, ucitaj_izbor, ucitaj_oznake_pcela, ucitaj_oznake_slika,
)
from varoa.kosnica.oznacavanje import (
    FAJL_KANDIDATA, dodaj_oznaku_kandidata, isjecak, procitaj_okvir, provjerena_podjela, red_kandidata,
    red_provjere, stanje_kandidata, ucitaj_oznake_kandidata, ucitaj_pcele_105,
)


def lazne_slike(korijen, grupe=("K1 d1/Slike6", "K1 d1/Slike7", "K2 d1/Slike6"), po=5):
    for g in grupe:
        (korijen / g).mkdir(parents=True, exist_ok=True)
        for i in range(po):
            (korijen / g / f"IMG_{i:03d}.jpg").write_bytes(b"x")
    (korijen / grupe[0] / "beleske.txt").write_text("nije slika")


def test_nadji_slike(tmp_path):
    lazne_slike(tmp_path)
    slike = nadji_slike(tmp_path)
    assert len(slike) == 15
    assert {s["grupa"] for s in slike} == {"K1 d1", "K2 d1"}                       # košnica i dan
    assert {s["podgrupa"] for s in slike} == {"K1 d1/Slike6", "K1 d1/Slike7", "K2 d1/Slike6"}
    assert all("/" in s["slika"] and s["slika"].endswith(".jpg") for s in slike)


def test_izbor_ponovljiv_i_prosiriv(tmp_path):
    lazne_slike(tmp_path, po=10)
    slike = nadji_slike(tmp_path)
    a = izaberi_slike(slike, 3)
    assert [s["slika"] for s in a] == [s["slika"] for s in izaberi_slike(slike, 3)]       # isti seed → isto
    assert len(a) == 9 and all(sum(s["podgrupa"] == g for s in a) == 3
                               for g in ("K1 d1/Slike6", "K1 d1/Slike7", "K2 d1/Slike6"))
    b = izaberi_slike(slike, 5)
    assert {s["slika"] for s in a} <= {s["slika"] for s in b}                            # 5 po grupi ⊇ 3 po grupi
    assert len(izaberi_slike(slike, 100)) == 30                                          # ne više nego što ima


def test_dopuni_izbor_cuva_stari_redoslijed(tmp_path):
    lazne_slike(tmp_path / "slike", po=10)
    folder = tmp_path / "oznake"
    prvi = dopuni_izbor(folder, tmp_path / "slike", 2)
    drugi = dopuni_izbor(folder, tmp_path / "slike", 4)
    assert drugi[:len(prvi)] == prvi and len(drugi) == 12
    assert ucitaj_izbor(folder) == drugi


def test_oznake_slika_i_ponistavanje(tmp_path):
    izbor = [{"slika": f"g/{i}.jpg", "grupa": "g"} for i in range(3)]
    dodaj_oznaku_slike(tmp_path, "g/0.jpg", OZNAKE["v"])
    dodaj_oznaku_slike(tmp_path, "g/1.jpg", OZNAKE["n"])
    assert ucitaj_oznake_slika(tmp_path) == {"g/0.jpg": "varoa", "g/1.jpg": "bez_varoe"}
    assert [s["slika"] for s in neoznacene(izbor, ucitaj_oznake_slika(tmp_path))] == ["g/2.jpg"]
    assert ponisti_zadnju(tmp_path, FAJL_SLIKA)["slika"] == "g/1.jpg"
    assert ucitaj_oznake_slika(tmp_path) == {"g/0.jpg": "varoa"}
    dodaj_oznaku_slike(tmp_path, "g/0.jpg", OZNAKE["n"])                  # ispravka: kasnija vrijedi
    assert ucitaj_oznake_slika(tmp_path)["g/0.jpg"] == "bez_varoe"
    with pytest.raises(ValueError):
        dodaj_oznaku_slike(tmp_path, "g/2.jpg", "mozda")
    assert ponisti_zadnju(tmp_path / "prazno", FAJL_SLIKA) is None


def test_oznake_pcela(tmp_path):
    dodaj_oznaku_pcele(tmp_path, "g/0.jpg", 2, (10, 20, 300, 400), None, OZNAKE["v"])
    dodaj_oznaku_pcele(tmp_path, "g/0.jpg", 3, (5, 5, 50, 50), "rub", OZNAKE["a"])
    o = ucitaj_oznake_pcela(tmp_path)
    assert o[("g/0.jpg", 2)]["oznaka"] == "varoa" and o[("g/0.jpg", 3)]["razlog"] == "rub"
    assert ponisti_zadnju(tmp_path, FAJL_PCELA)["izrez"] == "3"
    with open(tmp_path / FAJL_PCELA, encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 1


def test_slike_za_pcele_i_klasa():
    oznake = {"a.jpg": "varoa", "b.jpg": "bez_varoe", "c.jpg": "nesigurno"}
    assert slike_za_pcele(oznake) == ["a.jpg", "c.jpg"]
    assert klasa_pcele("bez_varoe", None) == "bez_varoe"
    assert klasa_pcele("varoa", "varoa") == "varoa"
    assert klasa_pcele("varoa", "bez_varoe") == "bez_varoe"
    assert klasa_pcele("varoa", "nesigurno") is None and klasa_pcele("nesigurno", None) is None


def test_podjela_po_grupi():
    grupe = [f"k{i}/d{j}" for i in range(3) for j in range(4)]           # 12 grupa
    d = podijeli_grupe(grupe * 3)                                          # ponavljanja ne smetaju
    assert set(d) == set(grupe)
    broj = {dio: sum(v == dio for v in d.values()) for dio in ("train", "val", "test")}
    assert broj == {"train": 8, "val": 2, "test": 2}
    assert d == podijeli_grupe(list(reversed(grupe)))                      # ne zavisi od redoslijeda ulaza
    assert set(podijeli_grupe(["a", "b", "c"]).values()) == {"train", "val", "test"}
    with pytest.raises(ValueError):
        podijeli_grupe(grupe, (0.5, 0.2, 0.2))


def test_ime_i_brojevi():
    assert ime_u_skupu("k1/d2/IMG_007.jpg", 3) == "k1__d2__IMG_007__03.png"
    podjela = [{"dio": "train", "klasa": "varoa", "grupa": "a"}, {"dio": "train", "klasa": "varoa", "grupa": "b"},
               {"dio": "test", "klasa": "bez_varoe", "grupa": "c"}]
    assert brojevi_skupa(podjela) == [{"dio": "train", "klasa": "varoa", "pcela": 2, "grupa": 2},
                                      {"dio": "test", "klasa": "bez_varoe", "pcela": 1, "grupa": 1}]


def test_napravi_skup_na_umjetnim_slikama(tmp_path):
    """3 grupe po jedna slika sa dvije pčele: "n" slika → obje bez_varoe; "v" slika → po oznaci pčele."""
    korijen, folder = tmp_path / "slike", tmp_path / "oznake"
    for g in ("K1 d1/Slike6", "K1 d2/Slike6", "K2 d1/Slike7"):
        (korijen / g).mkdir(parents=True)
        s = dodaj_pcelu(dodaj_pcelu(drvo(), (500, 600), 20), (1100, 600), 100)
        Image.fromarray(s).save(korijen / g / "IMG_001.jpg", quality=95)
    dopuni_izbor(folder, korijen, 5)
    dodaj_oznaku_slike(folder, "K1 d1/Slike6/IMG_001.jpg", OZNAKE["n"])
    dodaj_oznaku_slike(folder, "K1 d2/Slike6/IMG_001.jpg", OZNAKE["v"])
    dodaj_oznaku_slike(folder, "K2 d1/Slike7/IMG_001.jpg", OZNAKE["a"])
    dodaj_oznaku_pcele(folder, "K1 d2/Slike6/IMG_001.jpg", 0, (0, 0, 1, 1), None, OZNAKE["v"])
    dodaj_oznaku_pcele(folder, "K1 d2/Slike6/IMG_001.jpg", 1, (0, 0, 1, 1), None, OZNAKE["a"])   # izostavlja se
    # na "?" slici nema označenih pčela → ništa iz nje

    podjela = napravi_skup(korijen, folder)
    klase = sorted((r["grupa"], r["klasa"]) for r in podjela)
    assert klase == [("K1 d1", "bez_varoe"), ("K1 d1", "bez_varoe"), ("K1 d2", "varoa")]
    for r in podjela:
        slika = Image.open(folder / FOLDER_SKUPA / r["dio"] / r["klasa"] / r["ime"])
        assert slika.size == (150, 300)
    with open(folder / FOLDER_SKUPA / "podjela.csv", encoding="utf-8") as f:
        assert [r["ime"] for r in csv.DictReader(f)] == [r["ime"] for r in podjela]

    s = stanje(folder)
    assert s["oznaceno_slika"] == 3 and s["slika_za_pcele"] == 2 and s["pcele"]["varoa"] == 1


def test_slike_za_prozore():
    """Sastavljanje slika za prozore (bez samih prozora)."""
    from varoa.kosnica.izdvajanje import izdvoji_pcele
    from varoa.kosnica.oznacavanje import _prikaz_pcele, _uvecan_dio
    from varoa.kosnica.prevodjenje import u_beealarmed

    s = dodaj_pcelu(drvo(), (800, 600), 30)
    iz = [i for i in izdvoji_pcele(s) if i.razlog is None][0]
    p = _prikaz_pcele(s, iz, u_beealarmed(iz).slika, 1100)
    assert p.ndim == 3 and p.shape[1] == 1100 and p.dtype.name == "uint8"
    d = _uvecan_dio(s, 10, 10)                                          # uz ugao slike: isječak se skrati
    assert max(d.shape[:2]) <= 800


def test_sve_slike_jedne_grupe(tmp_path):
    lazne_slike(tmp_path / "slike", po=4)
    folder = tmp_path / "oznake"
    izbor = dopuni_izbor(folder, tmp_path / "slike", None, grupa="K1 d1")
    assert len(izbor) == 8 and [s["slika"] for s in izbor] == sorted(s["slika"] for s in izbor)
    assert all(s["grupa"] == "K1 d1" for s in izbor)
    sve = dopuni_izbor(folder, tmp_path / "slike", None)                  # kasnije: i ostale grupe
    assert sve[:8] == izbor and len(sve) == 12
    assert stanje(folder)["po_grupi"]["K2 d1"]["izabrano"] == 4
    with pytest.raises(SystemExit):
        dopuni_izbor(folder, tmp_path / "slike", None, grupa="nema")


def lazne_pcele(n=40):
    import random as r
    g = r.Random(1)
    return [{"izrez": f"iz{i:03d}", "original": f"K1\\Slike6\\s{i // 3}.jpg", "okvir": f"({i}, {2 * i}, 400, 500)",
             "p_cnn": g.random(), "skor_klasicno": g.random()} for i in range(n)]


def test_procitaj_okvir():
    assert procitaj_okvir("(2032, 148, 424, 544)") == (2032, 148, 424, 544)
    assert procitaj_okvir("[1.0, 2.6, 3, 4]") == (1, 3, 3, 4)


def test_ucitaj_pcele_105(tmp_path):
    f = tmp_path / "pcele.csv"
    with open(f, "w", newline="", encoding="utf-8-sig") as d:
        w = csv.DictWriter(d, ["original", "izrez", "okvir", "p_cnn", "skor_klasicno"])
        w.writeheader()
        w.writerows(lazne_pcele(3))
    p = ucitaj_pcele_105(f)
    assert p[0]["original"] == "K1/Slike6/s0.jpg" and isinstance(p[0]["p_cnn"], float)


def test_red_kandidata():
    pcele = lazne_pcele(40)
    red = red_kandidata(pcele, nasumicnih=10)
    assert sorted(k["izrez"] for k in red) == sorted(p["izrez"] for p in pcele)     # svaka tačno jednom
    assert red[0]["izrez"] == max(pcele, key=lambda p: p["p_cnn"])["izrez"]           # prvi: najveći p_cnn
    assert red[1]["izrez"] == max(pcele, key=lambda p: p["skor_klasicno"])["izrez"] or red[1]["izvor"] == "nasumicno"
    assert sum(k["izvor"] == "nasumicno" for k in red) == 10                          # nasumični skup potpun
    assert [k["izrez"] for k in red] == [k["izrez"] for k in red_kandidata(pcele, nasumicnih=10)]


def test_oznake_kandidata_i_stanje(tmp_path):
    red = red_kandidata(lazne_pcele(10), nasumicnih=3)
    dodaj_oznaku_kandidata(tmp_path, red[0], "varoa")
    dodaj_oznaku_kandidata(tmp_path, red[1], "bez_varoe")
    assert set(ucitaj_oznake_kandidata(tmp_path)) == {red[0]["izrez"], red[1]["izrez"]}
    st = stanje_kandidata(tmp_path)
    assert sum(v["oznaceno"] for v in st.values()) == 2 and sum(v["varoa"] for v in st.values()) == 1
    assert ponisti_zadnju(tmp_path, FAJL_KANDIDATA)["izrez"] == red[1]["izrez"]
    with pytest.raises(ValueError):
        dodaj_oznaku_kandidata(tmp_path, red[2], "mozda")


def test_isjecak():
    import numpy as np
    s = np.zeros((1000, 2000, 3), np.uint8)
    assert isjecak(s, (100, 100, 200, 400), 0.3).shape[:2] == (620, 420)              # gore i lijevo do ruba
    assert isjecak(s, (0, 0, 100, 100), 0.5).shape[:2] == (150, 150)                # uz rub se skrati


def lazna_podjela():
    p = []
    for d, n in (("train", 6), ("val", 3), ("test", 4)):
        p += [{"izrez": f"{d}{i}", "original": "a.jpg", "okvir": "(0, 0, 10, 10)", "dio": d, "oznaka": "0",
               "izvor": "nasumicno"} for i in range(n)]
    p += [{"izrez": "g1", "original": "a.jpg", "okvir": "(0, 0, 10, 10)", "dio": "train", "oznaka": "1",
           "izvor": "pregled"}]
    return p


def test_red_provjere():
    red = red_provjere(lazna_podjela())
    assert len(red) == 13 and all(k["izrez"] != "g1" for k in red)                  # samo nasumični
    assert [k["dio"] for k in red] == ["test"] * 4 + ["val"] * 3 + ["train"] * 6     # test prvo
    assert red[0]["izvor"] == "nasumicno_test" and red[0]["rang"] == 1
    assert [k["izrez"] for k in red] == [k["izrez"] for k in red_provjere(lazna_podjela())]


def test_provjerena_podjela(tmp_path):
    p = lazna_podjela()
    red = red_provjere(p)
    dodaj_oznaku_kandidata(tmp_path, red[0], "varoa")          # našla propuštenu grinju u testu
    dodaj_oznaku_kandidata(tmp_path, red[1], "bez_varoe")
    dodaj_oznaku_kandidata(tmp_path, red[2], "nesigurno")
    redovi, broj = provjerena_podjela(p, ucitaj_oznake_kandidata(tmp_path))
    po = {r["izrez"]: r for r in redovi}
    assert po[red[0]["izrez"]]["oznaka"] == 1 and po[red[1]["izrez"]]["oznaka"] == 0
    assert red[2]["izrez"] not in po and red[3]["izrez"] not in po                  # nesigurno i neprovjereno van
    assert po["g1"]["provjera"] == "pregled_105"
    test = next(b for b in broj if b["dio"] == "test")
    assert (test["provjereno"], test["nadjena_varoa"], test["nesigurno"], test["neprovjereno"]) == (3, 1, 1, 1)
    st = stanje_kandidata(tmp_path)
    assert st["nasumicno_test"]["oznaceno"] == 3


def test_red_grinja_samo_train_sa_varoom(tmp_path):
    from varoa.kosnica.oznacavanje import red_grinja
    podjela = [
        {"izrez": "a", "dio": "train", "izvor": "pregled", "oznaka": "1"},
        {"izrez": "b", "dio": "train", "izvor": "pregled", "oznaka": "0"},
        {"izrez": "c", "dio": "train", "izvor": "nasumicno", "oznaka": "0"},
        {"izrez": "d", "dio": "val", "izvor": "pregled", "oznaka": "1"},
        {"izrez": "e", "dio": "train", "izvor": "nasumicno", "oznaka": "0"},
    ]
    red = red_grinja(podjela, {"c": {"oznaka": "varoa"}, "e": {"oznaka": "bez_varoe"}})
    assert [r["izrez"] for r in red] == ["a", "c"]


def test_krugovi_upis_i_nazad(tmp_path):
    from varoa.kosnica.oznacavanje import dodaj_krugove, ponisti_zadnju_pcelu, ucitaj_krugove
    p1 = {"izrez": "a", "original": "x.jpg", "okvir": "(1, 2, 3, 4)", "dio": "train"}
    p2 = dict(p1, izrez="b")
    dodaj_krugove(tmp_path, p1, [(10.0, 20.0, 5.0), (30.0, 40.0, 6.0)])
    dodaj_krugove(tmp_path, p2, [])
    kr = ucitaj_krugove(tmp_path)
    assert [r["izrez"] for r in kr] == ["a", "a", "b"] and kr[2]["r"] == ""
    assert ponisti_zadnju_pcelu(tmp_path) == "b"
    assert ponisti_zadnju_pcelu(tmp_path) == "a"
    assert ucitaj_krugove(tmp_path) == []
