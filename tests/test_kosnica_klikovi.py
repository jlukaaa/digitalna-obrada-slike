"""Testovi alata za ručno mjerenje pčela klikovima (#99)."""

import cv2
import numpy as np
import pytest

from varoa.kosnica import klikovi as k


def test_dodaj_obrisi_i_gotove(tmp_path):
    t = [(10, 10), (10, 90), (0, 50), (30, 50)]
    assert k.dodaj_pcelu(tmp_path, k.KOSNICA, "a.jpg", t) == 1
    assert k.dodaj_pcelu(tmp_path, k.KOSNICA, "a.jpg", t, markirana=True, boja="bijela") == 2
    assert k.dodaj_pcelu(tmp_path, k.KOSNICA, "b.jpg", t) == 1
    r = k.ucitaj_klikove(tmp_path)
    assert len(r) == 3 and r[1]["markirana"] == "da" and r[1]["boja_oznake"] == "bijela"
    assert k.tacke_reda(r[0]) == [(10.0, 10.0), (10.0, 90.0), (0.0, 50.0), (30.0, 50.0)]
    assert k.obrisi_zadnju_pcelu(tmp_path, k.KOSNICA, "a.jpg")
    assert [x["pcela"] for x in k.ucitaj_klikove(tmp_path) if x["slika"] == "a.jpg"] == ["1"]
    assert not k.obrisi_zadnju_pcelu(tmp_path, k.KOSNICA, "c.jpg")
    k.oznaci_gotovu(tmp_path, k.KOSNICA, "a.jpg")
    k.oznaci_gotovu(tmp_path, k.KOSNICA, "a.jpg")
    assert k.gotove_slike(tmp_path) == {(k.KOSNICA, "a.jpg")}


def test_uzorak_u_folderu_ili_iznad(tmp_path):
    uzorak = tmp_path / "uzorak"
    uzorak.mkdir()
    (tmp_path / k.FAJL_UZORKA).write_text("br,ime,priblizno_pcela\n1,x.jpg,3\n", encoding="utf-8")
    assert k.ucitaj_uzorak(uzorak)[0]["ime"] == "x.jpg"
    with pytest.raises(SystemExit):
        k.ucitaj_uzorak(tmp_path / "a" / "nema")
    with pytest.raises(SystemExit):
        k.putanja_kosnice({})
    assert k.putanja_kosnice({"kosnica": str(uzorak)}) == uzorak


def test_beealarmed_uzorak_ponovljiv():
    podjela = [{"ime": f"{i}.png", "klasa": "varoa" if i % 4 == 0 else "bez_varoe", "dio": "train"} for i in range(100)]
    podjela += [{"ime": "v.png", "klasa": "varoa", "dio": "val"}]
    a = k.slike_beealarmed(podjela)
    assert len(a) == 20 and a == k.slike_beealarmed(podjela) and all(s["ime"] != "v.png" for s in a)


def test_izmjeri_pcelu_klikovima(monkeypatch):
    # simulirani miš i tipke: 4 klika, pa "m" i "b" (bijela oznaka); prikaz je uvećan 2×
    dogadjaji = iter([("klik", 20, 10), ("klik", 20, 90), ("klik", 5, 50), ("klik", 35, 50), ("tipka", ord("m")),
                      ("tipka", ord("b"))])
    stanje = {}
    pomak = k._traka(10, ["", ""]).shape[0]
    monkeypatch.setattr(cv2, "namedWindow", lambda *a: None)
    monkeypatch.setattr(cv2, "setMouseCallback", lambda naslov, cb: stanje.update(cb=cb))
    monkeypatch.setattr(cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(cv2, "destroyWindow", lambda *a: None)

    def cekaj(*_):
        vrsta, *v = next(dogadjaji)
        if vrsta == "klik":
            stanje["cb"](cv2.EVENT_LBUTTONDOWN, v[0], v[1] + pomak, 0, None)
            return 255
        return v[0]

    monkeypatch.setattr(cv2, "waitKey", cekaj)
    tacke, markirana, boja = k.izmjeri_pcelu(np.zeros((50, 20, 3), np.uint8), "x", uvecanje=2.0)
    assert tacke == [(10, 5), (10, 45), (2.5, 25), (17.5, 25)]
    assert markirana and boja == "bijela"


def test_izmjeri_pcelu_trazi_veci_dio(monkeypatch):
    dogadjaji = iter([("klik", 5, 5), ("tipka", ord("v"))])
    stanje = {}
    monkeypatch.setattr(cv2, "namedWindow", lambda *a: None)
    monkeypatch.setattr(cv2, "setMouseCallback", lambda naslov, cb: stanje.update(cb=cb))
    monkeypatch.setattr(cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(cv2, "destroyWindow", lambda *a: None)
    pomak = k._traka(10, ["", ""]).shape[0]

    def cekaj(*_):
        vrsta, *v = next(dogadjaji)
        if vrsta == "klik":
            stanje["cb"](cv2.EVENT_LBUTTONDOWN, v[0], v[1] + pomak, 0, None)
            return 255
        return v[0]

    monkeypatch.setattr(cv2, "waitKey", cekaj)
    assert k.izmjeri_pcelu(np.zeros((50, 20, 3), np.uint8), "x", moze_vece=True) == k.VECE


def test_vrati_sliku_i_nadji_u_uzorku(tmp_path):
    k.oznaci_gotovu(tmp_path, k.KOSNICA, "a.jpg")
    k.oznaci_gotovu(tmp_path, k.KOSNICA, "b.jpg")
    k.vrati_sliku(tmp_path, k.KOSNICA, "a.jpg")
    assert k.gotove_slike(tmp_path) == {(k.KOSNICA, "b.jpg")}
    uzorak = [{"br": "1", "ime": "a.jpg"}, {"br": "17", "ime": "b.jpg"}]
    assert k.nadji_u_uzorku(uzorak, "17")["ime"] == "b.jpg"
    assert k.nadji_u_uzorku(uzorak, "a.jpg")["br"] == "1"
    with pytest.raises(SystemExit):
        k.nadji_u_uzorku(uzorak, "99")


def test_uzorak_sa_bom_i_ime_bez_ekstenzije(tmp_path):
    (tmp_path / k.FAJL_UZORKA).write_bytes("\ufeffbr,ime,priblizno_pcela\n16,16_slika_C.jpg,3\n".encode("utf-8"))
    uzorak = k.ucitaj_uzorak(tmp_path)
    assert uzorak[0]["br"] == "16"
    assert k.nadji_u_uzorku(uzorak, "16")["ime"] == "16_slika_C.jpg"
    assert k.nadji_u_uzorku(uzorak, "16_slika_C")["br"] == "16"


def test_markiraj_naknadno(tmp_path):
    t = [(10, 10), (10, 90), (0, 50), (30, 50)]
    k.dodaj_pcelu(tmp_path, k.KOSNICA, "a.jpg", t)
    k.dodaj_pcelu(tmp_path, k.KOSNICA, "a.jpg", t)
    k.markiraj(tmp_path, k.KOSNICA, "a.jpg", 2, "bijela")
    r = k.ucitaj_klikove(tmp_path)
    assert (r[0]["markirana"], r[1]["markirana"], r[1]["boja_oznake"]) == ("", "da", "bijela")
    k.markiraj(tmp_path, k.KOSNICA, "a.jpg", 2, "")
    assert k.ucitaj_klikove(tmp_path)[1]["markirana"] == ""
    with pytest.raises(SystemExit):
        k.markiraj(tmp_path, k.KOSNICA, "a.jpg", 3, "bijela")
    with pytest.raises(SystemExit):
        k.markiraj(tmp_path, k.KOSNICA, "a.jpg", 1, "ljubicasta")


def test_snimi_pregled(tmp_path):
    from PIL import Image

    (tmp_path / "slike").mkdir()
    Image.fromarray(np.full((300, 400, 3), 150, np.uint8)).save(tmp_path / "slike" / "a.jpg")
    k.dodaj_pcelu(tmp_path, k.KOSNICA, "a.jpg", [(100, 50), (100, 250), (60, 150), (140, 150)], True, "bijela")
    folder = k.snimi_pregled(tmp_path / "slike", [{"br": "3", "ime": "a.jpg", "priblizno_pcela": "1"}], tmp_path,
                             sirina=200)
    assert (folder / "03_a.jpg").is_file()
