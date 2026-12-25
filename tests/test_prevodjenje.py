"""Prevođenje izreza u BeeAlarmed format (#101) na umjetnim pčelama."""

import cv2
import numpy as np
import pytest

from varoa.kosnica.izdvajanje import Izrez, osobine_mrlje
from varoa.kosnica.prevodjenje import (
    balans_slike, balans_za, elipsa_klasicno, maska_klasicno, okvir_u_original, prilagodi_boju, primijeni_balans,
    smjer_po_obliku, smjer_po_prugama, statistika_boje, stroga_maska, u_beealarmed, u_original, ucitaj_postavke,
)
from varoa.kosnica.razlike import elipsa_iz_maske

DRVO = (122, 97, 62)
DUZINA, SIRINA = 500, 160          # px "originalne" slike, kao naše pčele (#99: ~511 px)
N = 1200


def uspravna_pcela():
    """Glava gore: glava i prsa jednolično tamni, zadak (donja polovina) sa prugama."""
    slika = np.full((N, N, 3), DRVO, np.uint8)
    maska = np.zeros((N, N), np.uint8)
    c = (N // 2, N // 2)
    cv2.ellipse(maska, c, (SIRINA // 2, DUZINA // 2), 0, 0, 360, 1, -1)
    slika[maska > 0] = (50, 45, 40)
    for y in range(c[1], c[1] + DUZINA // 2, 40):                   # pruge zatka
        red = np.zeros_like(maska)
        red[y:y + 20] = 1
        slika[(red & maska) > 0] = (170, 140, 90)
    return slika, maska


def izrez_pod_uglom(ugao_osa: float, x0=0, y0=0):
    """Pčela zarotirana tako da joj je smjer glava→zadak ``ugao_osa`` (0 = glava gore, kao #99), kao Izrez."""
    slika, maska = uspravna_pcela()
    R = cv2.getRotationMatrix2D((N / 2, N / 2), -ugao_osa, 1.0)       # osa (0, 1) → (-sin a, cos a)
    slika = cv2.warpAffine(slika, R, (N, N), borderValue=DRVO)
    maska = cv2.warpAffine(maska, R, (N, N), flags=cv2.INTER_NEAREST) > 0
    o = osobine_mrlje(maska)
    return Izrez(slika=slika, maska=maska, okvir=(x0, y0, N, N), ugao=(o["ugao"] - 90) % 180,
                 duzina=o["duzina"], sirina=o["sirina"], solidnost=o["solidnost"], pov_rel=1.0,
                 ostrina=50.0, uz_strukturu=0.0)


@pytest.fixture(scope="module")
def postavke():
    """Samo geometrija prvog kruga: maska iz #100, bez korekcije, sa smjerom po prugama."""
    return dict(ucitaj_postavke(), maska="100", korekcija_duzine=1.0, prosirenje_maske=0.03, smjer="pruge",
                drugi_krug=False)


def test_postavke_iz_configa():
    p = ucitaj_postavke()
    assert (p["sirina"], p["visina"], p["duzina_tijela"]) == (150, 300, 210)
    assert p["smjer"] in ("pruge", "oblik", "bez") and p["maska"] in ("100", "stroga")
    iz = izrez_pod_uglom(40)
    r = u_beealarmed(iz, p, balans_slike(iz.slika))                 # cijeli tok sa postavkama iz configa
    assert r.slika.shape == (300, 150, 3)


@pytest.mark.parametrize("ugao", [0, 30, 75, 120, 200, 300])
def test_uspravna_duzina_210(postavke, ugao):
    p = u_beealarmed(izrez_pod_uglom(ugao), postavke)
    assert p.slika.shape == (300, 150, 3) and p.slika.dtype == np.uint8
    e = elipsa_iz_maske(p.maska)
    assert min(e["ugao"], 180 - e["ugao"]) < 2                       # osa uspravna
    assert e["duzina"] == pytest.approx(210, rel=0.05)
    assert (e["cx"], e["cy"]) == pytest.approx((74.5, 149.5), abs=2)


@pytest.mark.parametrize("ugao", [0, 30, 120, 180, 210, 300])
def test_glava_gore(postavke, ugao):
    p = u_beealarmed(izrez_pod_uglom(ugao), postavke)
    siva = cv2.cvtColor(p.slika, cv2.COLOR_RGB2GRAY)
    assert smjer_po_prugama(siva, p.maska)[0]
    gore, dolje = siva[60:150][p.maska[60:150]], siva[150:240][p.maska[150:240]]
    assert dolje.std() > 2 * gore.std()                              # pruge su dolje
    if ugao % 180:                                                   # 0/180: ugao ose je na granici 0 ≈ 180
        assert p.okrenuta == (ugao % 360 > 180)                      # ugao ose je 0–180°: 180–360 je naopako


def test_isti_izlaz_za_suprotne_smjerove(postavke):
    a = u_beealarmed(izrez_pod_uglom(30), postavke)
    b = u_beealarmed(izrez_pod_uglom(210), postavke)
    assert a.okrenuta != b.okrenuta
    assert np.abs(a.slika.astype(int) - b.slika.astype(int)).mean() < 3


def test_pozadina_referentna_boja(postavke):
    p = u_beealarmed(izrez_pod_uglom(45), postavke)
    for y, x in [(0, 0), (0, 149), (299, 0), (299, 149), (10, 75), (290, 75)]:
        assert tuple(p.slika[y, x]) == tuple(postavke["boja_pozadine"])
    assert not np.all(p.slika[150, 75] == postavke["boja_pozadine"])  # pčela je ostala


def test_prosirenje_maske(postavke):
    uska = u_beealarmed(izrez_pod_uglom(0), dict(postavke, prosirenje_maske=0, meki_rub=0))
    siroka = u_beealarmed(izrez_pod_uglom(0), dict(postavke, prosirenje_maske=0.06, meki_rub=0))
    zelena = np.asarray(postavke["boja_pozadine"])
    assert (siroka.slika != zelena).any(axis=2).sum() > (uska.slika != zelena).any(axis=2).sum()
    assert ((uska.slika != zelena).any(axis=2) <= uska.maska).all()  # bez proširenja: ništa van maske


def test_matrica_u_original(postavke):
    iz = izrez_pod_uglom(60, x0=1000, y0=400)
    p = u_beealarmed(iz, postavke)
    cy, cx = np.argwhere(iz.maska).mean(axis=0)
    centar = u_original([(74.5, 149.5)], p.matrica)[0]
    assert centar == pytest.approx((cx + 1000, cy + 400), abs=1.5)
    tacke = np.array([[1300.0, 700.0], [1650.0, 1100.0]])
    naprijed = tacke @ p.matrica[:, :2].T + p.matrica[:, 2]
    assert u_original(naprijed, p.matrica) == pytest.approx(tacke)
    uglovi = okvir_u_original((0, 0, 150, 300), p.matrica)
    assert uglovi.shape == (4, 2)
    assert np.hypot(*(uglovi[1] - uglovi[0])) == pytest.approx(150 / p.skala, rel=1e-6)


def test_smjer_bez(postavke):
    p = u_beealarmed(izrez_pod_uglom(210), dict(postavke, smjer="bez"))
    assert not p.okrenuta and p.pouzdanost_smjera == 0.0
    with pytest.raises(ValueError):
        u_beealarmed(izrez_pod_uglom(0), dict(postavke, smjer="nesto"))
    with pytest.raises(ValueError):
        u_beealarmed(izrez_pod_uglom(0), dict(postavke, maska="nesto"))


def test_drugi_krug_ispravlja_ugao_i_duzinu(postavke):
    iz = izrez_pod_uglom(30)
    iz.ugao = (iz.ugao + 20) % 180                                   # osa iz #100 pogrešna za 20°
    iz.duzina *= 1.15                                                # i dužina precijenjena 15 %
    bez = u_beealarmed(iz, postavke)
    sa = u_beealarmed(iz, dict(postavke, drugi_krug=True))
    e_bez, e_sa = elipsa_iz_maske(bez.maska), elipsa_iz_maske(sa.maska)
    assert min(e_bez["ugao"], 180 - e_bez["ugao"]) > 15
    assert min(e_sa["ugao"], 180 - e_sa["ugao"]) < 3
    assert elipsa_klasicno(sa.slika)["duzina"] == pytest.approx(210, rel=0.03)   # mjera iz #99 daje 210
    assert e_sa["duzina"] == pytest.approx(210, rel=0.1)
    assert abs(sa.ispravka_ugla) == pytest.approx(20, abs=3)
    assert sa.ispravka_duzine == pytest.approx(1.15, rel=0.1)
    cy, cx = np.argwhere(iz.maska).mean(axis=0)                     # matrica i dalje vodi u original
    assert u_original([(e_sa["cx"], e_sa["cy"])], sa.matrica)[0] == pytest.approx((cx, cy), abs=4)


def test_drugi_krug_van_granica(postavke):
    iz = izrez_pod_uglom(30)
    iz.ugao = (iz.ugao + 60) % 180                                   # 60° > max_ispravka_ugla (45)
    r = u_beealarmed(iz, dict(postavke, drugi_krug=True))
    assert r.ispravka_ugla == 0.0 and r.ispravka_duzine == 1.0


def test_stroga_maska_bez_drveta_izmedju_nogu():
    slika, tijelo = uspravna_pcela()
    for x in (420, 780):                                             # "noge": tanke tamne linije uz tijelo
        cv2.line(slika, (x, 450), (600, 600), (40, 35, 30), 8)
    m100 = cv2.dilate(tijelo, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (301, 61))) > 0   # gruba maska
    o = osobine_mrlje(m100)
    iz = Izrez(slika=slika, maska=m100, okvir=(0, 0, N, N), ugao=0.0, duzina=o["duzina"], sirina=o["sirina"],
               solidnost=o["solidnost"], pov_rel=1.0, ostrina=50.0, uz_strukturu=0.0)
    m = stroga_maska(iz)
    drvo_u_100 = m100 & (slika == DRVO).all(axis=2)
    assert drvo_u_100.sum() > 20000                                   # gruba maska ima dosta drveta
    assert (m & drvo_u_100).sum() < 0.05 * drvo_u_100.sum()          # stroga ga skoro nema
    assert (m & (tijelo > 0)).sum() > 0.95 * tijelo.sum()            # a tijelo je ostalo


def test_smjer_po_obliku():
    m = np.zeros((300, 150), bool)
    cv2.ellipse(m.view(np.uint8), (75, 120), (25, 40), 0, 0, 360, 1, -1)   # glava/prsa gore, manji
    cv2.ellipse(m.view(np.uint8), (75, 200), (35, 60), 0, 0, 360, 1, -1)   # zadak dolje, veći
    assert smjer_po_obliku(m)[0]
    assert not smjer_po_obliku(m[::-1])[0]


def test_balans_slike():
    slika = np.full((100, 100, 3), (100, 80, 60), np.uint8)
    slika[:5, :5] = (200, 220, 240)                                 # najsvjetlijih ~0,25 %
    f = balans_slike(slika, procenat=0.1)
    assert f == pytest.approx(255 / np.array([200, 220, 240]))
    assert tuple(primijeni_balans(slika, f)[0, 0]) == (255, 255, 255)


def test_prazna_maska(postavke):
    iz = izrez_pod_uglom(0)
    iz.maska = np.zeros_like(iz.maska)
    with pytest.raises(ValueError):
        u_beealarmed(iz, postavke)


def test_balans_za():
    slika = np.full((20, 20, 3), 100, np.uint8)
    assert balans_za(slika, {"balans": "bez"}) is None
    assert balans_za(slika, {"balans": "bijela_tacka", "balans_procenat": 1.0}) == pytest.approx([2.55] * 3)


def test_prilagodi_boju_lab_i_ab():
    rng = np.random.default_rng(0)
    slika = np.clip(rng.normal((150, 90, 40), (20, 15, 10), (60, 40, 3)), 0, 255).astype(np.uint8)
    maska = np.ones((60, 40), bool)
    m0, s0 = statistika_boje(slika, maska)
    cilj_m, cilj_s = np.array([110.0, 135.0, 120.0]), np.array([20.0, 6.0, 8.0])
    lab = prilagodi_boju(slika, maska, cilj_m, cilj_s, "lab")
    m, s = statistika_boje(lab, maska)
    assert m == pytest.approx(cilj_m, abs=2.5) and s == pytest.approx(cilj_s, abs=2.5)
    ab = prilagodi_boju(slika, maska, cilj_m, cilj_s, "ab")
    m, s = statistika_boje(ab, maska)
    assert m[0] == pytest.approx(m0[0], abs=1.5)                    # svjetlina ostaje
    assert m[1:] == pytest.approx(cilj_m[1:], abs=2.5)
    with pytest.raises(ValueError):
        prilagodi_boju(slika, maska, cilj_m, cilj_s, "rgb")


def test_prilagodi_boju_cuva_razliku_mrlje():
    slika = np.full((80, 80, 3), (150, 100, 50), np.uint8)
    cv2.circle(slika, (40, 40), 6, (170, 60, 70), -1)                # crvenkasta "grinja"
    maska = np.ones((80, 80), bool)
    nova = prilagodi_boju(slika, maska, [120, 128, 128], [20, 5, 5], "ab")
    lab = cv2.cvtColor(nova, cv2.COLOR_RGB2LAB).astype(int)
    assert lab[40, 40, 1] > lab[5, 5, 1] + 5                         # mrlja ostaje crvenija (a*) od tijela
    van = np.zeros((80, 80), bool)
    van[:10] = True
    samo_vrh = prilagodi_boju(slika, van, [120, 128, 128], [20, 5, 5], "lab", tijelo=maska)
    assert (samo_vrh[10:] == slika[10:]).all()                       # van maske se ništa ne mijenja


def test_u_beealarmed_sa_bojom(postavke):
    iz = izrez_pod_uglom(20)
    cilj_m, cilj_s = [120.0, 140.0, 125.0], [25.0, 6.0, 6.0]
    p = dict(postavke, drugi_krug=True, boja={"metoda": "lab", "kanali": "lab", "cilj_srednja": cilj_m,
                                               "cilj_std": cilj_s})
    r = u_beealarmed(iz, p)
    m, _ = statistika_boje(r.slika, maska_klasicno(r.slika))
    assert m == pytest.approx(cilj_m, abs=6)
    assert tuple(r.slika[0, 0]) == tuple(postavke["boja_pozadine"])  # pozadina netaknuta
    with pytest.raises(ValueError):
        u_beealarmed(iz, dict(p, boja={"metoda": "nesto"}))
