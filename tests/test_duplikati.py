"""Testovi za skoro iste slike, na umjetnim slikama napravljenim u samom testu."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from varoa.podaci.duplikati import (
    ahash,
    broj_jedinica,
    dhash,
    hamming,
    hashevi_slika,
    korelacija_sa_pomakom,
    male_slike,
    najslicniji_parovi,
    parovi_do_praga,
    parovi_iznad_praga,
    parovi_u_opsegu,
    prebroj_po_dijelovima,
    raspodjela_korelacija,
    raspodjela_udaljenosti,
    vektor_slike,
    vektori_slika,
)

SVE_JEDINICE = 2**64 - 1


def _gradijent(rastuci=True, oblik=(300, 150)):
    """Siva slika koja ide od tamne (lijevo) ka svijetloj (desno), ili obrnuto."""
    red = np.linspace(0, 255, oblik[1])
    if not rastuci:
        red = red[::-1]
    niz = np.tile(red, (oblik[0], 1)).astype(np.uint8)
    return Image.fromarray(np.stack([niz] * 3, axis=-1))


def _sum(seed, oblik=(300, 150, 3)):
    """Nasumična slika (različita za svaki seed)."""
    return np.random.default_rng(seed).integers(0, 256, oblik, dtype=np.uint8)


def _uzorak(seed):
    """Slika sa krupnom strukturom (mrlje, kao pčela na pozadini), vrijednosti 0–200.

    Nasumičan raspored 8×16 se glatko uveća na 150×300, pa smanjena slika za hash
    ima jasne razlike između polja (kod čistog šuma su sva polja skoro ista).
    """
    malo = np.random.default_rng(seed).integers(0, 201, (16, 8), dtype=np.uint8)
    siva = Image.fromarray(malo).resize((150, 300), Image.Resampling.BILINEAR)
    return np.stack([np.asarray(siva)] * 3, axis=-1)


def test_ahash_pola_crno_pola_bijelo():
    niz = np.zeros((300, 150, 3), dtype=np.uint8)
    niz[:, 75:] = 255                                       # desna polovina bijela
    # u svakom od 8 redova: 4 nule pa 4 jedinice → 0b00001111 ponovljeno 8 puta
    assert ahash(niz) == int("00001111" * 8, 2)


def test_ahash_jednobojna_slika_su_sve_nule():
    assert ahash(Image.new("RGB", (150, 300), (90, 160, 90))) == 0


def test_dhash_gradijent():
    assert dhash(_gradijent(rastuci=True)) == SVE_JEDINICE     # desni susjed uvijek svjetliji
    assert dhash(_gradijent(rastuci=False)) == 0               # desni susjed uvijek tamniji


def test_otisak_ima_64_bita():
    for funkcija in (ahash, dhash):
        h = funkcija(_sum(1))
        assert 0 <= h <= SVE_JEDINICE


def test_ista_slika_isti_otisak_i_posvijetljena_slika_skoro_isti():
    slika = _uzorak(2)
    svjetlija = slika + 20                                  # vrijednosti ostaju ≤ 220, bez odsijecanja
    sa_sumom = np.clip(slika + np.random.default_rng(9).normal(0, 3, slika.shape), 0, 255).astype(np.uint8)
    for funkcija in (ahash, dhash):
        assert hamming(funkcija(slika), funkcija(slika)) == 0
        assert hamming(funkcija(slika), funkcija(svjetlija)) == 0    # isti pomak svuda: poređenja ista
        assert hamming(funkcija(slika), funkcija(sa_sumom)) <= 3     # malo šuma: skoro isti otisak


def test_razlicite_slike_daleki_otisci():
    for funkcija in (ahash, dhash):
        assert hamming(funkcija(_uzorak(3)), funkcija(_uzorak(4))) > 15


def test_hamming():
    assert hamming(0b1011, 0b0001) == 2
    assert hamming(0, SVE_JEDINICE) == 64
    assert hamming(5, 5) == 0


def test_broj_jedinica_isti_kao_python():
    brojevi = np.random.default_rng(5).integers(0, 2**63, 1000, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
    ocekivano = [bin(int(b)).count("1") for b in brojevi]
    assert broj_jedinica(brojevi).tolist() == ocekivano
    assert broj_jedinica(np.array([SVE_JEDINICE], dtype=np.uint64)).tolist() == [64]


def test_hashevi_slika_i_nepoznat_hash(tmp_path):
    putanje = []
    for k in range(3):
        putanja = tmp_path / f"{k}.png"
        Image.fromarray(_sum(10 + k)).save(putanja)
        putanje.append(putanja)
    h = hashevi_slika(putanje, "dhash", napredak=False)
    assert h.dtype == np.uint64 and len(h) == 3
    assert int(h[1]) == dhash(putanje[1])
    with pytest.raises(ValueError, match="Nepoznat hash"):
        hashevi_slika(putanje, "phash", napredak=False)


@pytest.mark.parametrize("blok", [1, 2, 256])
def test_parovi_do_praga(blok):
    #                 0    1    2 (od 0 se razlikuje u 2 bita)   3
    h = np.array([0b0, 0b1, 0b11, SVE_JEDINICE], dtype=np.uint64)
    parovi = parovi_do_praga(h, prag=1, blok=blok)
    assert list(zip(parovi["i"], parovi["j"], parovi["udaljenost"])) == [(0, 1, 1), (1, 2, 1)]
    parovi = parovi_do_praga(h, prag=2, blok=blok)
    assert (0, 2, 2) in set(zip(parovi["i"], parovi["j"], parovi["udaljenost"]))
    assert len(parovi) == 3                                 # slika 3 je daleko od svih


def test_raspodjela_udaljenosti():
    h = np.array([0b0, 0b1, 0b11, SVE_JEDINICE], dtype=np.uint64)
    r = raspodjela_udaljenosti(h, blok=2)
    assert r.sum() == 6                                     # 4·3/2 parova
    assert (r[1], r[2], r[62], r[63], r[64]) == (2, 1, 1, 1, 1)


def test_prebroj_po_dijelovima():
    podjela = pd.DataFrame({
        "dio":   ["train", "test", "test", "val", "train", "test"],
        "klasa": ["varoa", "varoa", "varoa", "bez_varoe", "bez_varoe", "bez_varoe"],
    })
    parovi = pd.DataFrame({
        "i":          [0, 0, 3, 4, 2],
        "j":          [1, 2, 4, 5, 5],
        "udaljenost": [0, 3, 1, 5, 2],
    })
    t = prebroj_po_dijelovima(parovi, podjela, pragovi=[0, 3, 5]).set_index("prag")

    # prag 0: samo (0 train, 1 test)
    assert t.loc[0, "parova"] == 1 and t.loc[0, "train-test"] == 1
    assert t.loc[0, "test_sa_blizancem_u_train"] == 1

    # prag 3: + (0 train, 2 test), (3 val, 4 train), (2 test, 5 test)
    assert t.loc[3, "parova"] == 4
    assert (t.loc[3, "train-test"], t.loc[3, "train-val"], t.loc[3, "test-test"]) == (2, 1, 1)
    assert t.loc[3, "test_sa_blizancem_u_train"] == 2       # slike 1 i 2
    assert t.loc[3, "val_sa_blizancem_u_train"] == 1        # slika 3
    assert t.loc[3, "parova_razlicite_klase"] == 1          # (2 varoa, 5 bez_varoe)

    # prag 5: + (4 train, 5 test) → test slika 5 sada ima blizanca u train
    assert t.loc[5, "train-test"] == 3
    assert t.loc[5, "test_sa_blizancem_u_train"] == 3
    assert t.loc[5, "test_sa_blizancem_u_train_ili_val"] == 3
    assert t.loc[5, "val-test"] == 0


# --- Korelacija smanjenih slika u boji ---

def _uzorak_u_boji(seed):
    """Slika sa krupnom strukturom u boji, vrijednosti 0–200 (kao _uzorak, ali RGB)."""
    malo = np.random.default_rng(seed).integers(0, 201, (16, 8, 3), dtype=np.uint8)
    return np.asarray(Image.fromarray(malo).resize((150, 300), Image.Resampling.BILINEAR))


def test_vektor_slike_duzina_1_i_prosjek_0():
    v = vektor_slike(_uzorak_u_boji(1))
    assert v.shape == (32 * 64 * 3,) and v.dtype == np.float32
    assert np.linalg.norm(v) == pytest.approx(1, abs=1e-5)
    assert v.mean() == pytest.approx(0, abs=1e-6)


def test_vektor_potpuno_sive_slike_su_nule():
    assert not vektor_slike(Image.new("RGB", (150, 300), (120, 120, 120))).any()
    # jednobojna zelena nije nula: R, G i B se razlikuju, a prosjek se oduzima od svih brojeva zajedno
    assert vektor_slike(Image.new("RGB", (150, 300), (90, 160, 90))).any()


def test_korelacija_ne_zavisi_od_svjetline_i_kontrasta():
    slika = _uzorak_u_boji(2).astype(float)
    v = vektor_slike(slika)
    svjetlija = vektor_slike(slika + 30)                    # ≤ 230, bez odsijecanja
    kontrastnija = vektor_slike(slika * 1.2)                # ≤ 240
    assert float(v @ svjetlija) == pytest.approx(1, abs=1e-3)
    assert float(v @ kontrastnija) == pytest.approx(1, abs=1e-3)
    assert float(v @ vektor_slike(_uzorak_u_boji(3))) < 0.5


def test_vektori_slika(tmp_path):
    putanje = []
    for k in range(3):
        putanja = tmp_path / f"{k}.png"
        Image.fromarray(_uzorak_u_boji(20 + k)).save(putanja)
        putanje.append(putanja)
    v = vektori_slika(putanje, napredak=False)
    assert v.shape == (3, 6144)
    assert np.allclose(v[1], vektor_slike(putanje[1]))


def _nasumicni_vektori(n=40, d=12, seed=7):
    v = np.random.default_rng(seed).normal(size=(n, d))
    v[5] = v[3] + 0.01                                       # par (3, 5) skoro isti
    v -= v.mean(axis=1, keepdims=True)
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)


def _svi_parovi(v):
    k = v @ v.T
    i, j = np.triu_indices(len(v), 1)
    return i, j, k[i, j]


@pytest.mark.parametrize("blok", [1, 7, 512])
def test_najslicniji_parovi_isto_kao_direktno(blok):
    v = _nasumicni_vektori()
    i, j, k = _svi_parovi(v)
    redoslijed = np.argsort(-k)[:10]
    t = najslicniji_parovi(v, 10, blok=blok)
    assert list(zip(t["i"], t["j"])) == list(zip(i[redoslijed], j[redoslijed]))
    assert (t.loc[0, "i"], t.loc[0, "j"]) == (3, 5)          # namjerni par je najsličniji
    assert t["korelacija"].is_monotonic_decreasing


@pytest.mark.parametrize("blok", [1, 7, 512])
def test_parovi_iznad_praga_i_raspodjela(blok):
    v = _nasumicni_vektori()
    i, j, k = _svi_parovi(v)
    t = parovi_iznad_praga(v, 0.3, blok=blok)
    assert set(zip(t["i"], t["j"])) == set(zip(i[k >= 0.3], j[k >= 0.3]))
    brojevi, granice = raspodjela_korelacija(v, blok=blok)
    assert brojevi.sum() == len(k) and len(granice) == len(brojevi) + 1


def test_parovi_iznad_praga_zastita():
    with pytest.raises(ValueError, match="izaberi veći prag"):
        parovi_iznad_praga(_nasumicni_vektori(), -1.0, max_parova=100)


def test_prebroj_po_dijelovima_za_korelaciju():
    podjela = pd.DataFrame({"dio": ["train", "test", "val"], "klasa": ["varoa", "varoa", "bez_varoe"]})
    parovi = pd.DataFrame({"i": [0, 0], "j": [1, 2], "korelacija": [0.99, 0.95]})
    t = prebroj_po_dijelovima(parovi, podjela, [0.98, 0.9], kolona="korelacija").set_index("prag")
    assert t.loc[0.98, "parova"] == 1 and t.loc[0.98, "train-test"] == 1      # veća korelacija = sličnije
    assert t.loc[0.9, "parova"] == 2 and t.loc[0.9, "train-val"] == 1
    assert t.loc[0.9, "parova_razlicite_klase"] == 1


@pytest.mark.parametrize("blok", [1, 7, 512])
def test_parovi_u_opsegu(blok):
    v = _nasumicni_vektori()
    i, j, k = _svi_parovi(v)
    t = parovi_u_opsegu(v, 0.1, 0.3, blok=blok)
    u_opsegu = (k >= 0.1) & (k < 0.3)                       # donja granica uključena, gornja ne
    assert set(zip(t["i"], t["j"])) == set(zip(i[u_opsegu], j[u_opsegu]))
    with pytest.raises(ValueError, match="uži opseg"):
        parovi_u_opsegu(v, -1.0, 1.0, max_parova=10)


def test_prebroj_po_dijelovima_mnogo_parova():
    """Isti rezultat kao brojanje "na ruke" za 2000 nasumičnih parova."""
    rng = np.random.default_rng(3)
    podjela = pd.DataFrame({"dio": rng.choice(["train", "val", "test"], 300),
                            "klasa": rng.choice(["varoa", "bez_varoe"], 300)})
    i = rng.integers(0, 299, 2000)
    j = i + rng.integers(1, 300 - i)
    parovi = pd.DataFrame({"i": i, "j": j, "udaljenost": rng.integers(0, 10, 2000)})
    t = prebroj_po_dijelovima(parovi, podjela, [4]).iloc[0]
    p = parovi[parovi["udaljenost"] <= 4]
    dijelovi = [tuple(sorted((podjela["dio"][a], podjela["dio"][b]))) for a, b in zip(p["i"], p["j"])]
    assert t["train-test"] == dijelovi.count(("test", "train"))
    assert t["val-val"] == dijelovi.count(("val", "val"))
    kombinacije = ["train-train", "train-val", "train-test", "val-val", "val-test", "test-test"]
    assert t["parova"] == sum(t[k] for k in kombinacije)


# --- Korelacija sa oduzetom prosječnom slikom i malim pomakom ---

def _male(n=6, seed=11):
    """n nasumičnih "malih slika" 64×32×3 sa krupnom strukturom."""
    rng = np.random.default_rng(seed)
    male = []
    for _ in range(n):
        grubo = rng.integers(0, 201, (8, 4, 3), dtype=np.uint8)
        male.append(np.asarray(Image.fromarray(grubo).resize((32, 64), Image.Resampling.BILINEAR), dtype=np.float32))
    return np.stack(male)


def test_bez_pomaka_i_prosjeka_isto_kao_obicna_korelacija():
    male = _male()
    m = korelacija_sa_pomakom(male, pomak=0, oduzmi_prosjek=False, napredak=False)
    v = male.reshape(len(male), -1)
    v = v - v.mean(axis=1, keepdims=True)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    ocekivano = v @ v.T
    np.fill_diagonal(ocekivano, 1)
    assert np.allclose(m, ocekivano, atol=1e-5)


def test_pomak_pronalazi_pomjerenu_sliku():
    male = _male(n=3)
    pomjerena = np.roll(male[0], shift=(2, -1), axis=(0, 1))   # ista slika, pomjerena 2 dolje i 1 lijevo
    male = np.concatenate([male, pomjerena[None]])
    bez = korelacija_sa_pomakom(male, pomak=0, oduzmi_prosjek=False, napredak=False)
    sa = korelacija_sa_pomakom(male, pomak=2, oduzmi_prosjek=False, napredak=False)
    assert sa[0, 3] == pytest.approx(1, abs=1e-4)              # uz pomak: ista slika
    assert bez[0, 3] < sa[0, 3] - 0.05                         # bez pomaka: osjetno manje
    assert np.allclose(sa, sa.T) and np.allclose(np.diag(sa), 1)


def test_oduzimanje_prosjeka_smanjuje_slicnost_razlicitih_na_istoj_pozadini():
    """Ista jaka "pozadina" + različite male "pčele": bez oduzimanja su slike vrlo slične."""
    rng = np.random.default_rng(4)
    pozadina = _male(n=1, seed=99)[0]
    male = np.stack([pozadina.copy() for _ in range(8)])
    for k in range(8):
        male[k, 20:44, 10:22] = rng.integers(0, 256, (24, 12, 3))
    bez = korelacija_sa_pomakom(male, pomak=0, oduzmi_prosjek=False, napredak=False)
    sa = korelacija_sa_pomakom(male, pomak=0, oduzmi_prosjek=True, napredak=False)
    gornji = np.triu_indices(8, 1)
    assert bez[gornji].mean() > 0.5
    assert sa[gornji].mean() < 0.2


def test_funkcije_isto_rade_nad_gotovom_tabelom():
    v = _nasumicni_vektori()
    matrica = v @ v.T
    assert najslicniji_parovi(None, 10, matrica=matrica).equals(najslicniji_parovi(v, 10))
    assert parovi_u_opsegu(None, 0.1, 0.3, matrica=matrica).equals(parovi_u_opsegu(v, 0.1, 0.3))
    assert parovi_iznad_praga(None, 0.3, matrica=matrica).equals(parovi_iznad_praga(v, 0.3))
    assert (raspodjela_korelacija(matrica=matrica)[0] == raspodjela_korelacija(v)[0]).all()


def test_male_slike(tmp_path):
    putanja = tmp_path / "a.png"
    Image.new("RGB", (150, 300), (10, 200, 30)).save(putanja)
    male = male_slike([putanja], napredak=False)
    assert male.shape == (1, 64, 32, 3) and male.dtype == np.float32
    assert male[0, 0, 0].tolist() == [10, 200, 30]


def test_male_slike_sa_obradom(tmp_path):
    putanja = tmp_path / "a.png"
    Image.new("RGB", (150, 300), (10, 200, 30)).save(putanja)
    male = male_slike([putanja], obrada=lambda s: 255 - s, napredak=False)   # obrada prije smanjenja
    assert male[0, 0, 0].tolist() == [245, 55, 225]
