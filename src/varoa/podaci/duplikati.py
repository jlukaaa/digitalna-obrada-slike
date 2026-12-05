"""Skoro iste slike: perceptualni hash i Hammingova udaljenost.

Pitanje: ima li u skupu skoro istih slika (ista pčela iz uzastopnih kadrova videa) i
koliko ih je završilo u različitim dijelovima (train, val, test)? Ako test slika ima
skoro istu sliku u train dijelu, rezultat na testu je bolji nego što stvarno jeste.

Dvije metode:

**A. Perceptualni hash (prvi pokušaj).**

1. Svaka slika se svede na **otisak od 64 bita** (perceptualni hash):
   - ``ahash``: slika se smanji na 8×8, siva; bit je 1 ako je piksel svjetliji od
     prosjeka svih 64 piksela;
   - ``dhash``: slika se smanji na 9×8, siva; bit je 1 ako je desni susjed svjetliji
     od piksela (8 poređenja po redu × 8 redova).
   Skoro iste slike daju skoro iste otiske.
2. Dva otiska se porede **Hammingovom udaljenošću**: u koliko od 64 bita se razlikuju
   (0 = isti otisak, 64 = potpuno suprotan).
3. Parovi sa udaljenošću do praga se broje po kombinaciji dijelova iz ``podjela.csv``.

Na ovom skupu hash ne razlikuje pčele: slike su izrezane i poravnate (pčela uspravna, u
sredini, ista veličina, ista zelena podloga), pa na 8×8 ostaje uglavnom orijentacija pčele.

**B. Korelacija smanjenih slika u boji.**

1. Svaka slika se smanji na 32×64 u boji (6144 broja), od brojeva se oduzme njihov prosjek
   i podijeli se dužinom vektora (``vektor_slike``).
2. Sličnost dva vektora je njihov skalarni proizvod = **Pearsonova korelacija** (−1 … 1,
   1 = isti oblik). Ukupna svjetlina i kontrast slike ne utiču na nju.
3. Parovi sa korelacijom bar ``prag`` se broje po dijelovima (``prebroj_po_dijelovima``
   sa ``kolona="korelacija"``).

Na ovom skupu ni ovo ne razdvaja dovoljno: zelena pozadina (oko tri četvrtine slike) čini i
različite pčele sličnim (korelacija ~0,8), a razlike u pozi (noge, antene) između uzastopnih
kadrova smanjuju korelaciju skoro istih slika.

**C. Korelacija sa oduzetom prosječnom slikom i malim pomakom** (``korelacija_sa_pomakom``).

1. Slike se smanje na 32×64 u boji (``male_slike``); od svake se oduzme **prosječna slika**
   cijelog skupa, pa ostaje samo ono po čemu se slika razlikuje od "prosječne pčele na zelenoj
   podlozi".
2. Za svaki par se proba pomak do ±``pomak`` piksela u svakom smjeru (±2 → 25 pomaka) i uzme
   **najveća** korelacija; poredi se samo dio koji se preklapa (rubovi od ``pomak`` piksela se
   odsijeku), pa je korelacija i dalje pravilno normalizovana.
3. Rezultat je tabela korelacija svih parova (n × n), koja se izračuna jednom i sačuva; ostale
   funkcije (``raspodjela_korelacija``, ``najslicniji_parovi``, ``parovi_u_opsegu``,
   ``parovi_iznad_praga``) primaju je kao ``matrica=``.

Oduzimanje prosjeka je opcionalno (``oduzmi_prosjek``), a prije smanjenja se na svaku sliku može
primijeniti obrada (``male_slike(obrada=...)``), npr. balans boje prema pozadini ili maska tijela.
Na ovom skupu nijedna varijanta nije dala pouzdan prag (vidi ``notebooks/49_skoro_iste_slike.ipynb``).

Funkcije vraćaju samo brojeve. Parovi sadrže redne brojeve slika (indekse), a imena slika
se vežu tek u notebooku, pa se ne snimaju u ``results/``.

Primjer::

    from varoa.podaci.duplikati import hashevi_slika, parovi_do_praga, prebroj_po_dijelovima

    h = hashevi_slika(putanje, "dhash")
    parovi = parovi_do_praga(h, 10)
    prebroj_po_dijelovima(parovi, podjela, pragovi=range(11))
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from PIL import Image

VELICINA = 8                 # otisak 8×8 = 64 bita
VELICINA_KORELACIJE = (32, 64)  # širina × visina smanjene slike za korelaciju (u boji: 6144 broja)
FILTER = Image.Resampling.BOX  # smanjenje: prosjek svih piksela u svakom polju
HASHEVI = ("ahash", "dhash")
DIJELOVI = ("train", "val", "test")

# Broj jedinica u svakom bajtu 0–255; za brzo brojanje bita u velikom nizu.
_JEDINICE_U_BAJTU = np.array([bin(b).count("1") for b in range(256)], dtype=np.uint8)


def _siva_mala(slika: Image.Image | np.ndarray | Path | str, sirina: int, visina: int) -> np.ndarray:
    """Otvori sliku (putanja, PIL ili numpy RGB), pretvori u sivu i smanji na ``sirina × visina``."""
    if isinstance(slika, np.ndarray):
        slika = Image.fromarray(slika.astype(np.uint8))
    elif not isinstance(slika, Image.Image):
        with Image.open(slika) as s:
            slika = s.convert("L")
    siva = slika.convert("L").resize((sirina, visina), FILTER)
    return np.asarray(siva, dtype=np.float64)


def _bitovi_u_broj(bitovi: np.ndarray) -> int:
    """Niz tačno/netačno pretvori u cijeli broj; prvi bit (gore lijevo) je najznačajniji."""
    broj = 0
    for b in bitovi.ravel():
        broj = (broj << 1) | int(b)
    return broj


def ahash(slika, velicina: int = VELICINA) -> int:
    """Prosječni hash (aHash).

    Ulaz:
        slika: putanja, PIL slika ili numpy RGB niz.
        velicina: stranica smanjene slike; otisak ima ``velicina²`` bita (8 → 64).
    Izlaz:
        cijeli broj 0 … 2^64 − 1. Bit je 1 gdje je piksel smanjene sive slike
        svjetliji od prosjeka svih piksela.
    """
    mala = _siva_mala(slika, velicina, velicina)
    return _bitovi_u_broj(mala > mala.mean())


def dhash(slika, velicina: int = VELICINA) -> int:
    """Diferencijalni hash (dHash).

    Ulaz:
        slika: putanja, PIL slika ili numpy RGB niz.
        velicina: broj redova i poređenja po redu; otisak ima ``velicina²`` bita (8 → 64).
    Izlaz:
        cijeli broj 0 … 2^64 − 1. Slika se smanji na ``(velicina + 1) × velicina``;
        bit je 1 gdje je desni susjed svjetliji od piksela.
    """
    mala = _siva_mala(slika, velicina + 1, velicina)
    return _bitovi_u_broj(mala[:, 1:] > mala[:, :-1])


def hamming(a: int, b: int) -> int:
    """Hammingova udaljenost dva otiska: u koliko bita se razlikuju."""
    return bin(a ^ b).count("1")


def broj_jedinica(niz: np.ndarray) -> np.ndarray:
    """Broj bita 1 u svakom elementu niza ``uint64`` (isti oblik kao ulaz)."""
    niz = np.ascontiguousarray(niz, dtype=np.uint64)
    bajtovi = niz.view(np.uint8).reshape(*niz.shape, 8)
    return _JEDINICE_U_BAJTU[bajtovi].sum(axis=-1, dtype=np.int64)


def hashevi_slika(putanje: list[Path], vrsta: str = "dhash", napredak: bool = True) -> np.ndarray:
    """Otisak za svaku sliku sa spiska.

    Ulaz:
        putanje: putanje do slika, redoslijed se čuva.
        vrsta: ``"ahash"`` ili ``"dhash"``.
    Izlaz:
        niz ``uint64`` dužine ``len(putanje)``.
    """
    if vrsta not in HASHEVI:
        raise ValueError(f"Nepoznat hash '{vrsta}', dozvoljeno: {HASHEVI}")
    funkcija = ahash if vrsta == "ahash" else dhash
    if napredak:
        from tqdm.auto import tqdm
        putanje = tqdm(putanje, desc=vrsta)
    return np.array([funkcija(p) for p in putanje], dtype=np.uint64)


def parovi_do_praga(hashevi: np.ndarray, prag: int, blok: int = 256) -> pd.DataFrame:
    """Svi parovi slika čiji su otisci udaljeni najviše ``prag`` bita.

    Poredi se svaka slika sa svakom (n·(n−1)/2 parova), u blokovima od ``blok`` redova
    da ne bi trebalo previše memorije.

    Ulaz:
        hashevi: niz ``uint64`` (iz ``hashevi_slika``).
        prag: najveća udaljenost koja se vraća (uključivo).
    Izlaz:
        tabela sa kolonama ``i``, ``j`` (redni brojevi slika, ``i < j``) i ``udaljenost``,
        sortirana po udaljenosti.
    """
    h = np.asarray(hashevi, dtype=np.uint64)
    n = len(h)
    sve_i, sve_j, sve_d = [], [], []
    for pocetak in range(0, n, blok):
        kraj = min(pocetak + blok, n)
        d = broj_jedinica(h[pocetak:kraj, None] ^ h[None, :])      # (blok, n) udaljenosti
        redovi = np.arange(pocetak, kraj)[:, None]
        maska = (d <= prag) & (np.arange(n)[None, :] > redovi)     # samo j > i, bez para sa sobom
        i, j = np.nonzero(maska)
        sve_i.append(i + pocetak)
        sve_j.append(j)
        sve_d.append(d[i, j])
    parovi = pd.DataFrame({
        "i": np.concatenate(sve_i) if sve_i else np.array([], dtype=int),
        "j": np.concatenate(sve_j) if sve_j else np.array([], dtype=int),
        "udaljenost": np.concatenate(sve_d) if sve_d else np.array([], dtype=int),
    })
    return parovi.sort_values(["udaljenost", "i", "j"], ignore_index=True)


def raspodjela_udaljenosti(hashevi: np.ndarray, blok: int = 256) -> np.ndarray:
    """Koliko parova ima svaku udaljenost 0–64 (niz dužine 65)."""
    h = np.asarray(hashevi, dtype=np.uint64)
    n = len(h)
    brojevi = np.zeros(65, dtype=np.int64)
    for pocetak in range(0, n, blok):
        kraj = min(pocetak + blok, n)
        d = broj_jedinica(h[pocetak:kraj, None] ^ h[None, :])
        maska = np.arange(n)[None, :] > np.arange(pocetak, kraj)[:, None]
        brojevi += np.bincount(d[maska], minlength=65)
    return brojevi


def _slike_sa_blizancem(i, j, di, dj, u_dijelu: str, blizanac_u: list[str]) -> int:
    """Broj različitih slika iz dijela ``u_dijelu`` koje imaju par u nekom od dijelova ``blizanac_u``.

    Par (i, j) se gleda u oba smjera: slika iz ``u_dijelu`` može biti i prva i druga u paru.
    """
    prve = i[(di == u_dijelu) & np.isin(dj, blizanac_u)]
    druge = j[(dj == u_dijelu) & np.isin(di, blizanac_u)]
    return len(set(prve.tolist()) | set(druge.tolist()))


def vektor_slike(slika, velicina: tuple[int, int] = VELICINA_KORELACIJE) -> np.ndarray:
    """Smanjena slika u boji kao vektor dužine 1 sa srednjom vrijednošću 0.

    Ulaz:
        slika: putanja, PIL slika ili numpy RGB niz.
        velicina: (širina, visina) smanjene slike.
    Izlaz:
        niz ``float32`` dužine širina·visina·3. Skalarni proizvod dva takva vektora je
        Pearsonova korelacija slika. Slika u kojoj su svi brojevi isti (npr. potpuno
        siva) daje nule, pa joj je korelacija 0 sa svim slikama.
    """
    if isinstance(slika, np.ndarray):
        slika = Image.fromarray(slika.astype(np.uint8))
    elif not isinstance(slika, Image.Image):
        with Image.open(slika) as s:
            slika = s.convert("RGB")
    mala = np.asarray(slika.convert("RGB").resize(velicina, FILTER), dtype=np.float64).ravel()
    mala = mala - mala.mean()
    duzina = np.linalg.norm(mala)
    return (mala / duzina if duzina > 0 else mala).astype(np.float32)


def vektori_slika(putanje: list[Path], velicina: tuple[int, int] = VELICINA_KORELACIJE,
                  napredak: bool = True) -> np.ndarray:
    """``vektor_slike`` za svaku sliku sa spiska; niz oblika (broj slika, širina·visina·3)."""
    if napredak:
        from tqdm.auto import tqdm
        putanje = tqdm(putanje, desc="vektori")
    return np.stack([vektor_slike(p, velicina) for p in putanje])


def male_slike(putanje: list[Path], velicina: tuple[int, int] = VELICINA_KORELACIJE,
               obrada: Callable[[np.ndarray], np.ndarray] | None = None,
               napredak: bool = True) -> np.ndarray:
    """Sve slike smanjene na ``velicina`` (širina, visina) u boji, filterom BOX.

    Ulaz:
        obrada: funkcija koja se primijeni na svaku originalnu sliku (numpy RGB uint8)
            **prije** smanjenja, npr. balans boje prema pozadini ili maska tijela.
            ``None`` = original.
    Izlaz:
        niz ``float32`` oblika (broj slika, visina, širina, 3), vrijednosti 0–255.
    """
    if napredak:
        from tqdm.auto import tqdm
        putanje = tqdm(putanje, desc="male slike")
    male = []
    for p in putanje:
        with Image.open(p) as s:
            slika = np.asarray(s.convert("RGB"))
        if obrada is not None:
            slika = obrada(slika)
        male.append(np.asarray(Image.fromarray(slika).resize(velicina, FILTER), dtype=np.float32))
    return np.stack(male)


def _normalizuj_redove(x: np.ndarray) -> np.ndarray:
    """Svaki red: oduzmi njegov prosjek i podijeli dužinom (red sa svim istim brojevima ostaje nula)."""
    x = x - x.mean(axis=1, keepdims=True)
    duzina = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, duzina, out=np.zeros_like(x), where=duzina > 0)


def korelacija_sa_pomakom(male: np.ndarray, pomak: int = 2, oduzmi_prosjek: bool = True,
                          blok: int = 512, napredak: bool = True) -> np.ndarray:
    """Korelacija svih parova slika, sa oduzetom prosječnom slikom i najboljim malim pomakom.

    Ulaz:
        male: iz ``male_slike``, oblik (n, visina, širina, 3).
        pomak: najveći pomak u pikselima, u svakom smjeru; proba se (2·pomak + 1)² pomaka.
        oduzmi_prosjek: oduzeti prosječnu sliku svih ``n`` slika prije poređenja.
    Izlaz:
        tabela ``float32`` oblika (n, n): za par (a, b) najveća korelacija preko svih pomaka.
        Poredi se sredina slike ``a`` (bez rubova od ``pomak`` piksela) sa istom veličinom
        dijela slike ``b`` pomjerenog za (dy, dx). Tabela je simetrična, a na dijagonali je 1
        (slika sa samom sobom bez pomaka).
    """
    x = np.asarray(male, dtype=np.float32)
    if oduzmi_prosjek:
        x = x - x.mean(axis=0, keepdims=True)
    n, visina, sirina, _ = x.shape
    k = pomak
    sredina = _normalizuj_redove(x[:, k:visina - k, k:sirina - k, :].reshape(n, -1))
    rezultat = np.full((n, n), -1.0, dtype=np.float32)
    pomaci = [(dy, dx) for dy in range(-k, k + 1) for dx in range(-k, k + 1)]
    if napredak:
        from tqdm.auto import tqdm
        pomaci = tqdm(pomaci, desc="pomaci")
    for dy, dx in pomaci:
        pomjereno = _normalizuj_redove(x[:, k + dy:visina - k + dy, k + dx:sirina - k + dx, :].reshape(n, -1))
        for pocetak in range(0, n, blok):
            kraj = min(pocetak + blok, n)
            np.maximum(rezultat[pocetak:kraj], sredina[pocetak:kraj] @ pomjereno.T, out=rezultat[pocetak:kraj])
    np.maximum(rezultat, rezultat.T, out=rezultat)          # par (a, b) i (b, a): uzmi veću vrijednost
    np.fill_diagonal(rezultat, 1.0)
    return rezultat


def _korelacije_po_blokovima(vektori: np.ndarray | None, blok: int, matrica: np.ndarray | None = None):
    """Prolazi kroz sve parove (i < j) u blokovima redova.

    Korelacije se ili računaju iz ``vektori`` (skalarni proizvod), ili čitaju iz gotove
    tabele ``matrica`` (n × n, npr. iz ``korelacija_sa_pomakom``).

    Za svaki blok vraća ``(pocetak, korelacije, maska)``: korelacije bloka sa svim slikama
    (oblik blok × n) i masku parova sa j > i.
    """
    if matrica is not None:
        n = len(matrica)
    else:
        v = np.asarray(vektori, dtype=np.float32)
        n = len(v)
    for pocetak in range(0, n, blok):
        kraj = min(pocetak + blok, n)
        korelacije = matrica[pocetak:kraj] if matrica is not None else v[pocetak:kraj] @ v.T
        maska = np.arange(n)[None, :] > np.arange(pocetak, kraj)[:, None]
        yield pocetak, korelacije, maska


def raspodjela_korelacija(vektori: np.ndarray | None = None, binova: int = 2000, blok: int = 512,
                          matrica: np.ndarray | None = None):
    """Koliko parova ima koju korelaciju.

    Izlaz:
        ``(brojevi, granice)``: histogram svih parova na opsegu −1 … 1 sa ``binova`` binova
        (2000 → širina bina 0,001) i ``binova + 1`` granica.
    """
    granice = np.linspace(-1.0, 1.0, binova + 1)
    brojevi = np.zeros(binova, dtype=np.int64)
    for _, korelacije, maska in _korelacije_po_blokovima(vektori, blok, matrica):
        brojevi += np.histogram(np.clip(korelacije[maska], -1, 1), bins=granice)[0]
    return brojevi, granice


def najslicniji_parovi(vektori: np.ndarray | None, broj: int, blok: int = 512,
                       matrica: np.ndarray | None = None) -> pd.DataFrame:
    """``broj`` parova sa najvećom korelacijom.

    Izlaz:
        tabela ``i``, ``j`` (``i < j``), ``korelacija``, sortirana od najsličnijeg para.
    """
    najbolji_i = np.array([], dtype=np.int64)
    najbolji_j = np.array([], dtype=np.int64)
    najbolji_k = np.array([], dtype=np.float32)
    for pocetak, korelacije, maska in _korelacije_po_blokovima(vektori, blok, matrica):
        i, j = np.nonzero(maska)
        k = korelacije[i, j]
        if len(k) > broj:                                   # iz bloka samo njegovih ``broj`` najboljih
            izbor = np.argpartition(k, -broj)[-broj:]
            i, j, k = i[izbor], j[izbor], k[izbor]
        najbolji_i = np.concatenate([najbolji_i, i + pocetak])
        najbolji_j = np.concatenate([najbolji_j, j])
        najbolji_k = np.concatenate([najbolji_k, k])
        if len(najbolji_k) > broj:                          # spoji sa dosadašnjim i zadrži najboljih ``broj``
            izbor = np.argpartition(najbolji_k, -broj)[-broj:]
            najbolji_i, najbolji_j, najbolji_k = najbolji_i[izbor], najbolji_j[izbor], najbolji_k[izbor]
    parovi = pd.DataFrame({"i": najbolji_i, "j": najbolji_j, "korelacija": najbolji_k})
    return parovi.sort_values(["korelacija", "i", "j"], ascending=[False, True, True], ignore_index=True)


def parovi_iznad_praga(vektori: np.ndarray | None, prag: float, blok: int = 512,
                       max_parova: int = 5_000_000, matrica: np.ndarray | None = None) -> pd.DataFrame:
    """Svi parovi sa korelacijom bar ``prag``.

    Ulaz:
        prag: najmanja korelacija koja se vraća (uključivo).
        max_parova: zaštita od preniskog praga (svi parovi su oko 21 milion); ako bi parova
            bilo više, javlja se greška umjesto da se potroši sva memorija.
    Izlaz:
        tabela ``i``, ``j`` (``i < j``), ``korelacija``, sortirana od najsličnijeg para.
    """
    sve_i, sve_j, sve_k = [], [], []
    ukupno = 0
    for pocetak, korelacije, maska in _korelacije_po_blokovima(vektori, blok, matrica):
        i, j = np.nonzero(maska & (korelacije >= prag))
        ukupno += len(i)
        if ukupno > max_parova:
            raise ValueError(f"Prag {prag} daje više od {max_parova} parova; izaberi veći prag.")
        sve_i.append(i + pocetak)
        sve_j.append(j)
        sve_k.append(korelacije[i, j])
    parovi = pd.DataFrame({
        "i": np.concatenate(sve_i) if sve_i else np.array([], dtype=int),
        "j": np.concatenate(sve_j) if sve_j else np.array([], dtype=int),
        "korelacija": np.concatenate(sve_k) if sve_k else np.array([], dtype=np.float32),
    })
    return parovi.sort_values(["korelacija", "i", "j"], ascending=[False, True, True], ignore_index=True)


def parovi_u_opsegu(vektori: np.ndarray | None, od: float, do: float, blok: int = 512,
                    max_parova: int = 5_000_000, matrica: np.ndarray | None = None) -> pd.DataFrame:
    """Svi parovi sa korelacijom u opsegu ``od ≤ korelacija < do``.

    Služi za ručni pregled po opsezima (npr. 0,935–0,940): iz opsega se nasumično izabere
    nekoliko parova i ocijeni koliko ih je skoro ista slika.

    Izlaz:
        tabela ``i``, ``j`` (``i < j``), ``korelacija``.
    """
    sve_i, sve_j, sve_k = [], [], []
    ukupno = 0
    for pocetak, korelacije, maska in _korelacije_po_blokovima(vektori, blok, matrica):
        i, j = np.nonzero(maska & (korelacije >= od) & (korelacije < do))
        ukupno += len(i)
        if ukupno > max_parova:
            raise ValueError(f"Opseg {od}–{do} ima više od {max_parova} parova; izaberi uži opseg.")
        sve_i.append(i + pocetak)
        sve_j.append(j)
        sve_k.append(korelacije[i, j])
    return pd.DataFrame({
        "i": np.concatenate(sve_i) if sve_i else np.array([], dtype=int),
        "j": np.concatenate(sve_j) if sve_j else np.array([], dtype=int),
        "korelacija": np.concatenate(sve_k) if sve_k else np.array([], dtype=np.float32),
    })


def prebroj_po_dijelovima(parovi: pd.DataFrame, podjela: pd.DataFrame, pragovi,
                          kolona: str = "udaljenost") -> pd.DataFrame:
    """Za svaki prag prebroj parove po kombinaciji dijelova i "pokvarene" val/test slike.

    Ulaz:
        parovi: iz ``parovi_do_praga`` (kolona ``udaljenost``, broje se parovi ≤ prag) ili
            iz ``parovi_iznad_praga`` (``kolona="korelacija"``, broje se parovi ≥ prag).
            Parovi moraju pokrivati sve tražene pragove.
        podjela: tabela sa kolonama ``dio`` i ``klasa``, u istom redoslijedu kao hashevi
            (red ``k`` = slika ``k``).
        pragovi: npr. ``range(11)``.
    Izlaz:
        jedan red po pragu, samo brojevi:

        - ``parova``: ukupno parova sa udaljenošću ≤ prag;
        - ``train-train``, ``train-val``, ``train-test``, ``val-val``, ``val-test``,
          ``test-test``: parovi po kombinaciji dijelova;
        - ``val_sa_blizancem_u_train``, ``test_sa_blizancem_u_train``: broj val / test slika
          koje imaju bar jednu skoro istu sliku u train dijelu (direktno govori koliko je
          rezultat na val / testu ugrožen);
        - ``test_sa_blizancem_u_train_ili_val``: isto, a blizanac je u train ili val dijelu;
        - ``parova_razlicite_klase``: parovi skoro istih slika sa različitom oznakom
          (moguća greška u oznakama).
    """
    dio = podjela["dio"].to_numpy()
    klasa = podjela["klasa"].to_numpy()
    redovi = []
    for prag in pragovi:
        if kolona == "korelacija":
            p = parovi[parovi[kolona] >= prag]
        else:
            p = parovi[parovi[kolona] <= prag]
        di, dj = dio[p["i"].to_numpy()], dio[p["j"].to_numpy()]
        red = {"prag": prag, "parova": len(p)}

        # Kombinacija dijelova, bez obzira na redoslijed u paru (train-test = test-train):
        # dijelovi se pretvore u brojeve 0, 1, 2 i za svaki par uzme (manji, veći).
        broj_dijela = {d: k for k, d in enumerate(DIJELOVI)}          # train → 0, val → 1, test → 2
        ki = pd.Series(di, dtype=object).map(broj_dijela).to_numpy(dtype=int)
        kj = pd.Series(dj, dtype=object).map(broj_dijela).to_numpy(dtype=int)
        manji, veci = np.minimum(ki, kj), np.maximum(ki, kj)
        for k, a in enumerate(DIJELOVI):
            for m in range(k, len(DIJELOVI)):
                red[f"{a}-{DIJELOVI[m]}"] = int(((manji == k) & (veci == m)).sum())

        i, j = p["i"].to_numpy(), p["j"].to_numpy()
        red["val_sa_blizancem_u_train"] = _slike_sa_blizancem(i, j, di, dj, "val", ["train"])
        red["test_sa_blizancem_u_train"] = _slike_sa_blizancem(i, j, di, dj, "test", ["train"])
        red["test_sa_blizancem_u_train_ili_val"] = _slike_sa_blizancem(i, j, di, dj, "test", ["train", "val"])
        red["parova_razlicite_klase"] = int((klasa[i] != klasa[j]).sum())
        redovi.append(red)
    return pd.DataFrame(redovi)
