"""Boja varoe i polena u HSV prostoru (#51).

HSV je kao u OpenCV-u (``cv2.COLOR_RGB2HSV``), isto kao u ``normalizuj`` i kasnije u ``cv2.inRange``:

- H (nijansa): 0–179, ugao na krugu boja podijeljen sa 2 (crvena 0, žuta 30, zelena 60, plava 120);
- S (zasićenost) i V (svjetlina): 0–255.

H je krug: 179 i 0 su susjedi (obje su crvena). Zato se opseg i srednja nijansa računaju
kružno, a opseg nijanse može "preći preko nule", npr. H 170–8.

Oznaka je pravougaonik ``(x, y, sirina, visina)`` u pikselima slike. U histogram ulaze samo
pikseli elipse upisane u pravougaonik, jer su grinja i grudvica polena ovalne, a uglovi
pravougaonika uhvate i tijelo pčele oko njih.

``maska_kandidata`` je prvi korak detekcije: pikseli koji bojom liče na varou (jedan prag ili
histereza: jezgro + širi opseg povezan sa jezgrom, #92), očišćeni morfologijom i ograničeni na
tijelo pčele. Parametri su u ``configs/klasicno.yaml`` (``boja_varoe``).
"""

from __future__ import annotations

import cv2
import numpy as np

H_NIVOA = 180       # OpenCV H: 0–179
SV_NIVOA = 256      # S i V: 0–255
KANALI = ("h", "s", "v")


def u_hsv(slika: np.ndarray) -> np.ndarray:
    """RGB uint8 → HSV uint8 (OpenCV skala), istog oblika."""
    return cv2.cvtColor(slika, cv2.COLOR_RGB2HSV)


def maska_elipse(oblik: tuple[int, int], okvir) -> np.ndarray:
    """Elipsa upisana u pravougaonik.

    Ulaz:
        oblik: (visina, širina) slike.
        okvir: (x, y, sirina, visina) u pikselima.
    Izlaz:
        bool maska oblika ``oblik``; True = piksel čiji je centar unutar elipse.
    """
    x, y, s, v = (float(a) for a in okvir)
    if s <= 0 or v <= 0:
        return np.zeros(oblik, dtype=bool)
    redovi, kolone = np.mgrid[0:oblik[0], 0:oblik[1]]
    cx, cy = x + s / 2, y + v / 2                     # centar pravougaonika
    dx = (kolone + 0.5 - cx) / (s / 2)                # +0.5: centar piksela
    dy = (redovi + 0.5 - cy) / (v / 2)
    return dx ** 2 + dy ** 2 <= 1


def maska_okvira(oblik: tuple[int, int], okviri) -> np.ndarray:
    """Unija cijelih pravougaonika (bool), npr. da se oznake isključe iz "ostatka pčele"."""
    maska = np.zeros(oblik, dtype=bool)
    for x, y, s, v in okviri:
        x, y, s, v = int(x), int(y), int(s), int(v)
        maska[max(y, 0):max(y + v, 0), max(x, 0):max(x + s, 0)] = True
    return maska


def histogrami(pikseli: np.ndarray) -> dict[str, np.ndarray]:
    """Broj piksela po vrijednosti za svaki kanal.

    Ulaz:
        pikseli: HSV, oblik (n, 3), uint8.
    Izlaz:
        {"h": 180 brojeva, "s": 256, "v": 256}.
    """
    pikseli = np.asarray(pikseli).reshape(-1, 3)
    return {
        "h": np.bincount(pikseli[:, 0], minlength=H_NIVOA)[:H_NIVOA],
        "s": np.bincount(pikseli[:, 1], minlength=SV_NIVOA),
        "v": np.bincount(pikseli[:, 2], minlength=SV_NIVOA),
    }


def rez_kruga(h: np.ndarray) -> int:
    """Gdje "presjeći" krug nijansi da nijedna grupa piksela ne bude rascijepljena.

    Krug se siječe na početku najduže praznine (nijanse kojih nema). Ako praznine nema,
    siječe se na najrjeđoj nijansi (histogram izglađen prozorom od 5 vrijednosti).

    Ulaz:
        h: nijanse 0–179.
    Izlaz:
        vrijednost ``c``: nakon ``(h - c) % 180`` sve nijanse grupe su jedna do druge.
    """
    broj = np.bincount(np.asarray(h, dtype=np.int64).ravel(), minlength=H_NIVOA)[:H_NIVOA]
    if broj.sum() == 0:
        return 0
    prazno = broj == 0
    if prazno.any():
        # najduži niz praznih nijansi na krugu: krug se "odmota" dva puta zaredom
        dupli = np.concatenate([prazno, prazno])
        najduzi, pocetak, tekuci = 0, 0, 0
        for i, p in enumerate(dupli):
            tekuci = tekuci + 1 if p else 0
            if tekuci > najduzi:
                najduzi, pocetak = tekuci, i - tekuci + 1
        najduzi = min(najduzi, H_NIVOA)
        return int((pocetak + najduzi // 2) % H_NIVOA)  # sredina praznine
    izgladjen = sum(np.roll(broj, k) for k in range(-2, 3))
    return int(np.argmin(izgladjen))


def opseg(pikseli: np.ndarray, donji: float = 5, gornji: float = 95) -> dict[str, tuple[int, int]]:
    """Opseg vrijednosti po kanalu: od ``donji`` do ``gornji`` percentila.

    Za H se percentili računaju kružno, pa opseg može preći preko nule (tada je donja
    granica veća od gornje, npr. (172, 6) znači 172–179 i 0–6).

    Ulaz:
        pikseli: HSV, oblik (n, 3).
        donji, gornji: percentili (npr. 5 i 95: odbaci se po 5% piksela sa svake strane).
    Izlaz:
        {"h": (od, do), "s": (od, do), "v": (od, do)}, granice uključene.
    """
    pikseli = np.asarray(pikseli).reshape(-1, 3).astype(np.int64)
    if len(pikseli) == 0:
        raise ValueError("Nema piksela za opseg.")
    c = rez_kruga(pikseli[:, 0])
    h = (pikseli[:, 0] - c) % H_NIVOA
    rezultat = {"h": (int((np.percentile(h, donji, method="lower") + c) % H_NIVOA),
                      int((np.percentile(h, gornji, method="higher") + c) % H_NIVOA))}
    for i, kanal in ((1, "s"), (2, "v")):
        rezultat[kanal] = (int(np.percentile(pikseli[:, i], donji, method="lower")),
                           int(np.percentile(pikseli[:, i], gornji, method="higher")))
    return rezultat


def u_opsegu_kanala(vrijednosti: np.ndarray, granice: tuple[int, int], kruzno: bool = False) -> np.ndarray:
    """Da li je svaka vrijednost unutar ``granice`` (uključene). Za H (``kruzno``) opseg može preći preko 0."""
    v = np.asarray(vrijednosti)
    od, do = granice
    if kruzno and od > do:
        return (v >= od) | (v <= do)
    return (v >= od) & (v <= do)


def u_opsegu(pikseli: np.ndarray, opseg_boje: dict) -> dict[str, np.ndarray]:
    """Za svaki piksel: da li je u opsegu po H, S, V i po sva tri ("sve").

    Ulaz:
        pikseli: HSV, oblik (n, 3).
        opseg_boje: iz ``opseg``.
    Izlaz:
        {"h", "s", "v", "sve"}: bool nizovi dužine n.
    """
    pikseli = np.asarray(pikseli).reshape(-1, 3)
    rezultat = {k: u_opsegu_kanala(pikseli[:, i], opseg_boje[k], kruzno=(k == "h"))
                for i, k in enumerate(KANALI)}
    rezultat["sve"] = rezultat["h"] & rezultat["s"] & rezultat["v"]
    return rezultat


def medijan_boje(pikseli: np.ndarray) -> tuple[int, int, int]:
    """Tipična boja grupe piksela: medijan H (kružno), S i V.

    Ulaz:
        pikseli: HSV, oblik (n, 3).
    Izlaz:
        (h, s, v).
    """
    pikseli = np.asarray(pikseli).reshape(-1, 3).astype(np.int64)
    if len(pikseli) == 0:
        raise ValueError("Nema piksela.")
    c = rez_kruga(pikseli[:, 0])
    h = (pikseli[:, 0] - c) % H_NIVOA
    return (int((np.median(h) + c) % H_NIVOA),
            int(np.median(pikseli[:, 1])),
            int(np.median(pikseli[:, 2])))


def _element(velicina: int) -> np.ndarray:
    """Eliptični strukturni element velicina × velicina (kao u maski tijela)."""
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (velicina, velicina))


def _provjeri_granice(ime: str, granice, najvise: int) -> tuple[int, int]:
    """Granice opsega kao (od, do); greška ako nisu dva cijela broja u 0..najvise."""
    od, do = (int(g) for g in granice)
    if not (0 <= od <= najvise and 0 <= do <= najvise):
        raise ValueError(f"Opseg {ime} mora biti u 0–{najvise}, a dobijeno je {list(granice)}.")
    return od, do


def prag_hsv(hsv: np.ndarray, h, s, v) -> np.ndarray:
    """HSV prag (granice uključene): uint8 maska, 255 = u opsegu. Ako je kod H ``od > do``, opseg prelazi preko 0."""
    h_od, h_do = _provjeri_granice("H", h, H_NIVOA - 1)
    s_od, s_do = _provjeri_granice("S", s, SV_NIVOA - 1)
    v_od, v_do = _provjeri_granice("V", v, SV_NIVOA - 1)
    if h_od <= h_do:
        return cv2.inRange(hsv, (h_od, s_od, v_od), (h_do, s_do, v_do))
    # nijansa prelazi preko 0: dva dijela, 0..do i od..179
    return cv2.bitwise_or(cv2.inRange(hsv, (0, s_od, v_od), (h_do, s_do, v_do)),
                          cv2.inRange(hsv, (h_od, s_od, v_od), (H_NIVOA - 1, s_do, v_do)))


def histereza(jezgro: np.ndarray, siri: np.ndarray) -> np.ndarray:
    """Dvostruki prag: pikseli jezgra + pikseli šireg opsega povezani sa jezgrom (#92).

    Iz unije jezgra i šireg opsega ostaju samo povezane komponente (8-susjedstvo) koje sadrže bar
    jedan piksel jezgra, kao kod Canny detektora ivica. Dio tijela iste boje kao rub grinje ostaje
    van maske ako ne dodiruje jezgro.

    Ulaz:
        jezgro, siri: maske istog oblika (> 0 = u opsegu).
    Izlaz:
        uint8 maska, 255 = u masci.
    """
    if jezgro.shape != siri.shape:
        raise ValueError(f"Jezgro {jezgro.shape} i širi opseg {siri.shape} nisu istog oblika.")
    unija = ((jezgro > 0) | (siri > 0)).astype(np.uint8)
    _, oznake = cv2.connectedComponents(unija, connectivity=8)
    zadrzane = np.unique(oznake[jezgro > 0])
    return np.where(np.isin(oznake, zadrzane[zadrzane > 0]), 255, 0).astype(np.uint8)


def popuni_rupe(maska: np.ndarray) -> np.ndarray:
    """Popuni rupe unutar mrlja (#92): sve što je potpuno okruženo maskom postaje dio maske.

    Npr. svijetla sredina grinje (odsjaj, najsvjetliji dio leđa) koju prag ne uhvati, a rub grinje
    je uhvaćen. Izlaz: uint8, 255 = maska.
    """
    m = (maska > 0).astype(np.uint8)
    konture, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rezultat = np.zeros_like(m)
    cv2.drawContours(rezultat, konture, -1, 255, -1)
    return rezultat


def maska_kandidata(
    slika: np.ndarray,
    tijelo: np.ndarray | None = None,
    h=(138, 173),
    s=(60, 120),
    v=(66, 198),
    otvaranje: int = 5,
    zatvaranje: int = 5,
    uslov: np.ndarray | None = None,
    siri: dict | None = None,
    rupe: bool = False,
) -> np.ndarray:
    """Pikseli koji bojom liče na varou: HSV prag → otvaranje → zatvaranje → presjek sa tijelom.

    Ulaz:
        slika: RGB, uint8, normalizovana (``normalizuj``).
        tijelo: maska tijela (``maska_tijela``), > 0 = tijelo; None = bez ograničenja.
        h, s, v: opseg (od, do), granice uključene; H 0–179, S i V 0–255.
            Ako je kod H ``od > do``, opseg prelazi preko 0 (npr. (172, 6) = 172–179 i 0–6).
        otvaranje: veličina elementa u px; uklanja raštrkane piksele (0 ili 1 = bez otvaranja).
        zatvaranje: veličina elementa u px; popunjava male rupe, npr. odsjaj na grinji (0 ili 1 = bez).
        uslov: dodatna maska (> 0 = dozvoljeno), npr. "lokalno tamnije od okoline" (#90); primijeni se
            odmah poslije HSV praga, prije morfologije. None = bez dodatnog uslova.
        siri: širi opseg za histerezu (#92), {"h", "s", "v"} kao gore; tada je (h, s, v) jezgro, a
            pikseli šireg opsega ulaze samo ako su povezani sa jezgrom (``histereza``). None = jedan prag.
        rupe: True = poslije zatvaranja popuni rupe unutar mrlja (``popuni_rupe``, #92).
    Izlaz:
        maska uint8, oblik (visina, širina): 255 kandidat za varou, 0 ostalo.
    """
    hsv = u_hsv(slika)
    maska = prag_hsv(hsv, h, s, v)
    if siri is not None:
        maska = histereza(maska, prag_hsv(hsv, siri["h"], siri["s"], siri["v"]))

    if uslov is not None:
        if uslov.shape != maska.shape:
            raise ValueError(f"Uslov {uslov.shape} nije istog oblika kao slika {maska.shape}.")
        maska[uslov == 0] = 0

    if otvaranje > 1:
        maska = cv2.morphologyEx(maska, cv2.MORPH_OPEN, _element(otvaranje))
    if zatvaranje > 1:
        maska = cv2.morphologyEx(maska, cv2.MORPH_CLOSE, _element(zatvaranje))

    if tijelo is not None:
        if tijelo.shape != maska.shape:
            raise ValueError(f"Maska tijela {tijelo.shape} nije istog oblika kao slika {maska.shape}.")
        maska[tijelo == 0] = 0  # presjek na kraju: zatvaranje ne smije "izaći" iz tijela
    if rupe:  # tek poslije presjeka: inače mrlja oko cijele pčele (npr. pozadina) "popuni" cijelo tijelo
        maska = popuni_rupe(maska)
        if tijelo is not None:
            maska[tijelo == 0] = 0
    return maska
