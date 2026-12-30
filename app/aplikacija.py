"""Interfejs (#103): ubaci sliku → pčele sa odlukom. Pokretanje: python app/aplikacija.py

Radi lokalno: server je na 127.0.0.1, bez javnog linka, pa slike ne napuštaju računar.
"""

import cv2
import gradio as gr
import numpy as np
import pandas as pd

from varoa.interfejs import analiziraj_sliku
from varoa.predikcija import ucitaj_modele
from varoa.prikaz import prikazi, prikazi_kosnicu

BOJE = {"varoa": (220, 40, 40), "provjeri ručno": (255, 165, 0), "nema varoe": (40, 180, 70)}
SIVA = (150, 150, 150)                         # odbačene pčele
NACINI = {
    "Slika košnice (više pčela)": "kosnica",
    "Fotografija jedne pčele (bilo koja pozadina)": "fotografija",
    "BeeAlarmed izrez (zelena pozadina, 150 × 300)": "beealarmed",
}

MODELI = ucitaj_modele()                       # jednom, pri pokretanju


def u_rgb(slika: np.ndarray) -> np.ndarray:
    """Gradio daje PNG sa providnošću kao 4 kanala, a crno-bijelu kao 2D – modeli traže RGB."""
    if slika.ndim == 2:
        return np.stack([slika] * 3, axis=-1)
    return slika[..., :3]


def oznaci(slika, pcele):
    """Okviri na originalnoj slici: boja po odluci, odbačene sivo; broj pčele uz okvir."""
    prikaz = slika.copy()
    debljina = max(2, slika.shape[1] // 400)
    for i, pc in enumerate(pcele, 1):
        x, y, w, h = pc.izrez.okvir
        boja = BOJE[pc.analiza.odluka] if pc.analiza else SIVA
        cv2.rectangle(prikaz, (x, y), (x + w, y + h), boja, debljina)
        cv2.putText(prikaz, str(i), (x, max(0, y - 3 * debljina)), cv2.FONT_HERSHEY_SIMPLEX,
                    debljina / 2, boja, debljina)
    return prikaz


def opis(i, a, kosnica):
    if kosnica:                                # klasična grana ne odlučuje na slikama iz košnice (#114)
        return f"{i}: {a.odluka} · CNN {a.p_cnn:.2f}"
    return f"{i}: {a.odluka} · CNN {a.p_cnn:.2f} · klasična {a.skor_klasicno:.2f}"


def prikaz_pcele(pc, slika, kosnica):
    """Slika sa kandidatima i objašnjenje za jednu analiziranu pčelu (#104)."""
    if kosnica:
        return prikazi_kosnicu(pc, MODELI.meta["prag"])
    return prikazi(pc.prevod.slika if pc.prevod else slika, pc.analiza, MODELI)


KOLONE = ["pčela", "rezultat", "p_cnn", "skor klasične", "pogodna", "objašnjenje"]


def tabela(pcele, objasnjenja, kosnica):
    redovi = []
    for i, pc in enumerate(pcele, 1):
        a = pc.analiza
        redovi.append({
            "pčela": i,
            "rezultat": a.odluka if a else f"odbačena: {pc.razlog}",
            "p_cnn": round(a.p_cnn, 3) if a else None,
            "skor klasične": round(a.skor_klasicno, 3) if a and not kosnica else None,
            "pogodna": a.pogodna if a else None,
            "objašnjenje": objasnjenja.get(i, ""),
        })
    return pd.DataFrame(redovi, columns=KOLONE)


def analiziraj(slika, nacin_tekst, siguran_cnn):
    if slika is None:
        raise gr.Error("Prvo ubaci sliku.")
    slika = u_rgb(slika)
    nacin = NACINI[nacin_tekst]
    try:
        pcele = analiziraj_sliku(slika, MODELI, nacin=nacin, siguran_cnn=siguran_cnn)
    except ValueError as e:                    # npr. na fotografiji nije nađena pčela
        raise gr.Error(str(e)) from e
    svih = len(pcele)
    pcele = [pc for pc in pcele if pc.analiza or pc.izrez.pov_rel >= 0.5]     # bez sitnih ostataka (letvice, traka)
    analizirane = [(i, pc) for i, pc in enumerate(pcele, 1) if pc.analiza]
    kosnica = nacin == "kosnica"
    prikazi_ = {i: prikaz_pcele(pc, slika, kosnica) for i, pc in analizirane}
    galerija = [(prikazi_[i].slika, opis(i, pc.analiza, kosnica)) for i, pc in analizirane]
    objasnjenja = {i: p.tekst.replace("\n", " ") for i, p in prikazi_.items()}
    n = {o: sum(pc.analiza.odluka == o for _, pc in analizirane) for o in BOJE}
    sazetak = (f"**{len(analizirane)}** analiziranih pčela – varoa: {n['varoa']}, "
               f"provjeri ručno: {n['provjeri ručno']}, nema varoe: {n['nema varoe']}; "
               f"odbačeno: {len(pcele) - len(analizirane)} (+ {svih - len(pcele)} sitnih ostataka)")
    oznacena = slika if nacin == "beealarmed" else oznaci(slika, pcele)
    if kosnica:
        sazetak += ("  \nNa slikama iz košnice sistem ne kaže \"varoa\" sam (#114): CNN ≥ prag → provjeri "
                    "ručno. Ljubičasti krug = mjesto koje nova klasična grana smatra sličnim grinji (pomoć, "
                    "nije odluka).")
    return oznacena, galerija, tabela(pcele, objasnjenja, kosnica), sazetak


with gr.Blocks(title="Detekcija varoe") as aplikacija:
    gr.Markdown("# Detekcija varoe na pčelama\n"
                "Ubaci sliku ulaza u košnicu, fotografiju jedne pčele ili BeeAlarmed izrez.")
    with gr.Row():
        with gr.Column():
            ulaz = gr.Image(type="numpy", label="Slika")
            nacin = gr.Radio(list(NACINI), value=list(NACINI)[0], label="Šta je na slici?")
            siguran = gr.Checkbox(label='"Siguran CNN": p_cnn ≥ 0,95 je varoa i kad klasična grana kaže ne '
                                        '(ne koristi se za sliku košnice)')
            dugme = gr.Button("Analiziraj", variant="primary")
        with gr.Column():
            sazetak = gr.Markdown()
            oznacena = gr.Image(label="Zeleno: nema · narandžasto: provjeri · crveno: varoa · sivo: odbačena")
    galerija = gr.Gallery(label="Analizirane pčele: kandidati klasične grane (žuto < 0,5 · narandžasto · "
                                "crveno ≥ prag) ili, za košnicu, ljubičasto = mjesto slično grinji",
                          columns=6, height=420,
                          object_fit="contain", allow_preview=False, preview=False)
    tab = gr.Dataframe(label="Sve pčele")
    dugme.click(analiziraj, inputs=[ulaz, nacin, siguran], outputs=[oznacena, galerija, tab, sazetak])

if __name__ == "__main__":
    aplikacija.launch(server_name="127.0.0.1", share=False, inbrowser=True)
