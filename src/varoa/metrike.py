"""Metrike za klasu varoa: preciznost, odziv, F0.5.

Iste za sve metode (CNN, klasična grana, fuzija), da poređenje bude pošteno.
"""

from __future__ import annotations


def metrike(oznake, vjerovatnoce, prag: float = 0.5) -> dict:
    """Matrica konfuzije i metrike za klasu varoa (oznaka 1) pri zadanom pragu.

    Ulaz:
        oznake: prave oznake, 0 = bez_varoe, 1 = varoa.
        vjerovatnoce: vjerovatnoća za varou (0–1), za svaku sliku.
        prag: "varoa" ako je vjerovatnoća >= prag.
    Izlaz:
        rječnik: prag, tp, fp, fn, tn, preciznost, odziv, f05.
    """
    predikcije = [1 if p >= prag else 0 for p in vjerovatnoce]
    parovi = list(zip(oznake, predikcije))

    tp = sum(1 for o, p in parovi if o == 1 and p == 1)
    fp = sum(1 for o, p in parovi if o == 0 and p == 1)
    fn = sum(1 for o, p in parovi if o == 1 and p == 0)
    tn = sum(1 for o, p in parovi if o == 0 and p == 0)

    preciznost = tp / (tp + fp) if tp + fp > 0 else 0.0
    odziv = tp / (tp + fn) if tp + fn > 0 else 0.0
    f05 = 1.25 * preciznost * odziv / (0.25 * preciznost + odziv) if preciznost + odziv > 0 else 0.0

    return {
        "prag": prag,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "preciznost": preciznost, "odziv": odziv, "f05": f05,
    }

def izaberi_prag(oznake, vjerovatnoce, min_preciznost: float = 0.95) -> dict | None:
    """Prag sa najvećim odzivom uz preciznost >= min_preciznost.

    Kad više pragova daje isti najveći odziv, uzima se najviši (veća rezerva protiv lažnih uzbuna).

    Ulaz:
        oznake: prave oznake (0/1).
        vjerovatnoce: vjerovatnoća za varou za svaku sliku.
        min_preciznost: tražena preciznost (kod nas 0,95).
    Izlaz:
        rječnik iz metrike() za izabrani prag, ili None ako nijedan prag ne postiže uslov.
    """
    najbolji = None
    for prag in sorted(set(vjerovatnoce)):              # svaka vjerovatnoća je mogući prag
        m = metrike(oznake, vjerovatnoce, prag)
        if m["preciznost"] >= min_preciznost:
            if najbolji is None or m["odziv"] >= najbolji["odziv"]:
                najbolji = m
    return najbolji
