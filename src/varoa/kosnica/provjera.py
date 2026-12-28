"""Provjera lanca na slikama iz košnice (#105): sažetak odluka i ručnih ocjena – samo brojevi, bez imena slika."""

import pandas as pd

from varoa.podaci.provjera_oznaka import wilson

KOPIJE = "FajloviSaZelenimZutim"           # kopije slika iz Slike6/Slike7 (markirane pčele)
RAZLOZI = ["spojene", "rub", "premala", "izduzena", "mutna"]
ODLUKE = ["nema varoe", "provjeri ručno", "varoa"]
OCJENE = {"da": "da", "ne": "ne", "nesigurno": "nesigurno", "nesiguran": "nesigurno", "ne valja slika": "losa"}


def bez_kopija(tabela: pd.DataFrame) -> pd.DataFrame:
    return tabela[tabela.folder != KOPIJE]

def sazetak_odluka(slike: pd.DataFrame, pcele: pd.DataFrame) -> pd.DataFrame:
    """Po košnici i ukupno: broj slika, pčele po odluci i odbačene mrlje po razlogu."""
    slike, pcele = bez_kopija(slike), bez_kopija(pcele)
    po_slikama = slike.groupby("kosnica").agg(slike=("original", "size"), **{r: (r, "sum") for r in RAZLOZI})
    po_odluci = pd.crosstab(pcele.kosnica, pcele.odluka).reindex(columns=ODLUKE, fill_value=0)
    t = po_slikama.join(po_odluci).fillna(0)
    t.insert(1, "pcele", t[ODLUKE].sum(axis=1))
    t.loc["ukupno"] = t.sum()                    # zbir svih kolona
    return t.astype(int).reset_index().rename(columns={"index": "kosnica"})


def ocisti_ocjene(ocjene: pd.DataFrame) -> pd.DataFrame:
    """Ocjena 'da' / 'ne' / 'nesigurno' / 'losa' iz ručno popunjene kolone; bez kopija iz KOPIJE."""
    o = ocjene[~ocjene.izrez.str.contains(KOPIJE)].copy()
    o["ocjena"] = o.grinja.str.strip().str.lower().map(OCJENE)
    if o.ocjena.isna().any():
        raise ValueError(f"nepoznate ocjene: {sorted(set(o.grinja[o.ocjena.isna()]))}")
    return o


def red_ocjena(grupa: str, o: pd.DataFrame) -> dict:
    broj = o.ocjena.value_counts()
    da, ne = int(broj.get("da", 0)), int(broj.get("ne", 0))
    od, do = wilson(da, da + ne)                              # k = pogođene, n = svi jasni odgovori
    return {"grupa": grupa, "pcele": len(o), "da": da, "ne": ne, "nesigurno": int(broj.get("nesigurno", 0)),
            "losa": int(broj.get("losa", 0)), "preciznost": round(da / (da + ne), 3) if da + ne else None,
            "wilson_od": round(od, 3), "wilson_do": round(do, 3)}


def sazetak_ocjena(ocjene: pd.DataFrame, prag_cnn: float, prag_sigurnog: float = 0.95) -> pd.DataFrame:
    """Preciznost po grupama: da / (da + ne); 'nesigurno' i loše slike se ne računaju."""
    o = ocisti_ocjene(ocjene)
    grupe = {
        "obje grane varoa": o.odluka == "varoa",
        "CNN da, klasicna ne": o.odluka == "provjeri ručno",
        f"p_cnn >= {prag_sigurnog}": o.p_cnn >= prag_sigurnog,
        f"p_cnn {prag_cnn:.2f}-{prag_sigurnog}": (o.p_cnn >= prag_cnn) & (o.p_cnn < prag_sigurnog),
        "sve sa p_cnn >= prag": o.p_cnn >= prag_cnn,
    }
    return pd.DataFrame([red_ocjena(g, o[maska]) for g, maska in grupe.items()])
