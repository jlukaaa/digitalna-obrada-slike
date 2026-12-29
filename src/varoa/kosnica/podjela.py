"""Zajednička podjela naših pčela za #117 (doučavanje CNN-a) i #114 (klasična obrada iz košnice).

    python -m varoa.kosnica.podjela

Tabela sa imenima izreza ostaje LOKALNO (putanje.rezultati/117_kosnica/podjela_kosnica.csv);
u results/ ide samo broj pčela po dijelu.
"""

import pandas as pd

from varoa.kosnica.provjera import bez_kopija, ocisti_ocjene

TEST_KOSNICA = "Kosnica 6"                                        # cijela druga košnica = test
VAL = {"kosnica": "Kosnica 1 01-08-2026", "od": "09:20", "do": "09:50"}
NEGATIVNI = {"train": 300, "val": 100, "test": 200}               # nasumični "nema varoe" po dijelu
KOLONE = ["izrez", "original", "kosnica", "folder", "dan", "vrijeme", "okvir", "p_cnn", "skor_klasicno"]


def dio(kosnica: str, vrijeme: str, test_kosnica: str = TEST_KOSNICA, val: dict = VAL) -> str:
    """'test' za test košnicu, 'val' za vremenski prozor u val košnici, inače 'train'."""
    if kosnica.startswith(test_kosnica):
        return "test"
    if kosnica == val["kosnica"] and val["od"] <= vrijeme < val["do"]:         # "HH:MM" se poredi kao tekst
        return "val"
    return "train"


def napravi_podjelu(pcele: pd.DataFrame, ocjene: pd.DataFrame, negativni: dict = NEGATIVNI,
                    seed: int = 0) -> pd.DataFrame:
    """Pozitivni i teški negativni iz ručnog pregleda (#105) + nasumični 'nema varoe' po dijelu."""
    pcele = bez_kopija(pcele)
    o = ocisti_ocjene(ocjene)
    o = o[o.ocjena.isin(["da", "ne"])]                                      # bez 'nesigurno' i loših slika
    pregled = o[["izrez", "ocjena"]].merge(pcele[KOLONE], on="izrez")
    pregled["oznaka"] = (pregled["ocjena"] == "da").astype(int)                           # 1 = varoa, 0 = bez varoe
    pregled["izvor"] = "pregled"

    ostale = pcele[(pcele.odluka == "nema varoe") & ~pcele.izrez.isin(pregled.izrez)].copy()
    ostale["dio"] = [dio(k, v) for k, v in zip(ostale.kosnica, ostale.vrijeme)]
    nasumicni = pd.concat([
        ostale[ostale.dio == d].sample(min(n, int((ostale.dio == d).sum())), random_state=seed)
        for d, n in negativni.items()
    ])
    nasumicni["oznaka"], nasumicni["izvor"] = 0, "nasumicno"

    p = pd.concat([pregled.drop(columns="ocjena"), nasumicni], ignore_index=True)
    p["dio"] = [dio(k, v) for k, v in zip(p.kosnica, p.vrijeme)]
    return p[KOLONE + ["dio", "oznaka", "izvor"]]


def sazetak_podjele(p: pd.DataFrame) -> pd.DataFrame:
    """Broj pčela po dijelu: pozitivni, teški negativni (pregled), nasumični negativni – samo brojevi."""
    t = pd.DataFrame({
        "varoa": p[p.oznaka == 1].groupby("dio").size(),
        "bez_varoe_pregled": p[(p.oznaka == 0) & (p.izvor == "pregled")].groupby("dio").size(),
        "bez_varoe_nasumicno": p[(p.oznaka == 0) & (p.izvor == "nasumicno")].groupby("dio").size(),
    }).reindex(["train", "val", "test"]).fillna(0).astype(int)
    t["ukupno"] = t.sum(axis=1)
    return t.reset_index().rename(columns={"index": "dio"})


def main():
    from varoa.konfiguracija import ucitaj_konfiguraciju

    rezultati = ucitaj_konfiguraciju()["putanje"]["rezultati"]
    ulaz, izlaz = rezultati / "105_kosnica", rezultati / "117_kosnica"
    izlaz.mkdir(parents=True, exist_ok=True)
    pcele = pd.read_csv(ulaz / "pcele.csv", encoding="utf-8-sig")
    ocjene = pd.read_csv(ulaz / "pregled_cnn" / "ocjene.csv", encoding="utf-8-sig")

    p = napravi_podjelu(pcele, ocjene)
    p.to_csv(izlaz / "podjela_kosnica.csv", index=False, encoding="utf-8-sig")
    s = sazetak_podjele(p)
    s.to_csv("results/kosnica_podjela_117.csv", index=False)
    print(s.to_string(index=False))
    print(f"lokalno: {izlaz / 'podjela_kosnica.csv'}")


if __name__ == "__main__":
    main()
