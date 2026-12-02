# Detekcija varoe na pčelama

[![Zaštita podataka](https://github.com/jlukaaa/digitalna-obrada-slike/actions/workflows/zastita-podataka.yml/badge.svg?branch=dev)](https://github.com/jlukaaa/digitalna-obrada-slike/actions/workflows/zastita-podataka.yml)
[![Testovi](https://github.com/jlukaaa/digitalna-obrada-slike/actions/workflows/testovi.yml/badge.svg?branch=dev)](https://github.com/jlukaaa/digitalna-obrada-slike/actions/workflows/testovi.yml)
[![Provjera koda](https://github.com/jlukaaa/digitalna-obrada-slike/actions/workflows/lint.yml/badge.svg?branch=dev)](https://github.com/jlukaaa/digitalna-obrada-slike/actions/workflows/lint.yml)

Projekat iz predmeta **Digitalna obrada slike**.

Cilj je automatski prepoznati pčele zaražene grinjom *Varroa destructor*.
Neuronska mreža za sliku jedne pčele odlučuje da li je na njoj vidljiva varoa.

## Ideja

```
Slika pčele
   │
   ▼
[1] Predobrada          ista veličina (224×224), normalizacija boja
   │
   ▼
[2] Klasifikator (CNN)  pretrenirana mreža (transfer learning),
   │                    dotrenirana na našem skupu
   ▼
[3] Rezultat            varoa / bez varoe + vjerovatnoća
```

Model se trenira i testira na skupu slika pčela (vidi [Podaci](#️-podaci)).
Kasnije se pravi **interfejs**: korisnik ubaci sliku, a ona prolazi kroz isti put
i dobija rezultat.

Trening, evaluacija i interfejs koriste istu funkciju `predvidi()` iz
`varoa.predikcija`. Zato interfejs ne zavisi od detalja treninga: dovoljno mu je
da zna gdje je istreniran model.

> Raniji pristup klasičnom obradom slike (izdvajanje pčela, praćenje kroz
> slike, ujednačavanje) sačuvan je pod tagom
> [`arhiva-klasicna-obrada`](https://github.com/jlukaaa/digitalna-obrada-slike/tree/arhiva-klasicna-obrada).

## Struktura repozitorija

✅ postoji · 🛠 u izradi

```
digitalna-obrada-slike/
├── .github/                    ✅ CI (testovi, ruff, zaštita podataka), šabloni za issue i PR
├── scripts/
│   ├── hooks/                  ✅ git hookovi (zaštita podataka, zaštita grana)
│   └── provjeri_podatke.py     ✅ provjera da u repou nema zaštićenih podataka
├── src/varoa/                  paket projekta
│   ├── konfiguracija.py        ✅ učitavanje lokalnih putanja
│   ├── podaci/                 ✅ priprema skupa (podjela train/val/test)
│   │                           🛠 Dataset, transformacije
│   ├── model/                  🛠 arhitektura mreže, snimanje i učitavanje težina
│   ├── trening.py              🛠 treniranje modela
│   ├── evaluacija.py           🛠 metrike i matrica konfuzije
│   └── predikcija.py           🛠 predvidi(slika) → rezultat
├── app/                        🛠 interfejs
├── configs/                    🛠 hiperparametri treninga (.yaml)
├── notebooks/                  ✅ eksperimenti (bez izlaza, vidi notebooks/README.md)
├── tests/                      ✅ testovi (na umjetnim slikama)
├── docs/                       ✅ dokumentacija i izvještaj
│   └── slike/                  ✅ samo vlastiti dijagrami i grafici
├── data/                       ✅ prazno u repou, dataset se drži lokalno
└── results/                    ✅ prazno u repou, dozvoljeni samo .csv sa metrikama
```

## ⚠️ Podaci

Dataset sadrži **zaštićene slike** i **ne nalazi se u ovom repozitoriju**. Ne smije
biti dodan ni direktno, ni preko Git LFS-a, ni kao prilog u issueu ili Pull Requestu.
Isto važi za istrenirane modele i predikcije na slikama.

Koristi se dataset projekta [BeeAlarmed](https://github.com/BeeAlarmed/BeeAlarmed):
7490 slika pojedinačnih pčela sa ulaza u košnicu, sa oznakama u `data.json`.

| Klasa | Slika | Iz oznaka |
|---|---|---|
| `varoa` | 1266 | `varroa = true` |
| `bez_varoe` | 5274 | zdrave, sa polenom, hlade košnicu |
| *izbačeno* | 950 | ose (`wasps = true`) |

Podjela 70 / 15 / 15 (train / val / test), stratifikovano po klasi.

Detaljan opis: [`docs/dataset.md`](docs/dataset.md). Gdje se dataset nabavlja:
[`data/README.md`](data/README.md).

## Jednokratno podešavanje

Potrebno: **Python 3.10+**, Git, Git LFS. Preporuka: VS Code sa ekstenzijama *Python* i *Jupyter*.

```bash
git clone git@github.com:jlukaaa/digitalna-obrada-slike.git
cd digitalna-obrada-slike
git lfs install
git config core.hooksPath scripts/hooks

python -m venv .venv
source .venv/Scripts/activate      # Windows (Git Bash); Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
nbstripout --install
```

**PyTorch** se instalira posebno, jer komanda zavisi od računara:

```bash
# bez NVIDIA grafičke karte
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Sa NVIDIA karticom tačnu komandu daje [pytorch.org](https://pytorch.org/get-started/locally/).

- Hookovi blokiraju commit slika, modela (`.pt`, `.pth`...), nizova (`.npy`, `.pkl`...)
  i fajlova iz `data/`, notebooka sa slikama u izlazima, kao i direktan push na `main` i `dev`.
- `nbstripout` briše izlaze notebooka pri commitu. To je **obavezno**, jer notebook
  čuva prikazane slike pčela unutar `.ipynb` fajla.
- Okruženje se aktivira u svakom novom terminalu: `source .venv/Scripts/activate`.

## Lokalna konfiguracija

Putanje do dataseta i modela su različite na svakom računaru, pa se drže u lokalnom
fajlu koji ne ide u git.

1. Kopiraj `config_primjer.yaml` u `config_lokalno.yaml` (oba u korijenu repoa)
2. Upiši svoje putanje. Dataset, modeli i rezultati moraju biti **van repozitorija**.

U kodu i u notebookima:

```python
from varoa.konfiguracija import ucitaj_konfiguraciju

cfg = ucitaj_konfiguraciju()
modeli = cfg["putanje"]["modeli"]
```

`ucitaj_konfiguraciju` javlja grešku ako fajl ili folder sa originalnim datasetom ne postoji,
pravi izlazne foldere ako ih nema i upozorava ako je izlaz unutar repoa.

## Pokretanje

### Priprema skupa (jednom)

Iz originalnog dataseta (`putanje.izvor`) pravi `train/val/test` u `putanje.dataset`:

```bash
python -m varoa.podaci.priprema              # nova podjela: --prepisi, drugi seed: --seed 7
```

Ispiše broj slika po dijelu i klasi. Isti `seed` daje istu podjelu na svakom računaru.

### Trening, evaluacija, predikcija

🛠 *U izradi.* Planirane komande:

```bash
# trening (hiperparametri u configs/trening.yaml)
python -m varoa.trening --config configs/trening.yaml

# evaluacija na test skupu, metrike u results/*.csv
python -m varoa.evaluacija --model "<putanja do modela>"

# predikcija za jednu sliku
python -m varoa.predikcija "<slika.jpg>"
```

## Testovi i provjera koda

Isto što radi CI na svakom Pull Requestu:

```bash
pytest
ruff check .
python scripts/provjeri_podatke.py
```

## Kako radimo

Pravila rada (grane, commitovi, Pull Requestovi, tabla): [CONTRIBUTING.md](CONTRIBUTING.md).

Napredak se prati na [Projects tabli](https://github.com/users/jlukaaa/projects) po fazama:

| # | Faza (milestone) | Release |
|---|---|---|
| 1 | Priprema projekta i analiza podataka | `v0.1` ✅ |
| 2 | Priprema skupova za učenje | `v0.2` |
| 3 | Klasifikator (CNN) | `v0.3` |
| 4 | Evaluacija i analiza | `v0.4` |
| 5 | Interfejs | `v0.5` |
| 6 | Izvještaj i prezentacija | `v1.0` |

Opis svake faze (zadatak, rezultat, kada je gotova) je u opisu milestonea na GitHubu.
