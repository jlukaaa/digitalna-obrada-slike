# Detekcija varoe na pčelama

[![Zaštita podataka](https://github.com/jlukaaa/digitalna-obrada-slike/actions/workflows/zastita-podataka.yml/badge.svg?branch=dev)](https://github.com/jlukaaa/digitalna-obrada-slike/actions/workflows/zastita-podataka.yml)
[![Testovi](https://github.com/jlukaaa/digitalna-obrada-slike/actions/workflows/testovi.yml/badge.svg?branch=dev)](https://github.com/jlukaaa/digitalna-obrada-slike/actions/workflows/testovi.yml)
[![Provjera koda](https://github.com/jlukaaa/digitalna-obrada-slike/actions/workflows/lint.yml/badge.svg?branch=dev)](https://github.com/jlukaaa/digitalna-obrada-slike/actions/workflows/lint.yml)

Projekat iz predmeta **Digitalna obrada slike**.

Cilj je automatski prepoznati pčele zaražene grinjom *Varroa destructor*, uz što manje
lažnih uzbuna. Glavna metoda je **klasična obrada slike** (boja i oblik grinje), a
neuronska mreža služi kao poređenje i kao dio konačne odluke.

## Ideja

![Metoda](docs/slike/metoda.svg)

Slika pčele prolazi kroz dvije grane:

- **Klasična obrada slike (glavna metoda):** normalizacija osvjetljenja i boje → maska tijela
  pčele → kandidati za varou po boji (mapa boje iz omjera histograma grinje i tijela, morfologija)
  → osobine kandidata (površina, okruglost, konveksnost, boja…) → skor mrlje 0–1 (#92).
- **Neuronska mreža (poređenje):** pretrenirani ResNet18, dotreniran na našem skupu, daje
  vjerovatnoću varoe za cijelu pčelu.

**Fuzija** spaja osobine boje i oblika sa vjerovatnoćom iz mreže u konačnu odluku. Klasična
grana uz to pokazuje *gdje* je varoa na slici.

**Kriterij uspjeha:** što manje lažnih uzbuna. Pragovi se biraju na val dijelu tako da
preciznost za klasu varoa bude bar 95%, uz što veći recall. Za sve tri varijante (samo boja i
oblik, samo CNN, fuzija) prijavljuju se precision, recall i F0.5. Detalji su u
[`docs/metoda.md`](docs/metoda.md).

**Rezultati na test dijelu** (pokrenut jednom, pragovi izabrani na val dijelu, #107):

| Varijanta | Preciznost | Odziv | Lažne uzbune | Provjeri ručno |
|---|---|---|---|---|
| samo klasično (boja i oblik) | 1,000 | 0,544 | 0 | – |
| samo CNN | 0,994 | 0,984 | 1 | – |
| fuzija B | 0,993 | 0,791 | 1 | 51 od 979 |
| fuzija B + CNN ≥ 0,95 | 0,994 | 0,978 | 1 | 17 od 979 |

Kod fuzije se "provjeri ručno" računa kao "nema varoe". Jedina lažna uzbuna je najvjerovatnije
greška u oznaci (vidi `docs/metoda.md`, sekcija 11).

**Interfejs** (`python app/aplikacija.py`, #103) iz slike ulaza u košnicu izdvoji pčele, prevede ih u
BeeAlarmed format i za svaku da odluku fuzije. Cijeli tok je u `varoa.interfejs.analiziraj_sliku`, pa
interfejs ne zavisi od detalja treninga.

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
│   ├── podaci/                 ✅ priprema skupa, učitavanje, transformacije
│   ├── klasicno/               ✅ normalizacija, maska tijela, maska kandidata po boji, oblik kandidata, skor mrlje
│   ├── kosnica/                ✅ slike iz košnice: mjerenje razlika (#99), izdvajanje pčela (#100),
│   │                              prevođenje u BeeAlarmed format (#101), nova klasična grana i
│   │                              poređenje odluka (#114)
│   ├── model/                  ✅ ResNet18 (transfer learning), snimanje i učitavanje, Grad-CAM
│   ├── metrike.py              ✅ preciznost, odziv, F0.5 – iste za sve metode
│   ├── trening.py              ✅ treniranje (najbolji model po val F0.5)
│   ├── evaluacija.py           ✅ izbor praga na val dijelu, metrike na val i test
│   ├── fuzija.py               ✅ tri odgovora: varoa / nema varoe / provjeri ručno
│   ├── interfejs.py            ✅ cijeli tok za jednu sliku: izdvajanje → prevođenje → analiza (#103)
│   ├── predikcija.py           ✅ predvidi (CNN); analiziraj_pcelu → odluka fuzije za jednu pčelu (#102)
│   └── prikaz.py               ✅ kandidati na slici pčele i objašnjenje odluke za interfejs (#104)
├── app/                        ✅ interfejs (Gradio): python app/aplikacija.py
├── configs/                    ✅ trening.yaml, klasicno.yaml, kosnica.yaml, prevodjenje.yaml, fuzija.yaml,
│                                  kosnica_klasicno.yaml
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
| `bez_varoe` | 5264 | zdrave, sa polenom, hlade košnicu |
| *izbačeno* | 950 | ose (`wasps = true`) |
| *izbačeno* | 10 | tijelo < 20% slike (pčela nije snimljena odozgo) |

Podjela 70 / 15 / 15 (train / val / test), stratifikovano po klasi i po grupama skoro istih slika.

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

Treba i zamrznut spisak slika iz #51 (`<putanje.rezultati>/51_boja_varoe/fiksno_train_76.csv`,
61 slika sa kojima je napravljena podjela; dobija se privatno, ne preko gita): te slike moraju u train.
Priprema namjerno **ne** čita `oznake_lokalno.csv`, jer se u njega dopisuju nove oznake, a podjela se
ne smije mijenjati (#94). Bez spiska priprema stane; `--bez-51` pravi podjelu bez njega, ali to nije
zajednička podjela.

Ispiše broj slika po dijelu i klasi i **otisak podjele**. Isti `seed` i isti zamrznut spisak daju
istu podjelu na svakom računaru, a isti otisak to potvrđuje.

### Trening

```bash
python -m varoa.trening                      # postavke u configs/trening.yaml
```

ResNet18 (transfer learning), 20 epoha; na RTX 5060 oko 10 minuta. Poslije svake epohe
provjera na val dijelu; snima se model sa najboljim val F0.5 u `putanje.modeli`, a tok
treninga (gubitak, preciznost, odziv, F0.5 po epohama) u `results/trening_<datum>.csv`.

### Evaluacija i predikcija

```bash
# izbor praga na val dijelu (preciznost za varou >= 95 %) i metrike na val
python -m varoa.evaluacija --model <putanja do .pt>

# test dio – SAMO JEDNOM, na kraju, sa konačnim modelom
python -m varoa.evaluacija --model <putanja do .pt> --test

# klasifikacija pojedinačnih slika (prag se čita iz modela)
python -m varoa.predikcija --model <putanja do .pt> slika1.png slika2.png
```

Evaluacija upisuje izabrani prag u metapodatke modela (isti `.pt` fajl; težine se ne
mijenjaju), a rezultate zapisuje u `results/cnn_metrike_val.csv` (odnosno `cnn_metrike_test.csv`).

### Klasična grana

```bash
python -m varoa.klasicno.evaluacija --dio val        # skor slike 0–1 iz naučenog modela i metrike
python -m varoa.klasicno.evaluacija --dio test       # test dio – SAMO JEDNOM
```

Model (mapa boje iz omjera histograma, skor mrlje i prag) je u `putanje.modeli/klasicno_model.json`,
van repoa kao CNN modeli; pravi ga `notebooks/92_poboljsanje_klasicne_grane.ipynb` iz lokalnih
oznaka (#51). Skor po slici ide u `putanje.rezultati/66_klasicno/skor_<dio>.csv` (ulaz za fuziju),
a metrike na val i test dijelu u `results/klasicno_metrike.csv` (`notebooks/66_klasicna_grana.ipynb`).
`--metoda pravila` daje prvobitnu metodu (opseg boje i pravila oblika iz `configs/klasicno.yaml`).

### Fuzija

```bash
python -m varoa.fuzija --model <putanja do .pt>               # val dio
python -m varoa.fuzija --model <putanja do .pt> --dio test    # test dio – SAMO JEDNOM
```

Spaja CNN vjerovatnoću i skor klasične grane po slici i daje tri odgovora: varoa (obje grane kažu da),
nema varoe (obje kažu ne) i provjeri ručno (ne slažu se). Pragovi su izabrani na val dijelu i stoje kao
konstante u `fuzija.py` (`PRAG_KLASICNO`, `PRAG_SIGURNOG_CNN`); prag CNN-a se čita iz modela.

Tabela po slici ide u `putanje.rezultati/60_fuzija/fuzija_<dio>.csv` (van repoa, ima imena slika), a
brojevi za varijante B i B + CNN ≥ 0,95 u `results/fuzija_varijante_<dio>.csv`. Analiza i pregled slika
za ručnu provjeru su u `notebooks/60_fuzija.ipynb` (čita `fuzija_val.csv`, pa prvo treba pokrenuti komandu
za val); opis u `docs/metoda.md`, sekcije 10 i 11.

### Slike iz košnice (#99)

```bash
python -m varoa.kosnica.klikovi                  # mjerenje pčela sa slika iz košnice (4 klika po pčeli)
python -m varoa.kosnica.klikovi --beealarmed     # 20 BeeAlarmed slika, provjera automatskih mjera
python -m varoa.kosnica.klikovi --pregled        # slike sa ucrtanim izmjerenim pčelama
```

Folder sa slikama uzorka i `kosnica_uzorak.csv` se upisuje u `config_lokalno.yaml` kao `putanje.kosnica`.
Klikovi i tabele sa imenima idu u `putanje.rezultati/99_kosnica/` (van repoa); poređenje sa BeeAlarmed i
ciljni format izreza su u `notebooks/99_kosnica_razlike.ipynb` i `docs/metoda.md`, sekcija 12.

### Izdvajanje pčela iz slike košnice

```python
from varoa.kosnica.izdvajanje import izdvoji_pcele

izrezi = izdvoji_pcele(slika)                    # RGB uint8; postavke iz configs/kosnica.yaml
dobre = [iz for iz in izrezi if iz.razlog is None]
```

Svaki izrez ima sliku, masku tijela, okvir i ugao; odbačeni imaju `razlog` (rub, premala, izduzena,
spojene, mutna). Postupak i rezultat na zajedničkom uzorku: `docs/metoda.md`, sekcija 13;
`notebooks/100_izdvajanje_pcela.ipynb`.

### Prevođenje izreza u BeeAlarmed format (#101)

```python
from varoa.kosnica.izdvajanje import izdvoji_pcele
from varoa.kosnica.prevodjenje import okvir_u_original, u_beealarmed

for iz in izdvoji_pcele(slika):
    if iz.razlog is None:
        p = u_beealarmed(iz)                     # postavke iz configs/prevodjenje.yaml
        # p.slika: 150 × 300 RGB → analiziraj_pcelu (#102); p.matrica: original → p.slika
        uglovi = okvir_u_original((0, 0, 150, 300), p.matrica)   # gdje je izrez na slici košnice
```

Pčela se rotira uspravno, umanji na dužinu tijela 210 px i stavi na BeeAlarmed zelenu pozadinu (drugi krug
mjerenja ispravi ugao i dužinu). Balans i ispravka boje su opcije, isključene po mjerenju. Postupak, povratni
test i zašto boja ostaje neispravljena: `docs/metoda.md`, sekcija 15; `notebooks/101_prevodjenje_izreza.ipynb`.

### Analiza jedne pčele (#102)

```python
import numpy as np
from PIL import Image

from varoa.predikcija import analiziraj_pcelu, ucitaj_modele

modeli = ucitaj_modele()                                    # jednom: CNN, klasična grana, configs/fuzija.yaml
slika = np.asarray(Image.open("pcela.png").convert("RGB"))  # 150 × 300, BeeAlarmed format
a = analiziraj_pcelu(slika, modeli)
print(a.odluka, a.p_cnn, a.skor_klasicno, a.pogodna)
```

Imena modela su u `configs/fuzija.yaml` (sami modeli su u `putanje.modeli`). Na val slikama daje iste
odluke kao `python -m varoa.fuzija` (`notebooks/102_analiza_pcele.ipynb`); opis u `docs/metoda.md`, sekcija 14.

### Interfejs (#103)

```bash
python app/aplikacija.py
```

Otvara se u browseru na `http://127.0.0.1:7860`. Server radi samo lokalno (bez javnog linka), pa slike ne
napuštaju računar. Modeli se čitaju iz `putanje.modeli` (imena u `configs/fuzija.yaml`).

**Šta je na slici?** – tri načina:

- **Slika košnice (više pčela):** izdvajanje (#100) → prevođenje (#101) → analiza; odluka po #114: CNN ≥ prag →
  provjeri ručno, inače nema varoe (bez automatskog "varoa"). Okviri na slici (zeleno: nema varoe, narandžasto:
  provjeri ručno, sivo: odbačena uz razlog), galerija prevedenih pčela, tabela sa objašnjenjem. Na pčelama za
  ručnu provjeru ljubičasti krug = mjesto koje nova klasična grana smatra sličnim grinji (pomoć, nije odluka).
- **Fotografija jedne pčele (bilo koja pozadina):** pčela je najveći objekat koji se po boji razlikuje od rubova
  slike; dužina i ugao se mjere iz njene maske, pa ide kroz isto prevođenje (#101).
- **BeeAlarmed izrez (zelena pozadina, 150 × 300):** bez izdvajanja i prevođenja.

Za fotografiju i BeeAlarmed izrez odluka je fuzija (#60), a galerija crta kandidate klasične grane bojom po
skoru (žuto < 0,5, narandžasto, crveno ≥ 0,93) uz objašnjenje odluke (#104, `varoa.prikaz`, sekcija 20).

**"Siguran CNN"** (p_cnn ≥ 0,95 → varoa i kad klasična grana kaže ne): podrazumijevano isključen (na našim
slikama preciznost 0,14, #105); za sliku košnice se ne koristi.

Isti tok bez interfejsa, npr. za mnogo slika:

```python
from varoa.interfejs import analiziraj_sliku
from varoa.predikcija import ucitaj_modele

pcele = analiziraj_sliku(slika, ucitaj_modele(), nacin="kosnica")   # ili "fotografija", "beealarmed"
```

### Klasična grana za slike iz košnice (#114)

```bash
python -m varoa.kosnica.oznacavanje provjera     # ručna provjera nasumičnih pčela iz podjele (#117), naslijepo
python -m varoa.kosnica.oznacavanje grinje       # krug oko svake train grinje (za mjerenje osobina)
python -m varoa.kosnica.verzije                  # poređenje odluka na provjerenim pčelama i na svim pčelama
python -m varoa.kosnica.verzije --test           # test (Košnica 6) – SAMO JEDNOM, poslije izbora
```

Folder sa svim slikama iz košnice se upisuje u `config_lokalno.yaml` kao `putanje.kosnica_sve`; oznake i
tabele sa imenima idu u `putanje.rezultati/114_kosnica/`. Nova grana (`varoa.kosnica.klasicno.procijeni`)
radi na prevedenoj pčeli sa relativnom bojom prema tijelu; postavke i varijante su u
`configs/kosnica_klasicno.yaml`.

**Odluka na slikama iz košnice:** CNN ≥ prag → provjeri ručno, inače nema varoe
(`varoa.kosnica.klasicno.odluka_kosnica`). Nova grana na drugoj košnici nije potvrdila nijednu grinju, pa ne
odlučuje – služi samo kao pomoć pri pregledu (krug u aplikaciji, #104). Opis u `docs/metoda.md`, sekcija 19.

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

| Release | Faza (milestone) | Stanje |
|---|---|---|
| `v0.1` | Priprema projekta i analiza podataka | ✅ |
| `v0.2` | Izdvajanje pčela sa slika iz košnice | ✅ |
| `v0.3` | Predobrada dataseta | ✅ |
| `v0.4` | Kandidati po boji i obliku | ✅ |
| `v0.5` | CNN i fuzija | ✅ |
| `v0.6` | Interfejs | u toku |
| `v1.0` | Izvještaj i predaja | |

Opis svake faze (zadatak, rezultat, kada je gotova) je u opisu milestonea na GitHubu.
