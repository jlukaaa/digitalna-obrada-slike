# data/

Ovaj folder je u repozitoriju **namjerno prazan**.

Slike **ne smiju** ući u git – ni direktno, ni preko Git LFS-a.
`.gitignore` ignoriše sve u `data/` (osim ovog fajla i `.gitkeep`), a `pre-commit` hook
blokira commit bilo čega odavde.

## Gdje se nabavljaju podaci

| Skup | Izvor |
|---|---|
| BeeAlarmed | dataset projekta [BeeAlarmed](https://github.com/BeeAlarmed/BeeAlarmed) (`images_300/` + `data.json`) |

## Lokalno postavljanje

Podaci stoje **van repozitorija**, bilo gdje na disku, npr. pored foldera sa repoom:

```
<bilo gdje>/
├── bee_dataset/             ← original, ne mijenja se (putanje.izvor)
│   ├── images_300/
│   └── data.json
├── dataset/                 ← pravi ga priprema (putanje.dataset)
│   ├── train/
│   │   ├── bez_varoe/
│   │   └── varoa/
│   ├── val/
│   │   ├── bez_varoe/
│   │   └── varoa/
│   ├── test/
│   │   ├── bez_varoe/
│   │   └── varoa/
│   └── podjela.csv          ← ime slike, klasa, dio
├── modeli/                  ← istrenirane mreže (putanje.modeli)
└── rezultati/               ← predikcije i figure sa pčelama (putanje.rezultati)
```

Folder `dataset/` se ne pravi ručno, nego komandom:

```bash
python -m varoa.podaci.priprema
```

Ime foldera je oznaka klase. Pravila podjele i broj slika: [`docs/dataset.md`](../docs/dataset.md).

Putanje se upisuju u `config_lokalno.yaml` u korijenu repoa (uputstvo u glavnom
README-u, sekcija *Lokalna konfiguracija*). Kod ih čita sa:

```python
from varoa.konfiguracija import ucitaj_konfiguraciju

cfg = ucitaj_konfiguraciju()
```
