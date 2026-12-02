# data/

Ovaj folder je u repozitoriju **namjerno prazan**.

Dataset sadrži zaštićene slike i **ne smije** ući u git – ni direktno, ni preko Git LFS-a.
`.gitignore` ignoriše sve u `data/` (osim ovog fajla i `.gitkeep`), a `pre-commit` hook
blokira commit bilo čega odavde.

## Gdje se nabavljaju podaci

| Skup | Izvor | Ko daje pristup |
|---|---|---|
| Laboratorijski (V1) | Roboflow export *"varroa – v1"* | *(upisati vlasnika / kontakt)* |
| Košnica | fiksne kamere, slike `slika_<kamera>_<datum>_<vrijeme>.jpg` | *(upisati vlasnika / kontakt)* |

Podaci se **ne dijele dalje** bez dozvole vlasnika.

## Lokalno postavljanje

Podaci stoje **van repozitorija**, bilo gdje na disku. Kod očekuje ovaj raspored:

```
<bilo gdje>/
├── dataset/                 ← skup za učenje (putanje.dataset)
│   ├── train/
│   │   ├── bez_varoe/       ← slike pčela bez vidljive varoe
│   │   └── varoa/           ← slike pčela sa varoom
│   ├── val/
│   │   ├── bez_varoe/
│   │   └── varoa/
│   └── test/
│       ├── bez_varoe/
│       └── varoa/
├── modeli/                  ← istrenirane mreže (putanje.modeli)
└── rezultati/               ← predikcije i figure sa pčelama (putanje.rezultati)
```

Ime foldera je oznaka klase. Ista pčela (ili susjedne slike iz istog videa)
ne smije biti u dva različita dijela, inače test mjeri pamćenje, a ne prepoznavanje.

Putanje se upisuju u `config_lokalno.yaml` u korijenu repoa (uputstvo u glavnom
README-u, sekcija *Lokalna konfiguracija*). Kod ih čita sa:

```python
from varoa.konfiguracija import ucitaj_konfiguraciju

cfg = ucitaj_konfiguraciju()
```

Opis samih podataka: [`docs/dataset.md`](../docs/dataset.md).
