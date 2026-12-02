# Dataset

> ⚠️ Slike se **ne nalaze** u repozitoriju i ne smiju se dodati.
> Ovaj dokument opisuje podatke **samo brojevima i riječima**, bez ijedne slike.
> Gdje se podaci drže lokalno: [`data/README.md`](../data/README.md).

## Izvor

Dataset projekta [BeeAlarmed](https://github.com/BeeAlarmed/BeeAlarmed): slike pojedinačnih
pčela snimljenih na ulazu u košnicu.

```
bee_dataset/
├── images_300/      7490 slika (.jpeg), sve u jednom folderu
├── data.json        oznake za svaku sliku
├── expand.py        kopira slike u foldere po oznakama (ne koristimo)
└── README.md
```

## Oznake (`data.json`)

Za svaku sliku četiri oznake da/ne. Jedna slika može imati više oznaka.

```json
"l01Y3euvXnrq1XdlpA8oBVRc3uaXDKVo.jpeg": {
    "cooling": false, "pollen": true, "varroa": false, "wasps": false
}
```

| Oznaka | Značenje | Slika |
|---|---|---|
| `varroa` | na pčeli je vidljiva varoa | 1266 |
| `pollen` | pčela nosi polen | 1035 |
| `cooling` | pčela hladi košnicu (maše krilima) | 1141 |
| `wasps` | osa, a ne pčela | 950 |
| bez oznake | zdrava pčela, ništa posebno | 3258 |

Kombinacije koje se pojavljuju: polen + hlađenje (92), varoa + hlađenje (65),
varoa + polen (1), polen + osa + hlađenje (1). Varoa i osa se nikad ne pojavljuju zajedno.

## Klase za klasifikator

| Klasa | Pravilo | Slika |
|---|---|---|
| `varoa` | `varroa = true` | 1266 |
| `bez_varoe` | `varroa = false` i `wasps = false` | 5274 |
| *izbačeno* | `wasps = true` (ose nisu pčele) | 950 |

Pčele sa polenom i pčele koje hlade košnicu su u `bez_varoe`, jer su to zdrave pčele.
Pčela sa varoom i polenom (ili hlađenjem) je u `varoa`.

## Podjela

`python -m varoa.podaci.priprema`, 70 / 15 / 15, stratifikovano po klasi, `seed = 42`:

| Dio | bez_varoe | varoa | Ukupno |
|---|---|---|---|
| train | 3692 | 886 | 4578 |
| val | 791 | 190 | 981 |
| test | 791 | 190 | 981 |
| **Ukupno** | **5274** | **1266** | **6540** |

- Isti `seed` daje istu podjelu na svakom računaru. Spisak (ime slike, klasa, dio) je u
  `<putanje.dataset>/podjela.csv`.
- Ako neka slika iz `data.json` nedostaje u `images_300/`, skripta je preskače i javi koliko ih je.

## Poznati problemi

- **Neuravnotežene klase**, otprilike 1 : 4 (varoa : bez varoe). Rješava se u treningu
  (težine klasa ili balansirano uzorkovanje), a ne brisanjem slika. Accuracy sama po sebi
  zavarava: model koji uvijek kaže "bez varoe" ima ~81%. Zato se prate precision, recall i F1
  za klasu `varoa`.
- **Moguće ista pčela na više slika.** Slike su vjerovatno izrezane iz videa, pa ista pčela
  može biti na nekoliko uzastopnih slika. Imena su nasumična, pa se to ne može vidjeti iz
  imena. Ako takve slike završe i u train i u test dijelu, rezultat na testu je bolji nego
  što stvarno jeste.

## Pravila za podatke

- Slike, predikcije i istrenirani modeli **nikad** ne ulaze u repozitorij.
- U issue, PR i komentare se **ne stavljaju** slike pčela.
- U repozitorij smiju samo **brojevi** (`.csv` u `results/`) i vlastiti dijagrami (`docs/slike/`).
- Lokalne putanje se podešavaju u `config_lokalno.yaml` (vidi README).

## Otvorena pitanja

- [ ] Koja je rezolucija slika i je li ista za sve?
- [ ] Ima li skoro istih slika (ista pčela iz uzastopnih kadrova)? Provjeriti npr. poređenjem
  umanjenih slika; ako ih ima, grupisati ih prije podjele.
