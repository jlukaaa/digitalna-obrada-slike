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
| `bez_varoe` | `varroa = false` i `wasps = false` | 5264 |
| *izbačeno* | `wasps = true` (ose nisu pčele) | 950 |
| *izbačeno* | tijelo pčele zauzima < 20% slike (pčela nije snimljena odozgo) | 10 |

Pčele sa polenom i pčele koje hlade košnicu su u `bez_varoe`, jer su to zdrave pčele.
Pčela sa varoom i polenom (ili hlađenjem) je u `varoa`.


### Nepogodne slike

Slika se izbacuje ako maska tijela (`varoa.klasicno.tijelo.maska_tijela`) zauzima manje od
20% slike (`kvalitet.min_udio_tijela` u `configs/klasicno.yaml`). Pravilo je u pripremi skupa,
prije podjele, pa važi jednako za sve dijelove i na svakom računaru.

- Na svih 6540 slika: 10 takvih, **sve `bez_varoe`**. Nijedna slika sa varoom nije izbačena.
- 99% slika ima tijelo na bar 28% slike (medijan 36%), pa je prag daleko od normalnih slika.
- Pregledom: sklupčana pčela snimljena sprijeda (4 slike) i pčela na leđima (6 slika). U obje
  grupe su skoro identične slike iz uzastopnih kadrova.
- Spisak: `<putanje.dataset>/nepogodne.csv` (van repoa, sadrži imena slika).
- Isto pravilo kasnije koristi interfejs: "slika nije pogodna za procjenu".

## Podjela

`python -m varoa.podaci.priprema`, 70 / 15 / 15, stratifikovano po klasi, **po grupama skoro
istih slika** (#76), `seed = 42`:

| Dio | bez_varoe | varoa | Ukupno |
|---|---|---|---|
| train | 3672 | 899 | 4571 |
| val | 795 | 185 | 980 |
| test | 797 | 182 | 979 |
| **Ukupno** | **5264** | **1266** | **6530** |

Otisak podjele: **`3403b11fbb7b`** (ispiše ga priprema; isti otisak = ista podjela na oba računara).

- Skoro iste slike (korelacija ≥ 0,93) su spojene u grupe i cijela grupa je u istom dijelu
  (vidi *Skoro iste slike*).
- Grupe sa više od 20 slika idu u train, kao i grupe sa slikama iz #51 (60 označenih i 1
  preskočena slika polena; na označenim je izmjeren opseg boje varoe, pa ne smiju biti u val ni
  test dijelu). Spisak tih 61 slike je zamrznut u `51_boja_varoe/fiksno_train_76.csv` (#94):
  kasnije dopisane oznake (#92) su sve iz train dijela i ne mijenjaju podjelu.
- Varoa u val i test dijelu je nešto manje nego 15 % (185 i 182 umjesto 190): u mješovitim
  grupama većina je bez varoe, pa varoe iz njih idu sa grupom, većinom u train.
- Isti `seed` daje istu podjelu na svakom računaru. Spisak (ime slike, klasa, dio, grupa) je u
  `<putanje.dataset>/podjela.csv`.
- Ako neka slika iz `data.json` nedostaje u `images_300/`, skripta je preskače i javi koliko ih je.

## Ulaz u mrežu

`varoa.podaci.transformacije`, redom:

1. **Dopuna do kvadrata** sivom bojom `(128, 128, 128)`, sa slikom u sredini. Slika se ne
   razvlači, pa varoa zadržava svoj oblik.
2. **Promjena veličine** na 224 × 224 px.
3. **Samo u treningu (augmentacija):** nasumično okretanje lijevo-desno i gore-dolje,
   rotacija do ±15° (uglovi sivi), promjena svjetline i kontrasta do 20%.
   Nijansa boje se ne mijenja, jer je crveno-smeđa boja važna osobina varoe.
4. **Normalizacija** srednjom vrijednošću i standardnom devijacijom ImageNet-a, jer je mreža
   pretrenirana na njemu.

Validacija, test, predikcija i interfejs koriste istu transformaciju, bez koraka 3.

Težine klasa za funkciju gubitka (`tezine_klasa`, train dio): bez_varoe 0,62, varoa 2,58.

## Razlike između klasa osim varoe

Analiza: `notebooks/48_analiza_slika.ipynb`, brojevi u `results/analiza_slika*.csv` (#48).

- Sve slike su **150 × 300 px**. U `images_300/` je 7507 slika, a u `data.json` 7490;
  17 slika nema oznaku i ne koristi se.
- Svjetlina je ista u obje klase; kontrast je kod varoe veći za 2 %.
- **Pozadina** je kod slika sa varoom malo zelenija i plavlja (d ≈ 0,3). Sama boja pozadine
  razdvaja klase sa AUC 0,61 (0,59–0,62), i kad se mjeri samo sa bočnih rubova.
  Nakon `normalizuj()` (#64) pozadina mjerena sa bočnih rubova više ne razlikuje klase
  (AUC 0,51), ali svjetlina dobija novu razliku u suprotnom smjeru (AUC 0,40, d ≈ −0,33),
  vjerovatno zbog CLAHE-a, koji svjetlinu prilagođava sadržaju slike.
- Pčele sa polenom (skoro sve u `bez_varoe`) imaju više žuto-narandžaste nijanse, pa mreža
  može naučiti "polen → nema varoe". Polen ipak objašnjava samo dio razlike: i bez njih
  `bez_varoe` ima više žute od varoe.

## Skoro iste slike

Analiza: `notebooks/49_skoro_iste_slike.ipynb`, brojevi u `results/skoro_iste_slike*.csv` (#49).

- Skoro istih slika (uzastopni kadrovi iste pčele) ima mnogo. Mjera: korelacija slika smanjenih
  na 32 × 64 u boji; na korelaciji 0,94 je oko 9 od 10 parova skoro ista slika, iznad još više.
- **Curenje u podjeli prije #76 (približna donja granica, korelacija ≥ 0,94):** 62 test slike (6,3 %)
  i 89 val slika (9,1 %) imaju skoro istu sliku u train dijelu. Stvarno curenje je gotovo sigurno veće.
- Prag ispod kojeg skoro istih slika više nema nije pronađen (hash, korelacija bez pomaka i sa
  pomakom, sa oduzetom prosječnom slikom, sa balansom pozadine, samo tijelo pčele).

### Grupisanje prije podjele (#76)

Analiza: `notebooks/76_grupisanje.ipynb`, brojevi u `results/grupisanje_pragovi.csv` i
`results/grupisanje_curenje.csv`.

- Parovi sa korelacijom ≥ prag se spajaju u grupe kao povezane komponente (A ~ B i B ~ C → A, B, C
  su jedna grupa).
- **Lančanje:** što je prag niži, grupe se više spajaju preko lažnih parova. Na 0,90 jedna "grupa"
  ima 2949 slika; na 0,93 najveća ima 323, a na 0,94 ima 157 (138 bez varoe i 19 sa varoom, pa
  sigurno spaja različite pčele).
- Zato grupe sa više od 20 slika idu u train: na 0,93 je to 5 grupa, 674 slike (70 sa varoom),
  ~15 % traina. U trainu ne smetaju, a u val ili test dijelu bi pokvarile omjer.
- **Izabran je prag 0,93:** do njega su parovi pouzdano iste slike (ručni pregled u #49:
  0,930–0,935 → 29 od 30). Ispod (0,92–0,93) je samo ~22–24 od 30, a najveća grupa 809 slika.

Val i test slike koje imaju skoro istu sliku u train dijelu:

| korelacija ≥ | val prije | val poslije | test prije | test poslije |
|---|---|---|---|---|
| 0,95 | 45 | 0 | 42 | 0 |
| 0,94 | 79 | 0 | 80 | 0 |
| 0,93 | 143 | 0 | 138 | 0 |
| 0,92 | 237 | 110 | 212 | 112 |

**Ograničenje:** ispod 0,93 curenje ostaje (manje nego prije), pa podjela nije potpuno čista.
Idealno bi bilo dijeliti po pčeli, za šta nemamo podatke.

## Tačnost oznaka (#59)

Ručna provjera oznaka iz `data.json` na nasumičnom uzorku **test** slika: 100 `varoa` i 100
`bez_varoe` (seed 42), izmiješano i pregledano **naslijepo** – alat (`python -m
varoa.podaci.provjera_oznaka`) prikazuje sliku bez oznake, a procjena je "varoa jasno vidljiva",
"nema varoe" ili "nesigurno" (djelimično vidljiva), uz napomenu (polen, sjena, zamućeno, ispod krila,
rub slike). Neslaganje = procjena je suprotna klasa; "nesigurno" se broji posebno. Rezultat i
notebook: `results/provjera_oznaka.csv` (redni broj umjesto imena slike), `provjera_oznaka_rezime.csv`,
`notebooks/59_provjera_oznaka.ipynb`; tabela sa imenima slika je lokalna.

| oznaka | pregledano | ne slaže se | 95 % interval (Wilson) | nesigurno |
|---|---|---|---|---|
| varoa | 100 | 0 | 0,0–3,7 % | 0 |
| bez_varoe | 100 | 0 | 0,0–3,7 % | 0 |

- **Oznake su vrlo tačne:** nijedno neslaganje na 200 slika. Udio pogrešnih oznaka je sa 95 %
  sigurnosti ispod ~3,7 % po klasi, pa oznake ne ograničavaju model značajno (manji udio se na 100
  slika po klasi ne može izmjeriti).
- 6 slika je ponovo pregledano zbog pogrešno pritisnute tipke u prvom pregledu; i sa prvim procjenama
  neslaganje je 1 % kod slika `varoa` (interval 0,2–5,5 %) i 0 % kod slika `bez_varoe`, uz 5 nesigurnih.
  Odgovor za jednu sliku je izgubljen greškom alata i dat ponovo.
- Polen je najčešća napomena kod slika bez varoe, ali nije uzrok pogrešnih oznaka.
- Sve 4 lažne uzbune klasične grane na val dijelu (#66, van uzorka) su zaista bez varoe: greška je
  bila metode, ne oznake.

## Poznati problemi

- **Neuravnotežene klase**, otprilike 1 : 4 (varoa : bez varoe). Rješava se u treningu
  (težine klasa ili balansirano uzorkovanje), a ne brisanjem slika. Accuracy sama po sebi
  zavarava: model koji uvijek kaže "bez varoe" ima ~81%. Zato se prate precision, recall i F1
  za klasu `varoa`.
- **Ista pčela na više slika** (uzastopni kadrovi). Imena su nasumična, pa se to ne vidi iz
  imena. Potvrđeno u #49; od #76 su skoro iste slike (korelacija ≥ 0,93) u istom dijelu, a ispod
  0,93 curenje djelimično ostaje.

## Pravila za podatke

- Slike, predikcije i istrenirani modeli **nikad** ne ulaze u repozitorij.
- U issue, PR i komentare se **ne stavljaju** slike pčela.
- U repozitorij smiju samo **brojevi** (`.csv` u `results/`) i vlastiti dijagrami (`docs/slike/`).
- Lokalne putanje se podešavaju u `config_lokalno.yaml` (vidi README).

## Otvorena pitanja

- [x] Koja je rezolucija slika i je li ista za sve? Rezolucija je 150 × 300 px i ista je za sve (#48).
- [x] Ima li skoro istih slika (ista pčela iz uzastopnih kadrova)? Da, mnogo; oko 6 % test slika
  (približna donja granica) ima skoro istu sliku u train dijelu (#49). Riješeno grupisanjem prije podjele (#76).
- [x] Koliko su tačne oznake iz `data.json`? Na 200 nasumičnih test slika nijedno neslaganje; udio
  pogrešnih oznaka je ispod ~3,7 % po klasi (#59).