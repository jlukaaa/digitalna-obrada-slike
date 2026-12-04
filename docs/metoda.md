# Metoda

## Pregled

![Metoda](slike/metoda.svg)

Dvije grane rade na istoj slici pčele:

- **klasična obrada slike** (glavna metoda): normalizacija → maska tijela → boja → oblik;
- **neuronska mreža** (poređenje): ResNet18, vjerovatnoća varoe za cijelu pčelu.

Fuzija ih spaja u konačnu odluku. Pragovi svih metoda biraju se na val dijelu za
**preciznost za klasu varoa ≥ 95%**, uz što veći recall, jer su lažne uzbune gore od
propuštenih slučajeva. Test dio se koristi samo jednom, za konačno poređenje.

Sekcije ispod opisuju korake klasične grane redom kako nastaju.

## 1. Normalizacija osvjetljenja i boje

`varoa.klasicno.predobrada.normalizuj`, parametri u `configs/klasicno.yaml`.
Redom: **balans boje prema pozadini → bilateralni filter → CLAHE na svjetlini**.

### Zašto

Sve slike imaju istu zelenu podlogu, ali joj se izmjerena boja razlikuje od slike do slike
(medijan rubova, 306 slika iz train dijela):

| Kanal | Najmanje | Referenca | Najviše | Odstupanje |
|---|---|---|---|---|
| R | 115 | 136 | 182 | −15% do +34% |
| G | 191 | 220 | 241 | −13% do +10% |
| B | 149 | 184 | 205 | −19% do +11% |

Isto odstupanje važi i za varou na tim slikama, pa bi fiksni HSV prag bez normalizacije
na nekim slikama promašio varou, a na nekim davao lažne uzbune.

### Balans boje prema pozadini

- **Gray world ne odgovara:** pretpostavlja da je prosjek slike siv, a prosjek naših slika je
  izrazito zelen (oko R 115, G 160, B 140). Pomjerio bi boje prema ljubičastoj, i to različito
  na svakoj slici, zavisno od veličine pčele.
- **Umjesto toga:** boja pozadine se mjeri kao medijan piksela sa rubova slike (5 px), pa se
  svaki kanal množi sa `referenca / pozadina`. Referenca `[136, 220, 184]` je medijan pozadine
  na 306 slika iz train dijela.
- **Zaštita:** faktor je ograničen na 0,7–1,4. Kad druga pčela ili list prekrije dio ruba,
  izmjerena "pozadina" je pogrešna; bez granica bi balans takvu sliku izobličio.
- **Rezultat:** na provjerenim slikama pozadina nakon balansa ima tačno referentnu boju.

### Uklanjanje šuma

Upoređeni median i bilateralni filter (susjedstvo 5 px), oba prije CLAHE-a:

- **median** izgladi pozadinu, ali zamuti i sitne detalje (žilice na krilima, ivicu varoe);
  malu varou bi mogao izbrisati;
- **bilateralni** izgladi jednolične površine, a ivice ostavi oštre.

Izabran je **bilateralni**. Filter ide prije CLAHE-a, da CLAHE ne pojača šum.

### CLAHE

Izjednačavanje histograma po poljima 8 × 8, sa ograničenjem kontrasta (`clip` 2,0), **samo na
kanalu svjetline V** u HSV prostoru, pa se nijansa H ne mijenja. Varoa se jasnije odvaja od
tijela pčele. Bez prethodnog filtera pozadina postaje mrljava.

Konačna vrijednost `clip`-a bira se u evaluaciji klasične grane, po preciznosti na val dijelu.

### Ograničenja

- Druga pčela ili dio lista na rubu slike kvari mjerenje pozadine (ublaženo granicama faktora).
- Referenca je izračunata samo na train dijelu; val i test se ne koriste za podešavanje.
- Slike na kojima pčela nije snimljena odozgo (sklupčana pčela, samo dio pčele) daju malu masku
  (na 306 slika jedna, 6% slike). Maska tu nije pogrešna, ali takva slika nije pogodna za procjenu;
  pravilo za njihovo isključivanje je poseban issue.