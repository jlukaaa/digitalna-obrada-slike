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

## 2. Maska tijela pčele

`varoa.klasicno.tijelo.maska_tijela`, parametri u `configs/klasicno.yaml` (`maska_tijela`).
Kandidati za varou se traže samo unutar maske, pa pozadina, druge pčele i noge ne mogu dati
lažnu uzbunu.

### Slika osobine: udaljenost od boje pozadine

Upoređene tri sive slike, sve na normalizovanoj slici:

- **siva slika**: svijetle pruge zatka su skoro iste kao pozadina;
- **zasićenost S**: pčela i zelena pozadina su podjednako zasićene;
- **udaljenost od boje pozadine** (Euklidska, u RGB): pozadina je skoro crna, a cijela pčela svijetla.

Izabrana je udaljenost. Radi dobro jer je normalizacija svela pozadinu na referentnu boju.

### Postupak

1. **Otsu prag** na udaljenosti. Na provjerenim slikama prag je 100–106, dakle stabilan.
2. **Otvaranje** 3 × 3: uklanja sitne mrlje.
3. **Zatvaranje** 15 × 15: premošćuje pruge u zatku, gdje se kroz providna krila vidi pozadina.
4. **Najveća kontura, ispunjena**: zadrži samo našu pčelu (ne komad druge na rubu) i popuni rupe.
   Ovo je obavezno: tamna varoa i oči su u Otsu maski rupe, a varoa mora ostati u maski.
5. **Otvaranje** 21 × 21: uklanja noge i antene. Varoa sjedi na grudima i zatku, a tamne noge
   bi mogle proći prag boje. Element 15 ostavlja patrljke nogu, a 27 sužava zadak.
6. Zadržavaju se svi dijelovi veći od 20% najvećeg, za slučaj da otvaranje presiječe struk.

### Provjera

Na 306 slika iz train dijela: prazna maska 0, sumnjivo mala maska (< 15% slike) 1,
sumnjivo velika (> 70%) 0. Tijelo tipično zauzima 36% slike (medijan; raspon 6–54%).

### Ograničenja

- Između tijela i krila u masku uđe i malo zelene pozadine. Ne smeta, jer zelena ne prolazi
  prag boje za varou.
- Ako druga pčela dodiruje našu, mogu se spojiti u jednu konturu.
- Slike na kojima pčela nije snimljena odozgo (sklupčana pčela, samo dio pčele) daju malu masku
  (na 306 slika jedna, 6% slike). Maska tu nije pogrešna, ali takva slika nije pogodna za
  procjenu; pravilo za njihovo isključivanje je poseban issue.

## 3. CNN: gdje mreža gleda (Grad-CAM)

`varoa.model.gradcam`, eksperiment u `notebooks/<broj>_gradcam.ipynb`, brojevi u
`results/gradcam_prekrivanje.csv`.

CNN (ResNet18) na val dijelu ima skoro savršen rezultat, pa je provjereno da li stvarno gleda
grinju ili koristi prečice (boja pčele, polen, pozadina).

**Grad-CAM:** 512 mapa osobina poslije zadnjeg konvolucionog bloka (7 × 7) sabere se, svaka sa
težinom iz gradijenta za klasu varoa; mapa se uveća na veličinu slike i oboji preko nje.

- Na pčelama sa varoom mapa je topla na grinji, i kad je na grudima i kad je na zatku.
- Na pčelama bez varoe mapa je hladna (p(varoa) 0,00–0,02).

**Test prekrivanja** (sivi krug, radijus 25 px), na svih 190 val slika sa varoom:

| Prekriveno | prosječno p(varoa) | odluka promijenjena u "bez varoe" |
|---|---|---|
| ništa | 0,999 | – |
| najtoplije mjesto mape | 0,024 | 187 od 190 |
| drugo mjesto na tijelu (kontrola) | 0,997 | 0 od 190 |

Preostale 3 slike imaju po dvije grinje: prekrivena je jedna, a mreža je prepoznala drugu.
**Mreža dakle odlučuje na osnovu grinje**, a ne boje pčele, polena ili pozadine.

Ograničenje: mapa je gruba (7 × 7, jedno polje ≈ 32 × 32 px), pa pokazuje dio pčele, a ne tačnu ivicu grinje.

## 4. Izbor praga odlučivanja

Prioritet sistema je izbjegavanje lažnih uzbuna. Zato se prag ne fiksira na 0,5,
nego se bira na validacionom dijelu: među svim pragovima kod kojih je preciznost
za klasu varoa ≥ 95 % uzima se onaj sa najvećim odzivom, a kod izjednačenja viši
prag. Izabrani prag se upisuje u model i koristi u predikciji i interfejsu.
Test dio se ocjenjuje samo jednom, na kraju, sa pragom izabranim na val dijelu.

Prvi model (prije grupisanja sličnih slika) je na val dijelu postigao P = R = 1,0
(190/190 varoa, 0 lažnih uzbuna); izabran je prag 0,85. Rezultat je vjerovatno
precijenjen zbog sličnih slika u trening i val dijelu, pa se konačni brojevi
navode tek nakon grupisanja i ponovnog treninga.