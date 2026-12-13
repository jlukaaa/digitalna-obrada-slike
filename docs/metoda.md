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

**Rezultati na val dijelu** (samo val; test se koristi jednom, na kraju):

| model | podjela | najbolja epoha | prag | P | R | tp | fp | fn | tn |
|---|---|---|---|---|---|---|---|---|---|
| resnet18_20261206_1143 | stara (sa curenjem) | – | 0,850 | 1,000 | 1,000 | 190 | 0 | 0 | 790 |
| resnet18_20261212_1819 | po grupama (#76) | 5 | 0,721 | 1,000 | 1,000 | 185 | 0 | 0 | 795 |

- I nakon uklanjanja skoro istih slika iz val dijela (#76) mreža je na val dijelu bez greške, pa
  curenje nije bilo razlog odličnog rezultata. Zajedno sa testom prekrivanja (sekcija 3: prekrivena
  grinja obara vjerovatnoću) to pokazuje da mreža prepoznaje samu grinju.
- Razlike među epohama su male: val P 0,979–1,000 i R 0,984–1,000 od 3. epohe, što je najviše
  ~4 lažne uzbune ili ~3 promašene varoe od 980 slika.
- Val je blago optimističan, jer su na njemu izabrani i epoha i prag; pošten broj daje test.
- Stari model nije ocijenjen na novom val dijelu: dio tih slika je bio u njegovom train dijelu.
- Sve slike u skupu su sa iste kamere, podloge i osvjetljenja. Zato je za stvarnu upotrebu važnija
  provjera na slikama iz naše košnice (interfejs, v0.6) nego dalje poboljšanje na ovom skupu.

## 5. Boja varoe

Istraživanje #51: `notebooks/51_boja_varoe.ipynb`, funkcije u `varoa.klasicno.boja`, rezultati
u `results/oznake_boje.csv` i `results/boja_varoe_*.csv`.

### Postupak

- Na 30 slika varoe i 30 slika polena iz **train** dijela (nasumično, `seed = 42`) ručno je
  označen pravougaonik oko svake grinje i grudvice polena (`python -m varoa.klasicno.oznacavanje`).
  Ukupno 30 grinja i 58 grudvica; preskočena je jedna slika polena na kojoj se polen ne vidi.
- Mjere se pikseli **elipse upisane u pravougaonik**, na **normalizovanoj** slici. "Ostatak pčele"
  je maska tijela bez označenih pravougaonika, na istih 60 slika.
- HSV u OpenCV skali: H 0–179 (ugao / 2), S i V 0–255.
- Početni opseg varoe: 5. do 95. percentil piksela varoe, posebno za H, S i V.

### Rezultat

Početni opseg varoe: **H 138–173, S 50–120, V 66–198**. Nijansa je crveno-ljubičasta
(276–346° na krugu boja) i ne prelazi preko 0, pa je dovoljan jedan `cv2.inRange`.

Udio piksela u opsegu:

| | H | S | V | sva tri |
|---|---|---|---|---|
| varoa | 91% | 91% | 90% | **78%** |
| polen | 14% | 67% | 94% | **6%** |
| ostatak pčele | 27% | 54% | 78% | **10%** |

- **Nijansa H razdvaja.** Polen je uglavnom žut i narandžast (57% piksela ima H 0–30), a varoa
  skoro sva ima H 125–179 (99%). S i V se jako preklapaju: polen je u opsegu V varoe skoro sav (94%).
- **Po grudvicama:** tipična boja (medijan) svih 30 grinja je u opsegu, a od 58 grudvica polena
  samo 3. Te 3 su crvenkasti polen na gornjem rubu opsega nijanse (H oko 170–173). Kod bar
  polovine grudvica nijedan piksel ne prolazi opseg.
- **Ostatak pčele prolazi više nego polen.** Na jednoj slici oko 1500 piksela tijela upada u
  opseg, a jedna grinja ima oko 330 piksela u opsegu. Tijelo ima tamne crvenkaste dijelove
  (H 125–179 ima 45% piksela tijela).
- **Oblik:** grinja je skoro okrugla (pravougaonik prosječno 24 × 22 px), a grudvica polena
  izdužena (25 × 41 px).

### Zaključak

- Varoa i polen se **većinom razdvajaju bojom**, i to nijansom H. Preklapanje postoji samo kod
  crvenkastog polena (3 od 58 grudvica).
- **Sama boja nije dovoljna**: na tijelu pčele u opseg upada nekoliko puta više piksela nego
  na grinji. Potreban je i **oblik** (veličina i okruglost mrlje), koji može odbaciti i izduženi
  crvenkasti polen.
- Opseg je samo početni. Izmjeren je na istim pikselima iz kojih je izračunat, pa je 78% gornja
  procjena. Konačni prag bira se na val dijelu, zajedno sa oblikom, za preciznost ≥ 95%.

### Maska kandidata

`varoa.klasicno.boja.maska_kandidata`, parametri u `configs/klasicno.yaml` (`boja_varoe`).
Ulaz je normalizovana slika i maska tijela; izlaz su pikseli koji bojom liče na varou (255).

1. **HSV prag** (`cv2.inRange`; ako nijansa pređe preko 0, dva dijela): **H 138–173, S 60–120,
   V 66–198**, dakle opseg iz rezultata gore, ali sa donjom granicom S podignutom sa 50 na 60 (vidi ispod).
2. **Otvaranje** 5 × 5 (eliptično): uklanja raštrkane piksele (u #52 je bilo 3 × 3; promijenjeno u #54,
   vidi sekciju 6).
3. **Zatvaranje** 5 × 5: popunjava male rupe u grinji, npr. odsjaj koji ne prolazi opseg V.
4. **Presjek sa maskom tijela**, na kraju, da zatvaranje ne izađe iz tijela.

Oba elementa su mnogo manja od grinje (oko 24 × 22 px).

**Zašto S od 60.** Sa opsegom iz #51 maska pokrije grinju, ali i oreol oko nje i blijede,
žućkaste dijelove tijela. Cijela `maska_kandidata` je pokrenuta na istih 60 označenih slika iz #51
(train) sa više opsega (tada sa otvaranjem 3 × 3). Uža nijansa (H 145–170) je bila lošija: za isti broj lažnih piksela slabije
pokriva grinju. Podizanje donje granice S (H 138–173):

| S od | grinja pokrivena (medijan) | grinja pokrivena < 50% (od 30) | mrlja kroz grinju / grinja | lažni px tijela po slici |
|---|---|---|---|---|
| 50 | 0,88 | 1 | 1,74 | 1474 |
| 55 | 0,84 | 1 | 1,50 | 1223 |
| **60** | **0,78** | **1** | **1,27** | **978** |
| 65 | 0,77 | 3 | 1,11 | 779 |
| 70 | 0,75 | 7 | 0,94 | 604 |

Izabrano je 60: lažnih piksela na tijelu je trećinu manje, oreol oko grinje manji, a nijedna grinja
nije dodatno izgubljena. Od 65 naviše grinje se počinju gubiti, a grinja izgubljena u ovom koraku
se kasnije ne može vratiti, dok lažnu mrlju još može odbaciti oblik. Konačne vrijednosti opsega i
elemenata biraju se u evaluaciji klasične grane, na val dijelu.

### Ograničenja

- 30 grinja i 58 grudvica iz jednog dataseta, sa istom zelenom podlogom; drugačiji polen
  (npr. tamnocrveni) bi mogao više ličiti na varou.
- Pravougaonike je označavala jedna osoba; elipsa ublažava, ali ne uklanja ostatke tijela uz rub grinje.
- Da li pikseli tijela u opsegu čine kompaktne mrlje ili su raštrkani, izmjereno je u #54
  (sekcija 6): lažne mrlje su uglavnom sitne, ali ih ostaje i veličine grinje.

## 6. Oblik kandidata

`varoa.klasicno.oblik`, parametri u `configs/klasicno.yaml` (`oblik`).

- `mrlje(maska)`: svaka povezana mrlja maske kandidata (#52) sa osobinama: **površina** (broj
  piksela), **obim** (dužina konture), **okruglost** 4πA/O² (1 = krug; nacrtan krug veličine
  grinje ima oko 0,86 zbog piksela), **odnos osa** elipse istih momenata (1 = okruglo) i
  **solidnost** (površina / konveksni omotač).
- `kandidati(maska)`: mrlje koje prođu filter: **površina 200–3100 px, odnos osa ≤ 3,5**.
- `najbolji(lista)`: **najveća** mrlja koja prođe filter.
- `osobine_slike(slika)`: od originalne slike radi cijeli niz (normalizacija → maska tijela →
  maska kandidata → kandidati) i vraća brojeve za fuziju, uvijek iste ključeve, i 0 kad nema
  kandidata: `broj_kandidata`, `povrsina_najboljeg`, `okruglost_najboljeg`,
  `udio_boje_varoe` (pikseli maske boje / pikseli tijela).

### Mjerenje

Na istih 60 označenih slika iz #51 (train) izmjerene su sve mrlje maske kandidata. Mrlja koja
najviše prekriva označenu grinju je "grinja", ostale su lažne.

**Mrlja grinje u maski nije okrugla.** Maska pokrije oko 3/4 grinje i spoji se sa okolnim
pikselima tijela, pa je mrlja nepravilna: odnos osa oko 1,5 (do 3,5), okruglost oko 0,4, a lažne
mrlje su u prosjeku okruglije (oko 0,6). Jače otvaranje u maski boje to ne popravlja:

| otvaranje | grinja nađeno | površina grinje (medijan) | odnos osa grinje (medijan) | lažnih mrlja po slici | najveća mrlja = grinja | najokruglija mrlja = grinja |
|---|---|---|---|---|---|---|
| 3 | 30/30 | 564 | 1,48 | 5,3 | 19/30 | 1/30 |
| **5** | **30/30** | **472** | 1,57 | **3,2** | **23/30** | 8/30 |
| 7 | 29/30 | 402 | 1,60 | 2,2 | 20/30 | 4/30 |
| 9 | 29/30 | 229 | 1,52 | 1,3 | 19/30 | 11/30 |

- **Otvaranje 5 × 5** (umjesto 3 × 3 iz #52): sve grinje ostaju, mrlja grinje je bliža stvarnoj
  veličini (oko 415 px), lažnih mrlja je trećinu manje. Kod 7 i 9 se grinje počinju gubiti.
- **Najbolji kandidat je najveća mrlja**, ne najokruglija: najveća je grinja na 23 od 30 slika,
  najokruglija samo na 8.

Filter (otvaranje 5, odnos osa ≤ 3,5, gornja granica 3100 px = 1,25 × najveća mrlja grinje):

| donja granica površine | grinja prolazi | najveća = grinja | lažnih po slici, sa varoom | lažnih po slici, sa polenom |
|---|---|---|---|---|
| bez filtera | 30/30 | 23/30 | 3,90 | 2,53 |
| 150 | 29/30 | 22/30 | 1,13 | 0,83 |
| **200** | **29/30** | **22/30** | **0,90** | **0,57** |
| 250 | 25/30 | 18/30 | 0,63 | 0,37 |

Izabrano je **200 px**: gubi se samo grinja čija je mrlja 44 px, a lažnih kandidata je oko 4 puta
manje nego bez filtera. Na 250 se gube još 4 grinje. Gornja granica nije 1500, jer bi odbacila
još 2 grinje čija je mrlja spojena sa tijelom (najveća 2464 px).

### Zaključak

- Filter po **površini** radi dobro: lažne mrlje su uglavnom sitne (medijan 67 px).
- Po **obliku** se grinja na ovoj maski malo razlikuje od lažnih mrlja, jer mrlja grinje nije
  okrugla. Odnos osa je zato samo labav filter, a okruglost je osobina za fuziju, ne pravilo.
- Na slikama bez varoe (sa polenom) ostaje oko 0,6 lažnih kandidata po slici, pa ni boja i
  oblik zajedno ne odlučuju sami. Odluku donosi fuzija (sa CNN-om), na osnovu `osobine_slike`.

### Ograničenja i sljedeći korak

- 30 grinja sa slika iz #51 (train); granice se još provjeravaju u evaluaciji na val dijelu.
- Pripisivanje mrlje grinji je po preklapanju sa ručno označenom elipsom; spojena mrlja grinje
  i tijela računa se kao grinja.
- Kandidat za poboljšanje (novi issue): odvojiti grinju od tijela po **lokalnom izgledu**, a ne
  samo po boji: morfološki *black-hat* (tamni detalji manji od ~30 px), detekcija mrlja po skali
  (LoG/DoG, σ ≈ 8 px), boja u Lab prostoru, i po potrebi watershed za spojene mrlje.
