# Metoda

## Pregled

![Metoda](slike/metoda.svg)

Dvije grane rade na istoj slici pčele:

- **klasična obrada slike** (glavna metoda): normalizacija → maska tijela → boja → oblik
  (od #92: mapa boje iz omjera histograma i skor mrlje, sekcija 8);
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
- Lokalni izgled (black-hat, LoG, Lab, watershed, uklanjanje odsjaja, drugi opseg boje) proban je u
  #90 (sekcija 7): ništa od toga ne smanjuje lažne kandidate bez gubitka grinja.

## 7. Lokalni izgled grinje

Istraživanje #90: `notebooks/90_lokalni_izgled.ipynb`, funkcije u `varoa.klasicno.lokalni_izgled`
i `varoa.klasicno.procjena_oznaka`, rezultati u `results/lokalni_izgled_*.csv`.

**Pitanje:** grinja i lažne mrlje na tijelu imaju istu boju, a mrlja grinje u maski nije okrugla
(sekcija 6). Da li lokalni izgled (mala, kompaktna, tamna ovalna mrlja sa jasnim rubom), drugačija
obrada boje ili uklanjanje odsjaja smanjuju lažne kandidate bez gubitka grinja?

**Mjerenje**, isto kao u #54, na 60 slika označenih u #51 (train): koliko od 30 grinja prođe
filter oblika, lažni kandidati po slici i da li je najveći kandidat grinja. **Pravilo izbora:**
najmanje lažnih po slici, uz bar onoliko grinja koliko prolazi sada (29/30).

Polazna tačka (sekcije 5 i 6): **29/30 grinja, 0,73 lažna kandidata po slici** (0,90 na slikama sa
varoom, 0,57 sa polenom), najveći kandidat je grinja na 22/30 slika; maska pokrije 77 % grinje.

### Šta je probano

| metoda | najbolja postavka koja zadrži najviše grinja | grinja | lažni po slici | zašto ne pomaže |
|---|---|---|---|---|
| **black-hat** (zatvaranje − V, element 21/31/41 px, prag 10–40): uslov "boja I lokalno tamnije" | 41 px, prag 10 | 28 | 0,73 | grinja je u prosjeku *manje* lokalno tamna od lažnih mrlja (vjerovatno tamni dijelovi tijela kao oči, zglobovi ili rubovi pruga), pa uslov prvo odsiječe grinju |
| **watershed** | – | – | – | nije bio potreban: mrlja grinje (472 px) nije mnogo veća od grinje (~415 px) |
| **LoG** (σ = 6, 8, 10), kao osobina mrlje | – | – | – | među mrljama koje prođu filter razdvaja grinju od lažnih slabo (0,54–0,60; 0,5 = slučajno) |
| **Lab**: a* uz HSV / a* umjesto H | HSV + a* | 28 | 0,75 | po pikselu a* razdvaja grinju od tijela bolje od H (0,90 prema 0,86), ali u maski ne: lažne mrlje su dijelovi tijela iste boje; a* umjesto H: 22/30, 1,48 |
| **uklanjanje odsjaja** (white top-hat na V, S < 60, `cv2.inpaint`) | 9 px, prag 30 | 29 | 0,75 | grinja postane malo okruglija (okruglost 0,44 → 0,49), ali pokrivenost ostaje 77 %: odsjaj nije glavni razlog nepotpune maske |
| **drugi opseg boje** (percentili piksela grinje, sa i bez odsjaja) | sadašnji opseg | 29 | 0,73 | vidi tabelu ispod |

**Opseg boje** (bez uklanjanja odsjaja, sadašnji filter oblika):

| opseg | pokrivenost grinje | mrlja grinje (medijan) | grinja prolazi | lažni po slici |
|---|---|---|---|---|
| 15.–85. percentil | 20 % | 80 px | 4 | 0,08 |
| 10.–90. | 49 % | 268 px | 18 | 0,52 |
| **sadašnji (#51, #52)** | **77 %** | **472 px** | **29** | **0,73** |
| 5.–95. | 80 % | 657 px | 27 | 1,13 |
| 2,5.–97,5. | 96 % | 1351 px | 19 | 1,08 |
| 1.–99. | 100 % | 5148 px | 11 | 1,13 |

Uži opseg uhvati samo dijelove grinje (mrlja se rascjepka ispod 200 px), a širi pokrije cijelu
grinju, ali je spoji sa okolnim tijelom iste boje u veliku nepravilnu mrlju (lažne mrlje tada
postanu nepravilnije, ali i grinja). Sadašnji opseg je između: zadrži najviše grinja.

### Zaključak

- **Ništa se ne ugrađuje u masku kandidata**: nijedna postavka (black-hat, Lab, odsjaj, opseg boje,
  strožiji oblik) nema manje lažnih kandidata, a da zadrži 29/30 grinja.
- Razlog je isti za sve metode: lažne mrlje su **dijelovi tijela iste boje kao grinja**, a grinja
  je u maski nepravilna jer nije jednobojna i dodiruje tijelo. Obrada boje i lokalnog kontrasta ih
  ne razdvaja bez gubitka grinja.
- **Kompromisi** (gubitak grinja za manje lažnih), materijal za evaluaciju na val dijelu (#66):

| postavka | grinja prolazi | najveća = grinja | lažni po slici |
|---|---|---|---|
| sadašnje | 29 | 22 | 0,73 |
| odsjaj (9 px, prag 30) + odnos osa ≤ 2,5 | 28 | 22 | 0,63 |
| odsjaj (9 px, prag 20 ili 13 px, prag 30) + odnos osa ≤ 2,0 | 26 | 21–22 | 0,47 |
| bez odsjaja, odnos osa ≤ 2,0 | 23 | 19 | 0,38 |

- Uz strožiji filter oblika uklanjanje odsjaja pomaže (26 umjesto 23 grinje), jer su grinje
  bez odsjaja okruglije.
- Među mrljama koje prođu filter grinju od lažnih najbolje razdvajaju **odnos osa** (0,74; grinja
  je okruglija) i **prosječni black-hat** (0,73; grinja je manje lokalno tamna). Mogu biti osobine
  za fuziju, ali ne i tvrdi filter.
- U kodu ostaju (sa testovima): `ukloni_odsjaj`, parametar `uslov` u `maska_kandidata`,
  `min_okruglost` u filteru oblika i `procjena_oznaka` (mjerenje na označenim slikama), da se
  kompromis u #66 može uključiti parametrom.

### Ograničenja

- 30 grinja i 30 slika sa polenom (train); razlika od 0,1 lažnog po slici je samo 6 mrlja, a jedna
  grinja je 3 %, pa su male razlike na granici slučajnosti.
- Izbor između više od 200 postavki na istih 60 slika je blago optimističan; konačna provjera je na
  val dijelu (#66).

## 8. Poboljšanje klasične grane: boja iz podataka i skor mrlje

Istraživanje #92: `notebooks/92_poboljsanje_klasicne_grane.ipynb`, funkcije u `varoa.klasicno.boja`
(`histereza`, `popuni_rupe`), `varoa.klasicno.histogram_boje`, `varoa.klasicno.skor_mrlje` i
`varoa.klasicno.procjena_oznaka` (`kvalitet_grinja`, `lazne_mrlje`), rezultati u
`results/klasicno_histereza_train.csv`, `klasicno_histogram_boje_train.csv`,
`klasicno_morfologija_train.csv`, `klasicno_skor_train.csv` i `klasicno_skor_val.csv`.

**Polazište** (dijagnoza grešaka na val dijelu u #66): od 88 promašenih varoa nijedna nije promašena
zato što maska ne vidi boju, nego zato što je maska uhvati samo djelimično – 54 mrlje su premale, 34
neokrugle ili izdužene. Pravougaoni opseg boje ("kutija", sekcija 5) ima dvije greške istovremeno:
svijetla, zasićena sredina grinje ispadne (S iznad 120), a tamni, manje zasićeni dio tijela oko
grinje uđe, pa se grinja spoji sa tijelom. Sa filterom oblika iz #66 (300 px, odnos osa 1,8,
okruglost 0,4) prolazi samo 11 od 30 grinja iz #51.

**Pitanje:** koliko se klasična grana može poboljšati ako se granice boje i oblika određuju iz
podataka umjesto pojedinačnim pragovima po kanalu i po osobini?

**Podaci:** 100 train slika sa grinjom označenih alatom iz #51 (101 grinja; ranijih 30 + 70 novih),
30 slika sa polenom iz #51 i 200 nasumičnih train slika bez varoe (seed 42). U koraku 4 i sve train
slike bez varoe (3672). Val dio se koristi samo za izbor praga skora i maske, a test se ne dira.

**Mjere maske** (koraci 1–3, train):

- **dobro pokrivena grinja:** maska pokrije ≥ 70 % elipse oznake, a mrlje koje je dodiruju nisu veće
  od 2 × elipse;
- **spojena:** mrlje oko grinje veće od 2 × elipse (grinja se spojila sa tijelom);
- **lažne / slika:** mrlje ≥ 150 px po slici na 230 slika bez varoe (prije filtera oblika).

Dalje idu maske sa više dobro pokrivenih grinja od sadašnje maske i najviše 5 % više lažnih mrlja.

### Korak 1: histereza boje

Jezgro (uski opseg) + širi opseg koji ulazi u masku samo ako je povezan sa jezgrom, kao kod Canny
detektora: 3 jezgra × 4 šira opsega i svaki opseg sam (19 maski).

| maska | dobro pokrivene (od 101) | spojene | lažne / slika |
|---|---|---|---|
| **sadašnja (kutija)** | **42** | **23** | **0,935** |
| S do 150 | 47 | 25 | 0,943 |
| sadašnja + 2,5.–97,5. percentil (histereza) | 41 | 51 | 1,704 |
| 2,5.–97,5. percentil (bez histereze) | 41 | 51 | 1,704 |
| S 45–150, V od 40 | 32 | 62 | 1,909 |
| 1.–99. percentil | 6 | 94 | 2,278 |

**Histereza ne pomaže:** svaka maska sa histerezom daje (skoro) iste brojeve kao sam širi opseg,
jer na tijelu pčele ima piksela boje jezgra svuda, pa širi opseg "izraste" i iz njih. Svako širenje
kutije spoji više grinja sa tijelom; jedino S do 150 malo pomaže.

### Korak 2: granice boje iz podataka (omjer histograma)

Za svaku kombinaciju boje (3D histogram, 16 nivoa po kanalu, 4096 polja; Laplaceovo izglađivanje)
izračuna se koliko je puta češća na označenim grinjama nego na tijelu pčele (histogram
backprojection, kao `cv2.calcBackProject`, sa omjerom dva histograma). Maska: log10 omjera ≥ prag,
pa ista morfologija i presjek sa tijelom. Prostor boje HSV i Lab, 9 pragova, sa i bez popunjavanja
rupa. Mjereno **5-strukom unakrsnom provjerom po slikama** (histogram iz 4 grupe slika, mjerenje na
petoj), pa nijedna grinja nije mjerena modelom koji ju je vidio.

| maska | dobro pokrivene | spojene | lažne / slika |
|---|---|---|---|
| sadašnja (kutija) | 42 | 23 | 0,935 |
| **LAB omjer ≥ 0** | **69** | 8 | 0,870 |
| HSV omjer ≥ 0,5 | 65 | 6 | 0,600 |
| LAB omjer ≥ 0,25 | 63 | 3 | 0,578 |
| LAB omjer ≥ 0,5 | 56 | 3 | 0,478 |
| HSV omjer ≥ 0,75 | 53 | 0 | 0,252 |

**Omjer histograma je ključni pomak:** gleda sva tri kanala zajedno, pa svijetla zasićena sredina
grinje ulazi, a tamno tijelo iste nijanse ne. Više dobro pokrivenih grinja, skoro bez spajanja sa
tijelom i sa manje lažnih mrlja. **Popunjavanje rupa ne mijenja rezultat:** nova maska nema rupa, a
kod kutije je "rupa" najčešće otvoreni srp, ne zatvorena rupa (sadašnja maska: pokrivenost 0,76 →
0,81, ali dobro pokrivenih i dalje 42).

### Korak 3: morfologija

Otvaranje 3 / 5 / 7 / 9 px, sa i bez razdvajanja spojenih mrlja watershedom (`razdvoji_mrlje`, #90).

- **Razdvajanje siječe i grinje** (LAB omjer ≥ 0, otvaranje 5: 69 → 46 dobro pokrivenih), pa se ne koristi.
- Za LAB omjer ≥ 0 je najbolje otvaranje 5; za strožije maske 3 px (već su čiste, pa jače otvaranje
  odsiječe rub grinje). Veće otvaranje uvijek smanji lažne mrlje, ali uz gubitak grinja.
- U korak 4 ide 8 maski sa Pareto fronta (nijedna druga nema i više dobro pokrivenih grinja i manje
  lažnih mrlja) i sadašnja maska.

### Korak 4: skor mrlje

Umjesto tri pravila oblika (mrlja ispadne čim jedno malo padne) svaka mrlja dobije skor od 0 do 1:
logistička regresija (standardizovane osobine, balansirane klase) nad 8 osobina – površina (log i
njen kvadrat), odnos osa, okruglost, konveksnost, debljina (najveća udaljenost od ruba), prosječan
omjer boje u mrlji i kontrast omjera prema prstenu od 5 px oko mrlje. Primjeri: mrlja koja najviše
prekriva označenu grinju naspram svih ostalih mrlja (na označenim slikama i na svih 3672 train slike
bez varoe). **Skor slike** = najveći skor njenih mrlja (0 ako mrlja nema); "varoa" ako je skor ≥ prag.

| maska | AUC slika, train (unakrsno) | AUC slika, val | najbolji prag (val) | P | R | F0.5 |
|---|---|---|---|---|---|---|
| LAB omjer ≥ 0, otv. 5 | 0,922 | 0,926 | 0,94 | 0,803 | 0,660 | 0,769 |
| LAB omjer ≥ 0,25, otv. 3 | 0,950 | 0,944 | 0,93 | 0,848 | 0,751 | 0,826 |
| HSV omjer ≥ 0,5, otv. 5 | 0,949 | 0,958 | 0,94 | 0,872 | 0,697 | 0,830 |
| **HSV omjer ≥ 0,75, otv. 3** | **0,961** | **0,965** | **0,98** | **0,964** | **0,573** | **0,848** |
| sadašnja (kutija) | 0,887 | 0,892 | 0,91 | 0,563 | 0,605 | 0,571 |

Prag po pravilu projekta (P ≥ 95 % uz najveći odziv, inače najveći F0.5); ostale maske u
`results/klasicno_skor_val.csv`. Train i val AUC su skoro isti, pa nema znakova pretjeranog
prilagođavanja trainu.

**Najveće težine:** površina (pozitivna) i njen kvadrat (negativan) – skor "voli" veličinu grinje, a
kažnjava i premale i prevelike mrlje – i prosječan omjer boje u mrlji. Ostale težine se razlikuju od
maske do maske, jer su osobine međusobno povezane (npr. okruglost i konveksnost), pa ih ne treba
tumačiti pojedinačno.

### Rezultat

| val dio (980 slika) | P | R | F0.5 | F1 | lažne uzbune |
|---|---|---|---|---|---|
| #66: kutija boje + 3 pravila oblika | 0,660 | 0,524 | 0,627 | 0,584 | 50 |
| **#92: HSV omjer ≥ 0,75, otvaranje 3, skor ≥ 0,98** | **0,964** | **0,573** | **0,848** | 0,719 | **4** |

- **P ≥ 95 % je prvi put dostignut** (u #66 nije bio dostižan ni sa jednom postavkom), uz malo veći odziv.
- Poboljšanje dolazi uglavnom od **maske boje** (korak 2): ista kutija sa skorom ima AUC 0,892, a nova
  maska 0,965. Skor "dovrši posao" kad maska više ne rascjepka grinju i ne spaja je sa tijelom.
- Isti skor uz prag 0,9 daje P 0,84 i R 0,83: za fuziju (#60) je koristan cijeli raspon skora, ne
  samo izabrani prag.

**Šta je ovdje "klasično", a šta naučeno:** cijeli niz (normalizacija, maska tijela, uklanjanje
odsjaja, prag na mapi boje, morfologija, mrlje, osobine oblika) je klasična obrada slike. Iz oznaka
se računaju samo brojevi u tom nizu – kao i ranije (opseg boje u #51 su percentili označenih piksela,
pragovi oblika u #66 izabrani na val dijelu), samo detaljnije: tabela omjera boje umjesto 6 granica
kutije i težine 8 ručno definisanih osobina umjesto tri praga. Za razliku od CNN-a, koji iz sirovih
piksela sam uči šta gleda (~11 miliona parametara), ovdje su osobine definisane ručno, a model ima
4096 + 8 brojeva i može se objasniti (mapa omjera boje, težine osobina).

**Naučeni model** (histogram boje, maska, težine skora i prag) je u
`putanje.modeli/klasicno_model.json`, **van repoa** kao i CNN modeli: pravi ga notebook 92 iz
lokalnih oznaka (#51), a razmjenjuje se kao CNN modeli. `skor_mrlje.skor_slike` radi cijeli niz za
jednu originalnu sliku iz tog modela.

### Ograničenja

- Preciznost 0,964 počiva na 4 lažne uzbune: jedna-dvije više i P pada ispod 95 %. Prag 0,98 je
  visok, pa test može dati nešto slabiji rezultat.
- Na val dijelu se biralo između 9 maski × 95 pragova, pa je val rezultat blago optimističan;
  pošten broj daje test, jednom, u #66.
- Model boje i skora je naučen na 101 grinji sa 100 slika; mjere na trainu su iz unakrsne provjere.
- Dio mrlja i dalje "curi" u tijelo preko tankih mostova (izrezi u notebooku); morfologija to ne
  rješava bez gubitka grinja.

## 9. Evaluacija klasične grane na val i test dijelu

Issue #66: `notebooks/66_klasicna_grana.ipynb`, `varoa.klasicno.evaluacija` (`skorovi_dijela`,
`metrike_skora`), rezultati u `results/klasicno_metrike.csv`.

**Pitanje:** koliko dobro klasična obrada slike (boja i oblik) sama prepoznaje varou?

**Metoda:** model iz #92 (sekcija 8) – HSV omjer boje ≥ 0,75, otvaranje 3 px, skor mrlje
(logistička regresija nad osobinama oblika i boje), skor slike = najveći skor mrlje; "varoa" ako je
skor slike ≥ 0,98. Maska, model i prag su izabrani na val dijelu u #92; ovdje se ništa ne bira. Za
poređenje: prvobitna metoda iz #66 – pravougaoni opseg boje (H 138–173, S 60–120, V 66–198, uklanjanje
odsjaja) i pravila oblika izabrana mrežom postavki na val dijelu (površina ≥ 300 px, odnos osa ≤ 1,8,
okruglost ≥ 0,4), "varoa" ako je bar jedan kandidat. Test je pokrenut **jednom**, za obje metode.

### Rezultati

| dio | metoda | P | R | F0.5 | F1 | tp | fp | fn | tn | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| val | skor (#92) | 0,964 | 0,573 | 0,848 | 0,719 | 106 | 4 | 79 | 791 | 0,965 |
| val | pravila (#66) | 0,660 | 0,524 | 0,627 | 0,584 | 97 | 50 | 88 | 745 | – |
| **test** | **skor (#92)** | **1,000** | **0,544** | **0,856** | 0,705 | 99 | **0** | 83 | 797 | **0,970** |
| test | pravila (#66) | 0,596 | 0,495 | 0,573 | 0,541 | 90 | 61 | 92 | 736 | – |

- Na testu (979 slika, 182 sa varoom) klasična grana nema **nijednu lažnu uzbunu** i nađe 54 % varoa;
  F0.5 0,856 je isti kao na val dijelu (0,848), a AUC 0,970 (val 0,965) – rezultat sa val dijela se
  potvrdio, bez znakova pretjeranog prilagođavanja izboru na val dijelu.
- Prvobitna metoda na testu ima 61 lažnu uzbunu (P 0,596): poboljšanje iz #92 se potvrdilo i na testu.
- Preciznost 1,000 ne znači da lažnih uzbuna nikad nema: na val dijelu ih je bilo 4 od 795 slika bez
  varoe, pa se i na novim slikama mogu očekivati rijetke lažne uzbune.

**Skor na nekoliko pragova (test, samo informacija – prag se ne mijenja poslije testa):**

| prag | P | R | F0.5 | fp | fn |
|---|---|---|---|---|---|
| 0,50 | 0,486 | 0,956 | 0,539 | 184 | 8 |
| 0,70 | 0,618 | 0,934 | 0,663 | 105 | 12 |
| 0,80 | 0,708 | 0,918 | 0,742 | 69 | 15 |
| 0,90 | 0,844 | 0,835 | 0,843 | 28 | 30 |
| 0,95 | 0,957 | 0,736 | 0,903 | 6 | 48 |
| **0,98** (izabran na val) | **1,000** | **0,544** | **0,856** | **0** | **83** |

Prag 0,95 bi na testu dao veći F0.5 (0,903), ali je prag izabran na val dijelu prije testa (pravilo
P ≥ 95 % uz najveći odziv) i ne mijenja se na osnovu testa. Za fuziju (#60) je koristan cijeli raspon:
skor slike je broj 0–1, a ne samo odluka "da/ne".

### Najčešće greške (val dio)

Izrezi po slici (slika, mapa omjera boje, maska, mrlje sa skorom) su lokalni (`putanje.rezultati/66_klasicno/`).

**Promašene varoe (79): maska nađe grinju, ali skor ostane ispod praga.**

- Ni kod jedne promašene varoe razlog nije "nema mrlja": mrlja na grinji postoji, ali je njen skor ispod 0,98.
- Većina je blizu praga: 30 ima skor 0,95–0,98, 17 između 0,9 i 0,95, 12 između 0,8 i 0,9, 12 između
  0,5 i 0,8, a samo 8 ispod 0,5. Glavni razlog promašaja je visok prag, koji pravilo P ≥ 95 % traži.
- Najbolja mrlja promašenih varoa je manja (medijan 249 naspram 370 px kod pogođenih), manje okrugla
  (0,56 naspram 0,70), tanja (debljina 7,0 naspram 8,8 px) i slabije boje grinje (omjer 1,44 naspram 1,70).
- Na izrezima se vide tri tipa: **mala ili djelimično vidljiva grinja** (na rubu zatka, između
  segmenata), **grinja ispod krila ili zamućena** (blijeđa, pa slabija boja i nepravilna mrlja) i
  **grinja na prsima** (dlakava, tamna okolina, pa se mrlja ponekad spoji sa okolinom).

**Lažne uzbune (4): sve imaju skor 0,99.** Na sve četiri slike pčela ima izrazito roze/ljubičast ton
cijelog tijela (osvjetljenje ili kamera), pa je dio zatka ili prsa iste boje kao grinja i okruglog
oblika. Nekoliko od tih mrlja izgleda slično grinji, pa ih vrijedi provjeriti u #59 (provjera oznaka).

### Ograničenja

- Odziv je oko 55 %: klasična grana sama propusti skoro polovinu varoa (uz prag izabran za visoku
  preciznost); niži prag daje veći odziv uz više lažnih uzbuna (tabela iznad).
- Greške su opisane na val dijelu; na testu su samo prebrojane.
- Model (#92) je naučen na 101 grinji sa 100 train slika; roze/ljubičast ton pčele je slabo zastupljen.

## 10. Fuzija: CNN i klasična grana (#60)

Analiza: `notebooks/60_fuzija.ipynb`, brojevi u `results/fuzija_*.csv`. Sve na **val** dijelu;
test se koristi jednom, na kraju, zajedno za CNN i fuziju.

**Ulaz za svaku sliku:** vjerovatnoća varoe iz CNN-a (`p_cnn`, prag 0,7206 iz #86) i skor klasične
grane (`skor_klasicno`, #92). Tabele se spajaju po imenu slike.

**Zašto ne samo "obje grane moraju reći da":** CNN na val dijelu nema nijednu grešku, pa pravilo
"uzbuna samo kad se obje slože" na val dijelu može samo izgubiti varoe. Sa pragom klasične grane
0,98 (#96) izgubilo bi 79 od 185. Vrijednost fuzije nije u boljem broju na ovom skupu, nego u
sigurnosti na novim slikama (druga kamera, svjetlo) i u tome što klasična grana pokazuje gdje je grinja.

**Odluka sa tri odgovora (varijanta B):**
- obje grane kažu varoa → **varoa**
- obje kažu ne → **nema varoe**
- ne slažu se → **provjeri ručno**

Prag klasične grane u fuziji bira se na val dijelu tako da je ručnih provjera najmanje: **0,93**
(`prag_slaganja`). Opcija **"siguran CNN"**: ako je `p_cnn ≥ 0,95`, odgovor je "varoa" i kad klasika
kaže ne (samo u tom smjeru).

| varijanta | varoa tačno | nema tačno | lažne uzbune | promašene | provjeri ručno |
|---|---|---|---|---|---|
| B | 148 | 775 | 0 | 0 | 57 (5,8 %) |
| B + CNN ≥ 0,95 | 181 | 775 | 0 | 0 | 24 (2,4 %) |

Sve automatske odluke na val dijelu su tačne. Ako se "provjeri ručno" računa kao "nema varoe",
B ima P = 1,000 i R = 0,800, a B + CNN ≥ 0,95 ima P = 1,000 i R = 0,978.

**Pregled 57 slika "provjeri ručno":**
- **37 sa varoom (CNN da, klasika ne):** grinja je vidljiva; skor klasike je najčešće 0,6–0,92
  (medijan 0,77), tj. odmah ispod praga. Uzroci: grinja na prsima (tamna, dlakava podloga),
  grinja ispod krila (rozikasta, mutna), mala ili zamućena grinja.
- **20 bez varoe (klasika da, CNN ne):** grinje nema, CNN ≤ 0,02. Klasiku zavara rozi/magenta ton
  trbuha (balans boje) i ljubičast odsjaj krila u pokretu.
- Oznake u datasetu na ovim slikama izgledaju tačno.

**Ograničenja:**
- Prag 0,93 i pravilo "siguran CNN" izabrani su na val dijelu, uz pregled tih slika, pa su
  brojevi iznad optimistični. Pošten broj daje test.
- Na val dijelu CNN je uvijek u pravu, pa val uvijek "preporučuje" da se sluša CNN. Pravilo
  "siguran CNN" se zato uključuje u interfejsu tek nakon provjere na slikama iz naše košnice (v0.6):
  tamo CNN može biti siguran i pogrešan, a baš tada klasična grana treba da kaže "provjeri".

## 11. Konačna evaluacija na test dijelu (#107)

Test dio (979 slika, 182 sa varoom) pokrenut je **jednom**, sa pragovima izabranim na val dijelu
prije testa: CNN 0,7206 (iz modela), klasika sama 0,98, klasika u fuziji 0,93, "siguran CNN" 0,95.
Kod je pushan prije pokretanja testa; poslije testa ništa nije mijenjano.

| varijanta | val P / R | test P / R | test lažne uzbune | test provjeri ručno |
|---|---|---|---|---|
| samo CNN | 1,000 / 1,000 | 0,994 / 0,984 | 1 | – |
| samo klasično (#96) | 0,964 / 0,573 | 1,000 / 0,544 | 0 | – |
| fuzija B | 1,000 / 0,800 | 0,993 / 0,791 | 1 | 51 (5,2%) |
| fuzija B + CNN ≥ 0,95 | 1,000 / 0,978 | 0,994 / 0,978 | 1 | 17 (1,7%) |

Kod fuzije se "provjeri ručno" računa kao "nema varoe", pa je odziv donja granica.
Rezultati su u `results/cnn_metrike_test.csv` i `results/fuzija_varijante_test.csv`.

**Test potvrđuje val:** pad je mali kod svih varijanti, pa izbori pragova na val dijelu nisu
bili slučajni.

**Pregled grešaka (poslije testa, bez izmjena):** CNN griješi na 4 slike, a na sve 4 se klasična
grana slaže s njim, pa ih fuzija ne može popraviti.
- Lažna uzbuna (CNN 0,93, klasika 0,95): na zatku je tamnocrvena ovalna mrlja koja izgleda kao
  grinja – vjerovatno greška u oznaci (vidi Tačnost oznaka u `dataset.md`, ~1% upitnih).
- 3 promašene varoe (CNN 0,00–0,19, klasika 0,76–0,89): grinja nije jasno vidljiva – mutna,
  ispod krila ili stopljena s bojom pčele. Klasika reaguje na boju, ali ispod praga 0,93;
  sa nižim pragom te slike bi išle na ručnu provjeru umjesto da budu promašene. Prag nije
  mijenjan jer je izabran prije testa.

## 12. Naše slike iz košnice i BeeAlarmed – mjerenje razlika (#99)

Analiza: `notebooks/99_kosnica_razlike.ipynb`, funkcije u `varoa.kosnica.razlike`, alat
`python -m varoa.kosnica.klikovi`; brojevi u `results/kosnica_razlike.csv`, `kosnica_balans.csv` i
`kosnica_ciljni_format.csv`. Slike iz košnice, klikovi i tabele sa imenima su lokalni.

**Pitanje:** modeli (CNN #86, klasična grana #92) su naučeni samo na BeeAlarmed slikama. Koliko se naše
slike iz košnice razlikuju od njih i na šta treba dovesti izrez pčele da bi bio "kao BeeAlarmed"?

**Podaci:**
- **naše:** zajednički uzorak (50 slika iz 3 košnice i 4 dana, jutro 07–12 h); izmjerene su sve cijele
  pčele – 122 pčele sa 45 slika – sa 4 klika (vrh glave, vrh zatka, dvije tačke na najširem dijelu);
- **BeeAlarmed:** 500 nasumičnih train slika (seed 42), elipsa iz maske tijela (`klasicno.tijelo`);
  provjera na 20 slika izmjerenih i klikovima.

**Mjere** (za svaku pčelu, iz elipse tijela): dužina i širina tijela, nagib ose od vertikale,
pozadina (boja i raspon u prstenu oko tijela), svjetlo i balans boje (V, R/G, B/G), boja tijela
(medijan H, S, V u elipsi smanjenoj na 70 %) i oštrina (varijansa Laplasijana na istoj skali, dužina
tijela 200 px).

### Rezultati

| mjera (medijan) | BeeAlarmed | naše |
|---|---|---|
| dužina tijela (px) | 210 | 511 |
| širina tijela (px) | 66 | 164 |
| nagib ose od vertikale | 3° (glava gore na 20/20) | 36° (sve strane) |
| pozadina (R, G, B) | 133, 214, 180 – zelena, V 220 | 122, 97, 62 – drvo, V 124 |
| tijelo (H, S, V) | 129, 59, 111 | 17, 108, 64 |
| oštrina (na istoj skali) | 85 | 28 |

Raspon (10.–90. percentil) i medijani po košnici i danu su u `results/kosnica_razlike.csv`; košnice i
dani se međusobno razlikuju malo (dužina 499–517 px, svjetlina pozadine 110–129), mnogo manje nego od
BeeAlarmed.

- **Veličina:** naša pčela je ~2,4 puta veća; za BeeAlarmed format (150 × 300, dužina tijela 70 %
  visine) izrez se umanjuje ~0,41 puta, a prozor oko pčele u originalu je ~365 × 729 px.
- **Orijentacija:** BeeAlarmed pčele su uspravne, glava gore; naše su okrenute u svim smjerovima.
- **Pozadina i svjetlo:** BeeAlarmed pozadina je svijetla zelena, naša tamnije žuto-smeđe drvo.
- **Oštrina:** naše pčele su ~3 puta mutnije i kad se svedu na istu veličinu (umanjenje inače
  izoštrava) – mogući uzrok grešaka oba modela na našim slikama.
- **Provjera automatske elipse** (20 BeeAlarmed slika): dužina se slaže sa klikovima (omjer 1,00),
  ugao do 2°, a širinu maska precjenjuje 1,6 puta (noge, krila) – ispravljeno faktorom u poređenju.

### Balans boje

Balans je računat na cijeloj slici iz košnice, a boja tijela poređena sa BeeAlarmed (Bhattacharyya
udaljenost 3D HSV histograma; 0 = iste raspodjele, 1 = bez preklapanja):

| balans | razlika boje tijela | tijelo (H, S, V) |
|---|---|---|
| bez | 0,782 | 17, 105, 65 |
| sivi svijet | 0,789 | 110, 54, 57 |
| **bijela tačka** | **0,710** | 17, 85, 72 |
| BeeAlarmed (cilj) | 0 | 132, 58, 108 |

Bijela tačka je najbliža i izgleda najprirodnije; sivi svijet daje drvetu plavo-sivi ton (pretpostavka
"prosjek slike je siv" ne važi kad je skoro cijela slika žuto drvo). Nijedan balans ne dovodi boju
blizu BeeAlarmed: ljubičasto-plavi ton BeeAlarmed tijela je osobina njihove kamere, a balans samo
neutrališe našu.

### Ciljni format izreza (ulaz za #100 i #101)

- umanjiti tako da je dužina tijela **210 px** na slici **150 × 300** (faktor ~0,41 za naše pčele);
- **zarotirati** pčelu uspravno, glava gore;
- **pozadina** BeeAlarmed boje (133, 214, 180);
- boja: **bijela tačka**; razmotriti i normalizaciju kao u klasičnoj grani (prema boji pozadine),
  jer balans sam ne dovodi boju blizu BeeAlarmed;
- oštrina se ne može vratiti – ostaje kao rizik za #105.

### Ograničenja

- samo jutarnje slike (07–12 h), 3 košnice i 4 dana;
- smjer glave naših pčela nije mjeren (glava i zadak nisu uvijek kliknuti istim redom); ostale mjere
  od toga ne zavise;
- markirane pčele (obojena tačka na prsima) nisu bilježene pojedinačno; pri pregledu nijedna oznaka
  nije bila crvena ni roza, pa ne bi trebale zbuniti klasičnu granu;
- "najbliže BeeAlarmed" nije nužno "tačnije": naše pčele mogu i stvarno biti tamnije.

## 13. Izdvajanje pčela iz slike košnice (#100)

Prvi korak interfejsa: iz slike ulaza u košnicu (4608 × 2592, drvena podloga, više pčela) pronaći
pojedinačne pčele i izrezati ih. Kod: `varoa.kosnica.izdvajanje.izdvoji_pcele(slika) -> list[Izrez]`,
parametri u `configs/kosnica.yaml`. Osnova je arhivski kod iz v0.2 (`arhiva-klasicna-obrada`), sveden na
jednu sliku i proširen koracima 3–4 i 7–8. Detekcija radi na 4× smanjenoj slici.

### Postupak

1. **Pozadina** – morfološko zatvaranje diskom širim od pčele (0,35 × dužina): tamne pčele nestanu,
   ostaje drvo sa sjenama i sunčevim mrljama.
2. **Relativno tamnjenje** `(pozadina − slika) / pozadina` – otporno na sjenu (u sjeni su i drvo i pčela
   tamniji). Pčele imaju 0,4–0,8, sjene i šare drveta 0,1–0,2.
3. **Gaussovo zamućenje mape** (σ = 0,02 × dužina) – svijetle pruge se izmiješaju sa tamnim (pčela postaje
   puna), noge i antene padnu ispod praga.
4. **Prag sa histerezom** (0,25 / 0,40) – mrlja se širi do niskog praga, ali ostaje samo ako negdje
   prelazi visok (šum drveta i blage sjene ispadaju).
5. **Uklanjanje ravnih struktura** – otvaranje vertikalnom i horizontalnom linijom dužine 1,5 × dužina
   pčele: prorezi uz letvice, traka ulaza i rubovi poda se izdvoje i oduzmu, pa se pčele koje ih dodiruju
   odvoje od njih.
6. **Morfologija** – zatvaranje (spaja pruge) → popunjavanje rupa → otvaranje (noge). Redoslijed je
   bitan: otvaranje prije zatvaranja raspada pčelu na komade, a jače otvaranje (0,08) sječe pčelu na struku.
7. **Osobine mrlje** iz momenata (dužina i širina ekvivalentne elipse, ugao ose), solidnost, površina,
   **oštrina** (varijansa Laplasijana unutar tijela, na izrezu skaliranom na 200 px) i **udio prstena oko
   mrlje na uklonjenoj strukturi** (odsječena pčela).
8. **Razlog odbacivanja**, prvi koji se poklopi:
   `rub` (dodiruje rub slike ili udio uz strukturu > 0,12) → `premala` (< 0,5 očekivane površine) →
   `izduzena` (širina/dužina < 0,3) → `spojene` (površina > 2,3, dužina > 1,5 D, širina > 1,0 D,
   solidnost < 0,6 ili širina/dužina > 0,8) → `mutna` (oštrina < 31). Ostalo je dobra pčela.

Izrez nosi sliku (okvir + 10 % margine), masku tijela, okvir u originalnoj slici i ugao ose tijela prema
vertikali (0–180°, 0 = uspravno; isti zapis kao u #99) – ulaz za prevođenje u BeeAlarmed format (#101).

### Uzorak i rezultat

Zajednički uzorak: 50 slika iz 3 košnice / 4 dana (po ~6 iz svakog foldera, ravnomjerno po vremenu,
bez prvih i zadnjih 5 % snimka), ručno izbrojano 113 cijelih pčela (`results/kosnica_izdvajanje_uzorak.csv`):

| košnica, dan | slika | ručno | dobre | spojene | mutna |
|---|---|---|---|---|---|
| Košnica 1, 01.08. | 13 | 53 | 23 | 6 | 6 |
| Košnica 1, 31.08. | 14 | 23 | 9 | 2 | 11 |
| Košnica 6, 28.07. | 10 | 16 | 7 | 0 | 1 |
| Košnica 7, 07.08. | 13 | 21 | 7 | 1 | 6 |
| **ukupno** | **50** | **113** | **46** | **9** | **24** |

Ručni pregled 46 dobrih izreza: **33 cijele, oštre, pojedinačne pčele**, 8 cijelih pojedinačnih ali
mekših, 5 problematičnih (odraz u staklu, komad letvice u masci, djelimično u traci ulaza, 2 × maska samo
na dijelu pčele). **Nijedan izrez nema dvije pčele.** Na praznim slikama nema nijedne dobre mrlje.

Testovi (`tests/test_izdvajanje.py`, umjetne slike): jedna pčela (dužina i ugao), prazna slika,
sjena, ukrštene pčele, pčela na rubu, prorez uz letvicu, mutna pčela. Test ukrštenih pčela je otkrio
pravilo koje je falilo (širina/dužina > 0,8).

### Ograničenja

- Pragovi (oštrina 31, udio uz strukturu 0,12, granice oblika) izabrani su **na istom uzorku** na kojem
  su prijavljeni rezultati – nema posebnog test dijela, pa su brojevi optimistični. Provjera na novim
  slikama je #105.
- "Mutno" je relativno prema našim slikama: u #99 je medijan oštrine naših pčela 28, a BeeAlarmed 85
  (ista mjera, pčela na 200 px). Prag 31 izbacuje izrazito mutne među našima; i "dobre" su u prosjeku
  mekše od BeeAlarmed, što ostaje rizik za #105.
- Kao dobre se izdvaja 46 od 113 ručno izbrojanih pčela (41 %), od toga 41 stvarno cijela pojedinačna
  (36 %): namjerno strogo (bolje manje pčela nego pogrešne). Najviše se gubi na spojenim pčelama,
  na pčelama uz ulaz (rub) i u mekšem folderu (Košnica 1, 31.08.).
- Svijetle pčele (Košnica 6) mogu imati usku masku (prag uhvati samo tamne pruge) → "izduzena".
- Sve slike su jutarnje (07–12 h); markirane pčele su u uzorku, folder sa markiranim nije.
- Uklanjanje ravnih struktura pretpostavlja kameru poravnatu sa košnicom (vertikalne i horizontalne letvice).

## 14. Analiza jedne pčele za interfejs (#102)

Za svaku pčelu u BeeAlarmed formatu (150 × 300, izlaz #101) interfejs zove jednu funkciju, bez znanja o
treningu: `varoa.predikcija.analiziraj_pcelu(slika, modeli) -> Analiza`. Modeli se učitavaju jednom
(`ucitaj_modele`): CNN (`.pt` sa pragom iz evaluacije), model klasične grane (`klasicno_model.json`),
`configs/klasicno.yaml` i `configs/fuzija.yaml` (imena modela u `putanje.modeli`, prag klasične grane 0,93,
"siguran CNN" isključen).

`Analiza` sadrži: p_cnn, skor klasične grane, **odluku** (varoa / nema varoe / provjeri ručno), udio
tijela, `pogodna` (udio tijela ≥ 20 %) i kandidate klasične grane (skor i okvir svake mrlje, za prikaz
u #104). Odluka se računa istom funkcijom kao na val i test dijelu (`fuzija.odluka`), pa pravilo
postoji samo na jednom mjestu.

**Provjera** (`notebooks/102_analiza_pcele.ipynb`): na svih 980 val slika, jedna po jedna, ista odluka
kao `python -m varoa.fuzija --dio val` za **sve** slike (148 varoa / 775 nema / 57 provjeri ručno).
Skor klasične grane je identičan; p_cnn se razlikuje do 6·10⁻⁴, jer GPU (TF32) računa grupu od 64 slike
i jednu sliku malo drugačije – nijedna odluka se zbog toga nije promijenila.

Testovi (`tests/test_analiza_pcele.py`, netrenirani CNN i mali model klasične grane na umjetnim
slikama): sve četiri kombinacije odluke, kandidat oko "grinje", udio tijela i pogodnost, greška kad
CNN model nema prag, isti prag u `fuzija.yaml` i `fuzija.py`.

**Ograničenja:** funkcija pretpostavlja sliku u BeeAlarmed formatu – na izrezu iz košnice bez
prevođenja (#101) maska tijela klasične grane ne radi (oslanja se na zelenu pozadinu). Pravilo "siguran CNN" je isključeno: na testu smanjuje ručne provjere sa 51 na 17 (#107), ali se tada
za te slike vjeruje samo CNN-u. Na slikama iz košnice (#105, sekcija 17) preciznost pčela sa p_cnn ≥ 0,95
bila je 0,70, daleko ispod uslova P ≥ 0,95, pa pravilo ostaje isključeno (`prag_sigurnog_cnn: null` u `fuzija.yaml`).
## 15. Prevođenje izreza iz košnice u BeeAlarmed format (#101)

Izrez pčele iz slike košnice (`Izrez`, #100) treba dovesti na izgled slike na kojoj su modeli učeni:
150 × 300, pčela uspravno, dužina tijela 210 px, BeeAlarmed zelena pozadina (ciljni format iz #99).
Kod: `varoa.kosnica.prevodjenje.u_beealarmed(izrez, postavke, balans) -> Prevod`, parametri u
`configs/prevodjenje.yaml`, provjere u `notebooks/101_prevodjenje_izreza.ipynb`.

### Postupak

1. **Rotacija i skala** – jedna afina transformacija: osa tijela iz #100 uspravno, dužina
   `Izrez.duzina × 0,917` → 210 px, centar maske u centar slike. Korekcija 0,917 je medijan omjera dužine iz
   klikova (#99) i `Izrez.duzina` na 46 dobrih pčela uzorka (p10–p90: 0,85–1,07; maska iz #100 hvata i
   krila, pa je duža).
2. **Pozadina** – maska iz #100, bez proširenja, ivica omekšana Gaussom (σ = 2 px); van nje BeeAlarmed
   zelena (133, 214, 180).
3. **Drugi krug** – na prevedenoj slici (sada sa zelenom pozadinom) maska tijela klasične grane – ista mjera
   kao za BeeAlarmed u #99 (dužina = klikovi, ugao ±2°) – daje osu i dužinu tijela; ugao i skala se po njoj
   isprave i slika se prevede još jednom iz originala. Ispravka se preskače ako je veća od 45° ili mijenja
   dužinu više od 0,75–1,33 puta. Ugao iz #100 griješi u odnosu na klikove medijan 5°, ali kod 10 % pčela
   više od 27° (izvan ±15° rotacije iz treninga CNN-a); poslije drugog kruga osa je uspravna (medijan nagiba
   0,3°), a ispravka je primijenjena na 93 % pčela (medijan 2,2°, 90. percentil 6,8°).
4. Uz sliku se vraća **matrica** (tačka originalne slike košnice → tačka izlaza), da se kandidati mogu
   ucrtati na originalnu sliku (`u_original`, `okvir_u_original`).

### Šta je izmjereno i odbačeno

| korak | rezultat | odluka |
|---|---|---|
| smjer glave po prugama zatka (arhiva v0.2) | 56,7 % tačno na 500 BeeAlarmed slika (Wilson 53,6–59,7 %) | ne koristi se |
| smjer glave po obliku (veća polovina = zadak) | 45,5 % tačno | ne koristi se |
| pčela okrenuta za 180° (980 val slika) | ista odluka: CNN 99,7 %, klasična 98,5 %, fuzija 98,4 %; odziv 0,800 → 0,773 | smjer nije potreban |
| maska: #100 + 3 % / #100 / stroga | povratni test, fuzija ista: 70,5 / 70,4 / 69,5 % | #100 bez proširenja (jednostavnija; stroga ponekad odsiječe tijelo) |
| balans boje (bijela tačka cijele slike, #99) | povratni test: fuzija ista 68,3 % sa balansom, 92,8 % bez; naše pčele: nijedna promjena odluke | isključen |
| prenos boje tijela, srednja vrijednost i std (LAB / ab) | povratni test 71,0 / 65,9 %; uzbune na našim pčelama 19 / 25 (bez: 12) | isključen |
| pomak srednje boje tijela (ab / ab 50 % / lab) | val originali: fuzija 89,4 / 95,0 / 87,4 %, odziv 0,58 / 0,75 / 0,56 (bez: 0,80); naše uzbune 11 / 7 / 7 | isključen |

**Povratni test** (dijelovi 6–9): svaka val slika (oznaka varoe poznata) se izdvoji sa zelene pozadine,
uveća 2,2–2,7 puta, zarotira i zalijepi na komad praznog drveta iz naših slika; zatim cijeli lanac –
izdvajanje (#100) i prevođenje (#101) – i poređenje odluka sa originalom. Izdvoji se 953–957 od 980 pčela.
Konačnim postupkom fuzija ostaje ista na **93,5 %** slika (CNN 99,5 %, klasična 93,8 %). Oštrina se u
testu ne kvari, pa on mjeri samo štetu od prevođenja.

**Balans boje:** bijela tačka računata na komadu drveta jako pojača plavi kanal – pčele postanu
plavkasto-ljubičaste, a klasična grana nađe "varou" po krilima (238 novih lažnih uzbuna klasične grane na
957 slika). Na našim cijelim slikama najsvjetliji pikseli nisu drvo, pa je balans blag i ne mijenja
nijednu odluku – nema koristi, a postoji rizik.

**Boja tijela** je jedina mjera iz #99 koja ostaje van raspona BeeAlarmed (naše prevedene pčele: H 17, S 109, V 75;
BeeAlarmed: 129, 59, 111). Na 46 dobrih pčela uzorka klasična grana daje "varoa" za 12, CNN ni za jednu
(na tom uzorku nema vidljive varoe, pa su to lažne uzbune; varoa je rijetka, ali na našim slikama postoji, sekcija 17;
crvene mrlje su većinom na tijelu, ne na drvetu). Svaka ispravka boje koja smanji te uzbune istovremeno pomjeri i boju
prave grinje na BeeAlarmed pčelama, pa odziv pada: klasična grana prepoznaje varou po **apsolutnoj**
boji naučenoj na BeeAlarmed slikama. Razvlačenje rasipanja (std) dodatno pojača šum boje mutnih pčela.

### Ograničenja

- Prevođenje ne popravlja oštrinu: naše pčele su i poslije prevođenja mekše od BeeAlarmed (oštrina 48
  naspram 85).
- Klasična grana na prevedenim pčelama iz košnice daje mnogo lažnih uzbuna (12 od 46); to se ne rješava
  prevođenjem, nego klasičnom obradom razvijenom na našim slikama sa označenom varoom.
- U izrezu ostaje drvo između nogu i ispod krila (maska iz #100), a ponekad i komad letvice zalijepljen uz
  pčelu (ograničenje izdvajanja).
- Pčele sa obojenom markicom (označene matice) daju lažnu uzbunu klasične grane.

## 16. Interfejs (#103)

`varoa.interfejs.analiziraj_sliku(slika, modeli, nacin, siguran_cnn) -> list[Pcela]` spaja cijeli lanac:
izdvajanje (#100) → prevođenje (#101) → analiza (#102). Za svaku mrlju vraća izrez, a za dobre pčele i
prevedenu sliku i analizu; odbačene nose razlog. "Siguran CNN" pravi kopiju postavki fuzije, pa učitani
modeli ostaju isti za sljedeću sliku.

Tri načina ulaza:

- **`kosnica`** – slika ulaza u košnicu, više pčela: izdvajanje (#100), pa prevođenje svake dobre pčele.
- **`fotografija`** – jedna pčela na jednoličnoj pozadini, bilo koje veličine (`kosnica/fotografija.py`).
  Izdvajanje iz #100 tu ne radi (pretpostavlja drvo i pčelu od ~490 px), pa: boja pozadine je medijan
  rubova slike (LAB), pčela su pikseli čija je udaljenost boje od pozadine iznad Otsu praga, zatim
  zatvaranje i otvaranje, najveća mrlja i popunjene rupe; dužina i ugao se mjere iz te maske (momenti,
  isto kao u #100) i izrez ide kroz isto prevođenje (#101).
- **`beealarmed`** – već izrez 150 × 300 sa zelenom pozadinom: analiza bez izdvajanja i prevođenja.

Gradio aplikacija (`app/aplikacija.py`) je tanak sloj iznad te funkcije: radi lokalno (127.0.0.1, bez
javnog linka), prikazuje okvire na slici obojene po odluci, galeriju prevedenih pčela i tabelu. Od
odbačenih prikazuje samo mrlje veličine pčele (`pov_rel ≥ 0,5`); sitni ostaci letvica i trake ulaza
(~10 po slici na uzorku) se samo prebroje.

**Isprobano na pravim slikama:**

| slika | način | p_cnn | skor klasične | odluka |
|---|---|---|---|---|
| slika košnice 05 iz uzorka (#100) | košnica | – | – | 4 pčele: 3 nema varoe, 1 provjeri ručno; 3 odbačene |
| val slika sa varoom | BeeAlarmed izrez | 1,00 | 0,997 | varoa |
| fotografija pčele sa 2 grinje, siva pozadina | fotografija | 1,00 | 0,085 | provjeri ručno (sa "sigurnim CNN-om": varoa) |
| fotografija nakrivljene pčele sa grinjom, siva pozadina | BeeAlarmed izrez (pogrešan način) | 0,016 | 0,19 | nema varoe |
| ista | fotografija | 0,003 | 0,114 | nema varoe ✗ – bijeli predmet uz pčelu ušao u masku, pa osa i rotacija pogrešne |

Na fotografiji na kojoj je pčela cijela i sama na jednoličnoj pozadini CNN prepoznaje grinju poslije
prevođenja (p = 1,00), a klasična grana ne: grinje na tim slikama su jarko crveno-narandžaste, a klasična
grana prepoznaje varou po apsolutnoj boji naučenoj na BeeAlarmed (isto ograničenje kao na slikama iz košnice,
sekcija 15; #114) – fuzija daje "provjeri ručno", a ne "nema varoe". Na drugoj fotografiji pčela je odsječena
rubovima slike, a uz nju je bijeli predmet koji se po boji razlikuje od pozadine i uđe u masku; osa mrlje je
tada pogrešna, pčela se ne uspravi i grinja je promašena.

Test bez browsera (`tests/test_interfejs.py`, 7) zamjenjuje analizu lažnom funkcijom i provjerava tok:
analiza dobija prevedenu sliku 300 × 150 (ne sirovi isječak), odbačene pčele se ne analiziraju, BeeAlarmed
izrez preskače izdvajanje, fotografija dobija zelenu pozadinu, a ugao i dužina iz maske fotografije su
tačni (umjetna pčela pod 30°), nepoznat način javlja grešku, a "siguran CNN" ne mijenja učitane modele.

**Ograničenja:**

- Korekcija dužine u prevođenju (0,917, `prevodjenje.yaml`) je kalibrisana na maskama iz #100 na slikama
  košnice, ne na fotografijama; maska fotografije je drugačija (drugi prag, puna rezolucija), pa dužina
  pčele na prevedenoj fotografiji može odstupati od 210 px.
- Način "fotografija" pretpostavlja jednu cijelu pčelu i jednoličnu pozadinu: drugi predmet, sjena ili druga
  pčela koja se po boji razlikuje od pozadine uđu u masku i pokvare osu i dužinu (isprobana fotografija sa
  bijelim predmetom uz pčelu: grinja promašena). Pčela odsječena rubovima slike nije podržana.
- Na fotografijama je isprobano samo nekoliko slika; sistematska provjera je dio #105 (slike sa varoom iz
  drugih izvora).

## 17. Provjera na slikama iz košnice (#105)

Cijeli lanac (#103: izdvajanje → prevođenje → analiza) pokrenut je na slikama iz sve tri košnice. Kod:
`python -m varoa.kosnica.serija --folder <...> --korak 10` (svaka 10. slika iz svakog foldera; susjedni
kadrovi su skoro isti), sažetak u `varoa.kosnica.provjera` i `notebooks/105_provjera_kosnica.ipynb`, brojevi u
`results/kosnica_odluke_105.csv` i `results/kosnica_ocjene_105.csv`. Izrezi i tabele sa imenima slika su lokalni.

Folder `FajloviSaZelenimZutim` (markirane pčele) sadrži kopije slika iz `Slike6` i `Slike7` (isto ime, isti
rezultat), pa se ne broji. Slike sa istim imenom u `Slike6` i `Slike7` nisu kopije: svih 589 takvih parova daje
različit rezultat (dvije kamere u istoj sekundi).

### Odluke

| košnica, dan | slika | pčela | nema varoe | provjeri ručno | varoa |
|---|---|---|---|---|---|
| Košnica 1, 01.08. | 4869 | 7615 | 6481 | 1124 | 10 |
| Košnica 1, 31.08. | 4074 | 2025 | 1720 | 302 | 3 |
| Košnica 6, 28.07. | 4932 | 2947 | 2762 | 185 | 0 |
| Košnica 7, 07.08. | 392 | 185 | 139 | 46 | 0 |
| **ukupno** | **14 267** | **12 772** | **11 102** | **1657 (13,0 %)** | **13** |

- Od 1657 "provjeri ručno" u 1582 klasična grana kaže varoa, a CNN ne – očekivane lažne uzbune klasične grane na
  našoj kameri (isto kao 12 od 46 u sekciji 15); u 75 CNN kaže varoa, a klasična ne.
- Probni prolaz na 50 slika (54 pčele) nije našao nijednu "varoa" (najveći p_cnn 0,11): varoa je rijetka i
  uzorak od 50 slika je premali.

### Ručni pregled

Pregledane su sve pčele sa p_cnn ≥ prag CNN-a (0,7206): 13 "varoa" i 75 "provjeri ručno" (88 bez kopija), na
izrezu iz originalne slike. Prva ocjena (46 "da") je poslije konsultacije sa pčelarom ponovljena strožije:
sitne roze ili crvene tačke, odsjaji i narandžaste mrlje (polen) nisu grinja. Konačna ocjena: 11 da, 72 ne,
3 nesigurno, 2 loše slike. Preciznost = da / (da + ne).

| grupa | pčela | da | ne | preciznost | 95 % interval (Wilson) |
|---|---|---|---|---|---|
| obje grane varoa | 13 | 0 | 13 | 0,00 | 0,00–0,23 |
| CNN da, klasična ne | 75 | 11 | 59 | 0,16 | 0,09–0,26 |
| p_cnn ≥ 0,95 ("siguran CNN") | 38 | 5 | 32 | 0,14 | 0,06–0,28 |
| p_cnn 0,72–0,95 | 50 | 6 | 40 | 0,13 | 0,06–0,26 |
| **sve sa p_cnn ≥ prag** | **88** | **11** | **72** | **0,13** | 0,08–0,22 |

Po košnici (da / pregledano): Košnica 1, 01.08. 8 / 53; Košnica 1, 31.08. 1 / 12; Košnica 6 2 / 22; Košnica 7 0 / 1.

### Zaključak

- **Varoa na našim slikama postoji, ali je rijetka**: 11 kadrova, vjerovatno oko 8 različitih pčela (dio su
  uzastopni kadrovi iste pčele), najviše u Košnici 1 (01.08., 09:40–10:10).
- **Svih 13 odluka "varoa" su lažne uzbune**, a svih 11 grinja je u "provjeri ručno" (CNN da, klasična grana ne;
  skor klasične 0,29–0,90). Na novoj kameri ni jedna grana nije dovoljno pouzdana da odlučuje sama.
- **CNN na našoj kameri ima preciznost ~0,13** (BeeAlarmed test: 0,994). Lažne uzbune: sitne roze ili crvene
  tačke na zatku, ljubičasti odsjaji (boja varoe na BeeAlarmed slikama je crveno-ljubičasta, sekcija 5),
  narandžaste mrlje (polen) i taman crvenkast zadak.
- **"Siguran CNN" ostaje isključen** (preciznost 0,14 za p_cnn ≥ 0,95).
- 83 jasno ocijenjene pčele (11 da, 72 ne) su mali skup za procjenu na našoj kameri (#114, sekcija 18).

### Ograničenja

- Ocjene su na mutnim izrezima i nisu naslijepo (odluka i p_cnn su bili u imenu fajla).
- Pregledane su samo pčele sa p_cnn ≥ prag: **odziv nije poznat**.
- Ista pčela može biti u više kadrova; brojevi su po kadru, ne po pčeli.
- Samo jutarnje slike (07–12 h), 3 košnice i 4 dana; Košnica 7 ima malo slika (392).

## 18. Doučavanje CNN-a na našim pčelama (#117)

Cilj: podići preciznost CNN-a na našoj kameri doučavanjem na pčelama iz košnice. Kod: `varoa.kosnica.podjela`
(zajednička podjela sa #114), `varoa.doucavanje` (varijante `fc` – samo zadnji sloj, i `layer4` – zadnji blok +
zadnji sloj; mješavina BeeAlarmed train + naše pčele ponovljene 5 puta; zamrznuti dio u eval načinu zbog
BatchNorm-a; epoha i prag se biraju na našem val dijelu).

**Podjela** (`results/kosnica_podjela_117.csv`): test = cijela Košnica 6 (28.07.), val = Košnica 1, 01.08.,
09:20–09:49, train = ostalo. Pozitivni i teški negativni iz ručnog pregleda (sekcija 17), plus nasumični
"nema varoe" (300 / 100 / 200, nisu ručno provjereni).

| dio | grinje | teški negativni | nasumični negativni |
|---|---|---|---|
| train | 8 | 44 | 300 |
| val | 1 | 11 | 100 |
| test | 2 | 17 | 200 |

**Ishod:** doučavanje je odustano. Probni treninzi sa prvom (pogrešnom) ocjenom grinja pokazali su da obje varijante
najbolji rezultat na val dijelu imaju u prvoj epohi, a dalje prenaučavaju (`layer4`: gubitak 0,09 → 0,02, val F0.5
0,95 → 0,85); BeeAlarmed val je ostao F0.5 = 1,0. Poslije ponovljene ocjene ostaje 8 grinja za učenje i 1 za
validaciju – premalo i za učenje i za procjenu da li je doučavanje pomoglo. Polazni model ostaje.

Kod za doučavanje ostaje u repou (testovi na umjetnim slikama) za slučaj da se skupi više označenih grinja sa
naše kamere. 83 jasno ocijenjene pčele se koriste samo za procjenu (#114), ne za učenje.

## 19. Klasična grana za slike iz košnice (#114)

Cilj: klasična obrada koja na našoj kameri pronalazi grinju bez prilagođavanja slike BeeAlarmed bojama, jer
prilagođavanje boje (sekcija 15) nije uspjelo. Kod: `varoa.kosnica.oznacavanje` (alat za označavanje),
`varoa.kosnica.osobine` (mjerenje), `varoa.kosnica.klasicno` (nova grana), `varoa.kosnica.verzije` (poređenje
odluka); postavke u `configs/kosnica_klasicno.yaml`; notebooki `114_osobine_grinje`, `114_nova_klasicna`,
`114_predobrada`, `114_oblik`; brojevi u `results/kosnica_*_114*.csv`. Tabele sa imenima slika su lokalne.

### Podaci i podjela

Podjela pčela iz #117 (test = Košnica 6, val = Košnica 1 01.08. 09:20–09:50, train = ostalo). Uz pregled
#105 (11 grinja, 72 pčele bez grinje – "teške", jer je na njima CNN rekao da) ručno je provjereno 336 nasumičnih
pčela koje su modeli proglasili "bez varoe" (`oznacavanje provjera`, naslijepo, bez skorova): 200 test,
100 val, 36 train; 4 nesigurne, **nijedna grinja**. Za mjerenje osobina oko svake train grinje nacrtan je krug
(`oznacavanje grinje`): od 8 train grinja 6 je jasno vidljivo, 2 su izostavljene.

### Šta vara staru granu (114_osobine_grinje)

Na 6 train grinja i 44 teške negativne (749 kandidat-mrlja stare grane), osobine **u odnosu na tijelo iste
pčele** (medijan CIELAB tijela), razdvajanje = |AUC − 0,5| · 2:

| osobina | grinja (medijan) | lažne mrlje (medijan) | razdvajanje |
|---|---|---|---|
| `db` (žuto + / plavo −) | −7 | +4 | 0,80 |
| prečnik (px, tijelo 210 px) | ~19 | ~6 | 0,79 |
| `da` (crveno +) | +2 | 0 | 0,71 |
| `kontrast_L` (okolina − mrlja) | −4,9 (svjetlija) | +3,5 (tamnija) | 0,62 |
| položaj na tijelu | – | – | ~0 |

Stara grana na 5 od 6 grinja ima kandidata, ali samo **komadić** grinje (medijan 6 px) sa skorom 0,008–0,57
(prag 0,93), dok neka lažna mrlja na istoj pčeli dobije više. Mjereni istom segmentacijom, komadići se ne
razlikuju od lažnih mrlja, a stari skor je isti (0,015 naspram 0,016). Grinja na našoj kameri je
crvenkasto-smeđa mrlja veličine ~19 px, **manje žuta** od tijela – nije "izrazito crvena", a sitne crvene
tačke su po pravilu pčelara lažne.

### Nova grana (114_nova_klasicna)

- **Mapa boje** `boja = (a − a_tijela) − (b − b_tijela)` (crvenije i manje žuto od tijela), zamućena samo po
  tijelu (σ 3 px), kandidati gdje je mapa ≥ 6. Drugi način – spajanje komadića stare grane – nađe 5/6 grinja uz
  21/44 lažnih, pa je odbačen.
- **Pravila** (najuže granice oko 6 train grinja): prečnik 13,9–29,0 px, boja ≥ 11, kontrast ≤ 2,35. Pčela je
  "da" ako bar jedan kandidat prođe. Šire granice (10 %, 25 %) daju samo više lažnih.
- Pravilo položaja je smanjivalo lažne, ali je odbačeno: grinja se može zakačiti bilo gdje na pčeli.

Na train: 6/6 grinja (stara grana 0/8), 11/44 lažnih (stara 13/44). Na običnim pčelama (81 sa slikom na
računaru za razvoj): 12/58 (21 %) train i 8/23 (35 %) val – previše da bi grana odlučivala sama. Dijagnoza:
lažne uzbune izgledaju kao grinje po boji, veličini i položaju; nisu na rubu maske ni na glavi.

### Predobrada i oblik (114_predobrada, 114_oblik)

- **Predobrada** prevedene pčele (rezolucija 210/300/500 px; CLAHE, bilateralni filter, flatfield, oštrina):
  pomaže samo **CLAHE** (lokalni kontrast), najviše na 300 px – lažne na 102 train pčele 23 → 19, val 14 → 11.
  Globalno pojačanje saturacije ili kontrasta nije mjereno: osobine su relativne prema tijelu, pa takvo
  pojačanje pomnoži razliku i kod grinje i kod lažnih mrlja – redoslijed ostaje isti, a granice iz train grinja
  se pomnože isto, pa su odluke iste (kao drugi prag mape). CLAHE pomaže jer je lokalan.
- **Oblik** na 300 px + CLAHE (pravila: prečnik 22,1–42,0 px, boja ≥ 11, kontrast ≤ 1,18): najbolje razdvaja
  **izduženost** (grinja 1,10–1,71, lažne mrlje medijan 1,86 – komadi pruga i rubova). Uz izduženost ≤ 1,71:
  train teške 11 → 5/44, obične 8 → 4/58; na val skoro bez razlike. Sjaj razdvaja, ali gubi val grinju.

### Poređenje odluka i test (`python -m varoa.kosnica.verzije`)

Na provjerenim pčelama (p_cnn i stari skor iz #105, nova grana izračunata ponovo). Sve verzije sa CNN-om imaju
isto "CNN ne → nema varoe", pa nova grana samo dijeli pčele koje CNN izdvoji na "varoa" i "provjeri ručno".

| verzija | val: grinja varoa / provjeri | val: lažno varoa | val: ručnih provjera | sve pčele: varoa / provjeri |
|---|---|---|---|---|
| samo CNN | 1 / 0 | 11 | 0 | 88 / 0 |
| stara fuzija | 0 / 1 | 0 | 12 | 13 / 1658 |
| CNN + nova grana (210 px) | 1 / 0 | 6 | 5 | 31 / 57 |
| CNN + nova, i "CNN ne, nova da" → provjeri | 1 / 0 | 6 | 23 | 31 / 2516 |
| CNN + nova, 300 px + CLAHE | 1 / 0 | 5 | 6 | 25 / 63 |
| … + izduženost | 1 / 0 | 5 | 6 | 19 / 69 |
| **… + izduženost i okruglost** (izabrana na val) | 1 / 0 | **4** | 7 | **18** / 70 |
| … + sjaj | 0 / 1 | 3 | 9 | 19 / 69 |

Val ima 1 grinju i 109 pčela bez grinje (11 teških, 98 običnih); sve pčele = 12 772 bez kopija iz
`FajloviSaZelenimZutim`. Sve grinje iz pregleda su među pčelama gdje je CNN rekao da, pa nijedna verzija sa
CNN-om ne može propustiti nijednu od njih – odziv 1,0 je posljedica izbora. Smanjenje ručnih provjera u odnosu
na staru fuziju (1658 → ~70) dolazi od pravila "CNN ne → nema varoe" (stara fuzija je ~1580 pčela slala na
provjeru jer je klasična grana rekla da, a CNN ne), **ne od nove grane**. To pravilo ima podršku u podacima:
među 332 provjerene nasumične pčele koje je CNN odbio nije bilo nijedne grinje (gornja granica ~1 %, 95 %).

**Test (Košnica 6, jednom, poslije izbora; 2 grinje, 215 pčela bez grinje):**

| verzija | grinja varoa / provjeri / propušteno | lažno varoa | ručnih provjera |
|---|---|---|---|
| samo CNN | 2 / 0 / 0 | 17 | 0 |
| stara fuzija | 0 / 2 / 0 | 0 | 19 |
| **izabrana** (300 px + CLAHE + izduženost i okruglost) | **0 / 2 / 0** | **2** | 17 |

Na drugoj košnici nova grana nije potvrdila nijednu grinju i dala je 2 lažna "varoa" – rekla je "da" baš na
dvije pčele bez grinje, a "ne" na obje grinje. Pravila naučena na grinjama iz Košnice 1 se ne prenose. Sa
2 grinje to nije čvrst zaključak, ali ni val (1 grinja) ni test ne daju nijedan podatak da nova grana pomaže
izvan Košnice 1. Pravila se poslije testa ne mijenjaju.

### Odluka

Na slikama iz košnice: **CNN ≥ prag → provjeri ručno, inače nema varoe** (`odluka_kosnica`,
`odluka_sistema: cnn_provjera`) – 88 provjera na 12 772 pčele (0,7 %), bez automatskog "varoa", jer nijedna
verzija nema dovoljnu preciznost na našoj kameri (najviše 0,5 train, 0,2 val, 0 test). Nova klasična grana
ostaje kao **pomoć pri pregledu**: prikazuje mjesta koja liče na grinju (#104), uz napomenu da to nije odluka.

### Ograničenja

- Pravila su birana na 6 train grinja, sve iz Košnice 1; train brojevi su optimistični (na istim pčelama je
  probano 15 varijanti predobrade i 15 pravila oblika).
- Val ima 1, a test 2 grinje: razlike između verzija od 1–2 pčele nisu značajne.
- Odziv nije poznat: grinje su nađene samo među pčelama koje je CNN izdvojio i u 332 nasumične pčele (0 grinja).
- Grinje je ocjenjivala jedna osoba po pravilu pčelara; 2 od 8 train grinja iz pregleda #105 na izrezu nisu
  bile vidljive. Za razvoj je na jednom računaru bio samo dio slika (81 obična pčela umjesto ~300).
- Sjaj se mjeri na prevedenoj slici (umanjenoj ~1,7×), pa mali odsjaji mogu nestati.

## 20. Prikaz kandidata i objašnjenje odluke (#104)

Cilj: korisnik interfejsa (#103) vidi zašto je odluka takva i gdje da pogleda. Kod: `varoa.prikaz`
(`prikazi`, `prikazi_kosnicu`), ubačen u galeriju i tabelu `app/aplikacija.py`; provjera u
`notebooks/104_prikaz_kandidata.ipynb`, brojevi za val u `results/prikaz_val.csv`. Montaže i tekstovi su lokalni.

### BeeAlarmed izrez i fotografija jedne pčele

Odluka fuzije (#60, #102). Na pčeli (uvećanoj 2×) se crtaju obrisi kandidat-mrlja klasične grane bojom po skoru:
žuto < 0,5, narandžasto 0,5–0,93, crveno ≥ 0,93 (prag klasične grane); najjači kandidat je deblji i ima upisan
skor. Uz sliku: objašnjenje odluke – za "provjeri ručno" koja grana kaže da, a koja ne ("CNN vidi varou
(p = 0,91 ≥ 0,72), a klasična grana ne nalazi mrlju boje varoe (skor 0,41 < 0,93)") – i opis najjačeg kandidata
(površina, okruglost, skor). Kad se na dvije decimale ne vidi razlika od praga, broj se piše sa više decimala.
Ponovni poziv `koraci_skora` daje iste mrlje i skor kao analiza (#102), pa se #102 ne mijenja.

### Slika košnice

Po odluci iz #114 (sekcija 19) aplikacija u načinu "slika košnice" odlučuje **CNN ≥ prag → provjeri ručno,
inače nema varoe** (`varoa.kosnica.klasicno.odluka_kosnica` u `interfejs.analiziraj_sliku`); automatskog
"varoa" nema, a "siguran CNN" se tu ne koristi. Stara klasična grana se ne crta (na našoj kameri pogrešno čita
boju). Na pčelama za **ručnu provjeru** crta se ljubičasti krug oko mjesta koja nova klasična grana (#114,
varijanta iz `izabrana_verzija`: 300 px + CLAHE, izduženost i okruglost) smatra sličnim grinji, uz napomenu
da je to **pomoć pri pregledu, ne odluka** i da ta mjesta na drugoj košnici (Košnica 6) nisu potvrdila nijednu
grinju. Na pčelama "nema varoe" nova grana se ne računa. Sve pčele se prikazuju iste visine (600 px).

### Ograničenja

- Mjesta nove grane nisu provjerena kao lokalizacija grinje: na testu #114 nova grana nije označila nijednu od
  2 grinje, pa krug pokazuje gdje vrijedi pogledati, ali odsustvo kruga ne znači da grinje nema.
- CNN ne pokazuje mjesto (za "provjeri ručno" zbog CNN-a treba pogledati cijelu pčelu).
