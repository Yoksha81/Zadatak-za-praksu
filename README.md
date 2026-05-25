## Struktura projekta

```text
.
├── zadatak_1.py
├── zadatak_2.py
├── zadatak_3.ipynb
└── README.md
```

## Zadatak 1

U prvom zadatku se koristi IMDb baza. Skripta pronalazi zadatu osobu, izdvaja naslove u kojima je osoba navedena kao glumac ili režiser, filtrira filmske naslove i vraća top 20% najbolje ocenjenih filmova.

Pokretanje:

```bash
python zadatak_1.py
```

## Zadatak 2

U drugom zadatku je implementirana semantička pretraga nad manga datasetom. Od kolona `title`, `description` i `tags` formira se tekst za pretragu. Zatim se pomoću lokalnog `sentence-transformers` multilingual modela generišu embedding vektori i za upit `"svemirski vampiri"` vraća se top 50 semantički najsličnijih rezultata.

Pokretanje:

```bash
python zadatak_2.py
```

Prvim pokretanjem se generiše fajl `doc_embeddings.npy`, koji se kasnije ponovo koristi kako se embedding vektori ne bi računali svaki put iznova.

## Zadatak 3

Treći zadatak je urađen u Jupyter Notebook-u `zadatak_3.ipynb`. U njemu su prikazani priprema podataka, podela na trening i test period, treniranje regresionog modela, računanje srednje kvadratne greške i korelaciona matrica korišćenih parametara.

## Komentar

Najzahtevniji deo bio je treći zadatak, odnosno pravilna priprema podataka za regresioni model. Posebno je bilo važno izbeći data leakage pri računanju parametra `srednja_zarada`. Zbog toga sam podatke prvo podelio na trening i test period, a zatim sam srednju zaradu po prodavnici računao samo na osnovu trening podataka. Ta vrednost je zatim mapirana na trening i test skup, čime test period nije korišćen za formiranje ulaznih parametara modela.

Najzanimljiviji deo bio je drugi zadatak, gde je bilo potrebno uraditi semantičku pretragu pomoću embedding vektora. Prvo sam razmatrao korišćenje Cohere API-ja, ali zbog ograničenja free trial naloga taj pristup nije bio praktičan za veći broj redova. Zato sam prešao na lokalno generisanje embedding vektora pomoću `sentence-transformers` biblioteke, što omogućava da se vektori jednom izračunaju, sačuvaju i kasnije koriste bez dodatnih API poziva.
