# Detekcija feromagnetnih čestica na mikroskopskim slikama



Rješenje OpenCV zadatka: za svaku mikroskopsku sliku presjeka prstena program pronalazi pojedinačne čestice i za svaku upisuje jedan red u CSV fajl (orijentisani bounding box), u formatu referentnih anotacija.





## Sadržaj



```
detect\\\\\\\\\\\\\\\_particles.py   # kompletna implementacija (Python + OpenCV + NumPy)
grade.py              # dobijena skripta za ocjenjivanje
predictions/          # izlazni CSV fajlovi za date slike (V1.csv ... V6.csv)
viz/                  # date slike sa iscrtanim detekcijama (crveno)
requirements.txt      # spisak biblioteka potrebnih za rad programa
```





## Rezultat



Ocjena dobijena skriptom `grade.py` nad datim referentnim anotacijama:



|slika|n\_pred|n\_gt|mean\_f1|
|-|-:|-:|-:|
|V1|803|737|0.7712|
|V2|954|913|0.7358|
|V3|476|463|0.5131|
|V4|792|858|0.6713|
|V5|445|399|0.5313|
|V6|575|558|0.7608|
|**ukupno**|||**0.6639**|





## Pokretanje



Folderi "images/" i "gt/" se prebace u folder repozitorijuma (ili se umjesto datog filepath-a u komande piše njihova putanja), pa zatim:



```bash
pip install -r requirements.txt

# detekcija: jedan CSV po slici, istog imena kao slika
python3 detect\\\\\\\_particles.py images/ predictions/

# opciono: i slike sa iscrtanim boxovima, i dva paralelna procesa
python3 detect\\\\\\\_particles.py images/ predictions/ --viz viz/ --jobs 2

# ocjenjivanje
python3 grade.py gt/ predictions/
```



Obrada svih 6 slika traje oko 15s (2 jezgra). Testirano sa Python 3.13, OpenCV 5.0 i NumPy 2.5. Program radi i sa OpenCV ≥ 4.5, jer konvenciju ugla iz `cv2.minAreaRect` normalizuje sam.



**NAPOMENA:** Folderi "gt/" i "images/" nisu uključeni u repozitorijum kako bi se smanjila njegova veličina. Pretpostavlja se da ih korisnik već ima na računaru i da zna njihovu putanju.

