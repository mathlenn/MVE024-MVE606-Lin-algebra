# Laborationer – MVE024/MVE611 Linjär algebra

Fyra obligatoriska datorlaborationer i Python (numpy, matplotlib; laboration 4 även scipy).

| Lab | Innehåll | Kursboken |
|-----|----------|-----------|
| 1 | Vektoroperationer, Gausselimination med partiell pivotering, värmeledning i en stav, beräkningstid | 1.3–1.6, 2.2–2.4, kap. 0 |
| 2 | Linjära avbildningar i planet, Gram–Schmidt (klassisk/modifierad), QR, minstakvadratanpassning | 3.1–3.4, 4.2–4.3, 6.3 |
| 3 | Potensmetoden och inversa potensmetoden, PageRank, egensvängningar, bildkomprimering med SVD | 5.1–5.5, 5.8–5.9, 6.7–6.8, 7.2 |
| 4 | Gles 2D-värmeledning, Jacobi, Gauss–Seidel, konjugerade gradienter, skalning med nätet | 6.4–6.6, 7.3 |

Varje mapp innehåller

* `Laboration N.tex/.pdf` – instruktioner till studenterna (uppgifter och redovisningsfrågor F1, F2, …),
* `laborationN.py` – mall som delas ut: funktionshuvuden med `TODO` och kontrollfunktioner,
* `Lärarlösning/` – fullständig lösning och referensfigurer. **Delas inte ut.**

Mallen genereras ur lärarlösningen (funktionskropparna ersätts med `TODO`), så
kontrollerna i mallen är desamma som i lösningen. Kör `python laborationN.py`.
