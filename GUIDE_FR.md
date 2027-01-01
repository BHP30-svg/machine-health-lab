# Comprendre Machine Health Lab

Depuis le dossier du projet, lance `python run.py`. Pour modifier le modèle, édite `health.py`. Pour modifier la vue, édite `dashboard.html`. Chaque lancement remplace `report.html`.

## Du capteur à la décision

1. Lis `simulate`. Une ligne représente une machine distincte. Le simulateur tire quatre mesures, puis ajoute une usure cachée et tire une panne au hasard. Deux machines identiques en apparence peuvent donc avoir des résultats différents.
2. Suis `split` puis `fit`. Les 400 machines de test restent à part. Pour chaque capteur, on soustrait la moyenne d’entraînement et on divise par l’écart type d’entraînement. Sinon les heures, beaucoup plus grandes que les vibrations, domineraient les pas du gradient.
3. Dans `transform`, le 1 initial sert à apprendre une constante. La somme pondérée z devient une probabilité avec σ(z) = 1 / (1 + exp(−z)). Dans `fit`, chaque exemple contribue au gradient par (probabilité − résultat) × valeur standardisée. Soustraire le gradient moyen réduit la perte pour un pas adapté.
4. Compare `predict` et `update` dans le HTML. Les deux appliquent les mêmes coefficients. Le seuil transforme le risque en alerte sans réentraîner le modèle.

## Lire les résultats

À 30 %, le modèle déclenche 57 alertes dont 29 justes. La précision est donc 29/57. Le rappel mesure les pannes retrouvées, soit 29/45. Pour une panne réelle dans la simulation, une estimation de 0,8 contribue à hauteur de (0,8 − 1)² = 0,04 au score de Brier avant calcul de la moyenne. La référence prédit toujours la fréquence des pannes du lot d’entraînement.

## Travaux pratiques

- Compare 10 %, 30 % et 60 %. Note les fausses alertes et les pannes manquées. Explique pourquoi le rappel ne peut pas augmenter quand le seuil monte.
- Remplace la graine 42 par 43 dans le simulateur, adapte le libellé de la vue et relance les tests. Compare les scores sur cinq graines puis restaure la configuration initiale.
- Ajoute une variable qui vaut 1 si la température dépasse 85 °C et si les vibrations atteignent 8 mm/s. Calcule-la à partir des capteurs dans Python et JavaScript. Vérifie les cas limites 85 et 86 °C.
- Réserve 20 % des données d’entraînement pour la validation. Choisis le seuil qui minimise 5 × pannes manquées + fausses alertes sur cette validation. Ne consulte le test final qu’après avoir fixé le seuil. Ces coûts sont fictifs.

Après chaque modification, lance `python -m unittest -v`. Les tests vérifient des propriétés du simulateur et du calcul. Ils ne garantissent aucune performance industrielle.
