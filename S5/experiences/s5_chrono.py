"""Expérience S5 (tâche 5) : le temps de l'attention en fonction de la longueur T.

AVANT de lancer : écrire dans journal.md la pente attendue en log-log, avec
une phrase de justification (GUIDE.md, partie 3.5). C'est la première
hypothèse chiffrée du TIPE : on la confronte ensuite à la mesure.

Lancer depuis S5/ :  python experiences/s5_chrono.py
Produit experiences/s5_chrono.csv et figures/s5_chrono.png.
"""
import csv
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

DOSSIER_S5 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(DOSSIER_S5, "src"))
# from attention import Attention

LONGUEURS = [16, 32, 64, 128, 256, 512, 1024]
D_MODELE = 64          # d_modele = d_k = 64
REPETITIONS = 7
GRAINE = 0
CHEMIN_CSV = os.path.join(DOSSIER_S5, "experiences", "s5_chrono.csv")


def chronometrer():
    """Mesure le temps médian d'un forward d'attention pour chaque T ; écrit le CSV.

    Renvoie : deux tableaux NumPy, T (les longueurs) et temps_ms (les médianes, en ms).

    Étapes :
    1. rng = np.random.default_rng(GRAINE) ; att = Attention(D_MODELE, D_MODELE, rng)
    2. Pour chaque T de LONGUEURS :
       a. X = rng.normal(size=(T, D_MODELE))
       b. att.avant(X) une fois, SANS chronométrer (échauffement)
       c. REPETITIONS fois : t0 = time.perf_counter() ; att.avant(X) ;
          durée = time.perf_counter() - t0 ; on garde chaque durée dans une liste
       d. la médiane (np.median) de la liste, convertie en millisecondes
       e. print(T, médiane) pour suivre l'avancement
    3. Écrivez le CSV avec le module csv : une ligne d'en-tête ["T", "temps_ms"],
       puis une ligne par T. Ouvrez le fichier avec newline="" (sinon Windows
       ajoute des lignes vides).
    4. Renvoyez np.array(LONGUEURS), np.array(temps)

    Valeurs de référence (indicatives, elles dépendent du poste) :
    T = 16 : 0.05 ms ; 128 : 1.1 ms ; 256 : 2.8 ms ; 512 : 11 ms ; 1024 : 43 ms.
    Durée totale : quelques secondes.

    Pièges :
    - time.time() est moins précis que time.perf_counter() pour des durées courtes.
    - Recréer att à chaque T : sans importance pour le temps, mais inutile.
    - Laisser tourner un autre programme lourd pendant la mesure.
    """
    pass


def figure_chrono(T, temps_ms):
    """Graphe log-log du temps en fonction de T, avec la pente mesurée et une droite de pente 2.

    Étapes :
    1. Pente mesurée sur les grands T : grands = T >= 256 ;
       pente, ordonnee = np.polyfit(np.log(T[grands]), np.log(temps_ms[grands]), 1)
    2. fig, ax = plt.subplots(figsize=(6, 4.5))
       ax.loglog(T, temps_ms, "o-", label="mesure")
    3. Une droite de référence de pente 2 passant par le point T = 1024 :
       ax.loglog(T, temps_ms[-1] * (T / T[-1]) ** 2, "--", label="pente 2 (théorie)")
    4. Axes titrés « longueur de la séquence T » et « temps d'un forward (ms) »,
       titre avec f"pente mesurée (T ≥ 256) : {pente:.2f}", ax.legend().
    5. Enregistrez figures/s5_chrono.png ; affichez la pente avec print.

    Valeur de référence : pente sur T >= 256 environ 1.97 ; sur tous les
    points environ 1.77 (GUIDE.md, tâche 5 : pourquoi l'écart ?).
    """
    pass


if __name__ == "__main__":
    # T, temps_ms = chronometrer()
    # figure_chrono(T, temps_ms)
    pass
