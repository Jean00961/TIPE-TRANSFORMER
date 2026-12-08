"""Bonus de S4 : deux expériences où une seule variable change.

B2. figure_largeur : précision de validation selon le nombre de neurones cachés
    -> figures/s4_largeur.png et experiences/s4_largeur.csv
B3. figure_taille_lot : précision et temps selon la taille des mini-lots
    -> figures/s4_taille_lot.png

AVANT de lancer chaque expérience, écrivez votre PRÉDICTION chiffrée dans
journal.md (ligne « Prédiction »). C'est le réflexe du fil rouge.

Lancer depuis S4/ :  python experiences/s4_bonus.py
"""
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

DOSSIER_S4 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(DOSSIER_S4, "src"))
# from donnees_chiffres import charger_chiffres, decouper
# from entrainement import entrainer, precision
# from mlp import MLP

DOSSIER_FIGURES = os.path.join(DOSSIER_S4, "figures")


def figure_largeur(largeurs=(4, 8, 16, 32, 64, 128, 256), graines=(0, 1, 2)):
    """B2 : combien de neurones cachés faut-il vraiment ?

    Pour chaque largeur c et chaque graine g : MLP([64, c, 10], graine=g),
    entraîné avec eta = 0.1, 30 époques, lots de 32, graine = g ; on garde la
    précision de VALIDATION finale (le test reste réservé au modèle de référence).

    Étapes :
    1. Découpage avec la graine 0 (le même jeu pour toutes les largeurs).
    2. Deux boucles (largeur, graine). Affichez la progression avec print :
       21 entraînements, environ 10 s en tout.
    3. Pour chaque largeur : moyenne et écart-type des 3 précisions
       (np.mean, np.std).
    4. CSV experiences/s4_largeur.csv, en-tête
       « largeur,parametres,graine,precision_val », une ligne par entraînement.
    5. Figure : ax.errorbar(parametres, moyennes, yerr=ecarts, marker="o",
       capsize=3), axe des abscisses en échelle log (ax.set_xscale("log")),
       chaque point annoté par sa largeur. Titre avec les hyperparamètres.

    Prédiction à écrire AVANT : à partir de combien de neurones cachés la
    précision de validation atteint-elle 95 % ? Le 64-128-10 a-t-il besoin
    de ses 128 neurones ?

    La réponse de référence est dans le GUIDE (partie 5, B2), à ouvrir APRÈS.
    """
    pass


def figure_taille_lot(tailles=(1, 8, 32, 128, 1078)):
    """B3 : petits lots ou gros lots ?

    Pour chaque taille de lot : MLP([64, 128, 10], graine=0), eta = 0.1,
    30 époques, graine 0. On mesure la précision de validation finale et le
    temps d'entraînement (time.perf_counter() avant et après).
    1078 = tout le jeu d'entraînement d'un coup : c'est la descente de
    gradient « complète » de S2 et S3.

    Figure à deux panneaux : précision selon la taille (échelle log en x),
    temps selon la taille.

    Prédiction à écrire AVANT : quelle taille donne la meilleure précision
    après 30 époques ? Laquelle est la plus lente, et pourquoi ?
    Indice : combien de pas de gradient fait-on par époque avec chaque taille ?
    """
    pass


if __name__ == "__main__":
    # figure_largeur()
    # figure_taille_lot()
    pass
