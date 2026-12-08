"""Bonus S6 : où sont les paramètres (B1) ? et l'encodage sinusoïdal (B2, bonus du plan).

Lancer depuis S6/ :  python experiences/s6_parametres.py
Produit figures/s6_sinusoidal.png (B2).
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

DOSSIER_S6 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(DOSSIER_S6, "src"))
# from transformer import MiniGPT


def repartition(n_symboles=82):
    """B1 : regroupe les paramètres de MiniGPT(n_symboles) par famille et affiche les pourcentages.

    PRÉDICTION d'abord, dans le journal : quelle famille est la plus grosse ?

    Familles, d'après le nom de la clé dans parametres() :
    - "embeddings" : clé qui commence par "emb"
    - "attention"  : clé qui contient ".mha."
    - "MLP"        : clé qui contient ".lin"
    - "LayerNorm"  : clé qui contient "ln" (et qui n'est pas dans les familles d'avant)
    - "tête"       : clé qui commence par "tete"

    Renvoie : un dictionnaire famille -> nombre de coefficients.
    Vérification : la somme vaut modele.nombre_parametres().
    Réponse de référence : GUIDE.md, bonus B1 (à ouvrir après).
    """
    pass


def encodage_sinusoidal(T_max, d):
    """B2 : la matrice P (T_max, d) de l'article original, calculée et non apprise.

        P[t, 2i]   = sin(t / 10000 ** (2i / d))
        P[t, 2i+1] = cos(t / 10000 ** (2i / d))

    Étapes (sans boucle) :
    1. t = np.arange(T_max)[:, None]                 # (T_max, 1)
    2. i = np.arange(d // 2)[None, :]                # (1, d/2)
    3. angles = t / 10000 ** (2 * i / d)             # (T_max, d/2) par broadcasting
    4. P = np.zeros((T_max, d)) ; P[:, 0::2] = np.sin(angles) ; P[:, 1::2] = np.cos(angles)

    Valeurs de contrôle : P[0] vaut [0, 1, 0, 1, ...] ; P[1, :2] -> [sin 1, cos 1] ≈ [0.8415, 0.5403].
    """
    pass


def figure_sinusoidal(T_max=64, d=32):
    """Deux panneaux : P en image (imshow, positions en ordonnée), puis P[t] · P[0] en fonction de t.

    Question pour le journal : pourquoi le produit scalaire ne dépend-il que de
    l'écart entre les positions ? (Indice : cos a cos b + sin a sin b.)
    Enregistrez figures/s6_sinusoidal.png.
    """
    pass


if __name__ == "__main__":
    # print(repartition())
    # figure_sinusoidal()
    pass
