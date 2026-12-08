"""Bonus S5 (B1) : à quoi sert la division par sqrt(d_k) ?

AVANT de lancer : écrire dans journal.md ce qu'on attend (GUIDE.md, bonus B1).

Lancer depuis S5/ :  python experiences/s5_racine_dk.py
Produit figures/s5_racine_dk.png.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

DOSSIER_S5 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(DOSSIER_S5, "src"))
# from couches import softmax

VALEURS_DK = [4, 16, 64, 256]
T = 32
GRAINE = 0


def saturation():
    """Pour chaque d_k : probabilité maximale moyenne et entropie moyenne des lignes de A, avec et sans sqrt(d_k).

    Renvoie : un dictionnaire {"sans": (max_moyens, entropies), "avec": (max_moyens, entropies)},
    chaque élément étant une liste de len(VALEURS_DK) nombres.

    Étapes, pour chaque d_k :
    1. r = np.random.default_rng(GRAINE) ; Q = r.normal(size=(T, d_k)) ; K = r.normal(size=(T, d_k))
    2. S = Q @ K.T (pas de masque ici)
    3. Pour les deux versions, S et S / np.sqrt(d_k) :
       P = softmax(...) ; max moyen = P.max(axis=1).mean() ;
       entropie moyenne = (-(P * np.log(P + 1e-300)).sum(axis=1)).mean()
       (le 1e-300 évite log(0) quand une probabilité vaut exactement 0)
    4. print une ligne par d_k.

    Repères : entropie ln(32) ≈ 3.47 pour une attention uniforme, 0 pour une
    attention concentrée sur une seule position.
    Résultats de référence : dans le GUIDE, bonus B1 (à ouvrir APRÈS la mesure).
    """
    pass


def figure(resultats):
    """Deux panneaux en fonction de d_k (échelle log en x) : max moyen, puis entropie, avec et sans.

    Étapes : plt.subplots(1, 2, figsize=(10, 4)) ; ax.semilogx(VALEURS_DK, ..., "o-",
    label="sans √dk") et label="avec √dk" ; une ligne horizontale à ln(32) sur
    le panneau de l'entropie ; axes titrés ; enregistrez figures/s5_racine_dk.png.
    """
    pass


if __name__ == "__main__":
    # figure(saturation())
    pass
