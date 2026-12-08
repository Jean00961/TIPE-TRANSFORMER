"""Bonus S7 (B1 et B2).

B1 : le tableau des erreurs relatives des 21 tableaux du micro-modèle, à mettre
     en annexe de l'oral (c'est la preuve que le backward est juste).
B2 : la norme du gradient qui entre dans chaque bloc, avec et sans connexions
     résiduelles.

Lancer depuis S7/ :  python experiences/s7_tableau_gradients.py
"""
import os
import sys

import numpy as np

DOSSIER_S7 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(DOSSIER_S7, "src"))
# from transformer import MiniGPT
# from verif_gradient import erreur_relative, gradient_numerique_en_place


def tableau_erreurs():
    """B1 : affiche une ligne par tableau : nom, forme, nombre de coefficients, erreur relative.

    Reprend les étapes de test_tous_les_gradients (tests/test_gradients_transformer.py).
    Format conseillé : print(f"{cle:28s} {str(p.shape):10s} {p.size:5d} {erreur:.1e}")
    Écrivez aussi le tableau dans experiences/s7_gradients.csv (cle,forme,taille,erreur).
    Référence : erreur maximale environ 2e-9 (sur bloc0.mha.tete1.Wk).
    """
    pass


def normes_par_bloc(avec_residuels=True):
    """B2 : norme du gradient G reçu par chaque Bloc.arriere, pour MiniGPT(82, L=4).

    Indice : ajoutez temporairement dans Bloc.arriere une ligne qui range
    np.linalg.norm(G) dans une liste globale, ou passez par un attribut
    self.norme_G. Pour la version sans résiduels, retirez les deux « X + »
    du forward ET les deux « G + » du backward (sur une copie de transformer.py).

    PRÉDICTION d'abord, dans le journal.
    """
    pass


if __name__ == "__main__":
    # tableau_erreurs()
    pass
