"""Tests de entrainement.py. Lancer depuis S4/ : python -m pytest -v tests/test_entrainement.py"""
import numpy as np

# Décommentez quand les fonctions existent :
# from donnees_chiffres import charger_chiffres, decouper
# from entrainement import mini_lots, precision, entrainer, matrice_confusion
# from mlp import MLP


def test_mini_lots_partition():
    """Chaque exemple apparaît exactement une fois par époque.

    1. lots = mini_lots(10, 4, np.random.default_rng(0))
    2. [len(l) for l in lots] == [4, 4, 2]
    3. np.array_equal(np.sort(np.concatenate(lots)), np.arange(10))
    4. Même chose avec n = 1078 et taille_lot = 32 : 34 lots, le dernier de 22.
    """
    pass


def test_mini_lots_melange():
    """L'ordre est aléatoire mais reproductible.

    1. Avec np.random.default_rng(0) : les lots valent [[4, 6, 2, 7], [3, 5, 9, 0], [8, 1]].
    2. Deux appels SUCCESSIFS avec le même rng donnent deux ordres différents
       (c'est ce qui se passe d'une époque à l'autre).
    """
    pass


def test_precision():
    """precision compte la proportion de bonnes réponses.

    Un MLP dont on fixe les poids pour qu'il prédise toujours la classe 2 :
    mlp = MLP([3, 4]) (une seule couche linéaire, 4 classes) ;
    mlp.couches[0].W[:] = 0 ; mlp.couches[0].b[:] = [0, 0, 1, 0].
    Avec X = np.zeros((4, 3)) et y = np.array([2, 2, 0, 1]) : precision == 0.5.
    """
    pass


def test_matrice_confusion():
    """Petit exemple à la main.

    1. M = matrice_confusion(np.array([0, 1, 2, 2]), np.array([0, 2, 2, 1]), 3)
       M == [[1, 0, 0], [0, 0, 1], [0, 1, 1]]
    2. Doublons : matrice_confusion(np.array([1, 1]), np.array([0, 0]), 2)
       == [[0, 0], [2, 0]]  (deux exemples dans la même case : 2, pas 1)
    3. M.sum() == nombre d'exemples ; M.trace() == nombre de bonnes réponses.
    """
    pass


def test_entrainement_depasse_95():
    """Le jalon de la phase 1, sous forme de test (moins d'une seconde).

    1. X, y = charger_chiffres() ; X_tr, y_tr, X_va, y_va, X_te, y_te = decouper(X, y, graine=0)
    2. mlp = MLP([64, 128, 10], graine=0)
    3. h = entrainer(mlp, X_tr, y_tr, X_va, y_va, eta=0.1, n_epoques=30, taille_lot=32, graine=0)
    4. len(h["cout_train"]) == 30 ; h["cout_train"][-1] < h["cout_train"][0]
    5. h["precision_val"][-1] > 0.95   (référence : 0.9638)

    On teste sur la VALIDATION, pas sur le test : le test est réservé à la
    mesure finale, faite une seule fois dans experiences/s4_chiffres.py.
    """
    pass
