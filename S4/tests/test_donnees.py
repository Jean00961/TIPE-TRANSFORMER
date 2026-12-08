"""Tests de donnees_chiffres.py. Lancer depuis S4/ : python -m pytest -v tests/test_donnees.py

Ces tests ont besoin de scikit-learn (installation : voir GUIDE.md, partie 0.3).
"""
import numpy as np

# Décommentez quand les fonctions existent :
# from donnees_chiffres import charger_chiffres, one_hot, decouper


def test_charger_formes_et_normalisation():
    """X (1797, 64) dans [0, 1], y (1797,) d'entiers de 0 à 9.

    Étapes :
    1. X, y = charger_chiffres()
    2. assert X.shape == (1797, 64) et y.shape == (1797,)
    3. assert X.min() == 0.0 et X.max() == 1.0
    4. assert set(y.tolist()) == set(range(10))
    """
    pass


def test_one_hot():
    """Codage one-hot.

    - one_hot(np.array([2, 0]), 4) == [[0, 0, 1, 0], [1, 0, 0, 0]]
    - pour y = np.array([3, 3, 9, 0]) : one_hot(y).shape == (4, 10),
      chaque ligne somme à 1, et one_hot(y).argmax(axis=1) redonne y.
    """
    pass


def test_decouper_tailles_et_disjoint():
    """60 / 20 / 20, sans recouvrement.

    Astuce : pour savoir quels exemples sont tombés où, on découpe les
    INDICES eux-mêmes. Avec X = np.arange(1797).reshape(-1, 1) (la ligne i
    contient i) et y = np.arange(1797) :
    1. X_tr, y_tr, X_va, y_va, X_te, y_te = decouper(X, y, graine=0)
    2. tailles : 1078, 359, 360
    3. les trois ensembles sont disjoints et leur réunion vaut range(1797) :
       np.sort(np.concatenate([y_tr, y_va, y_te])) == np.arange(1797)
    4. chaque image garde son étiquette : np.all(X_tr[:, 0] == y_tr)
    """
    pass


def test_decouper_reproductible():
    """Même graine, même découpage ; graine différente, découpage différent.

    1. Avec les vraies données (charger_chiffres) et graine = 0 :
       y_train[:10] == [6, 6, 6, 2, 5, 6, 6, 2, 2, 1]
    2. Deux appels avec graine = 0 donnent le même y_test (np.array_equal).
    3. Avec graine = 1, y_test est différent.
    """
    pass
