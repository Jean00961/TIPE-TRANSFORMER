"""Tests de couches.py. Lancer depuis S4/ : python -m pytest -v tests/test_couches.py

1. Lineaire et ReLU : recopiez vos tests de S3 (au minimum les trois ci-dessous).
2. softmax et SoftmaxEntropieCroisee : tests de valeurs, puis LE test de
   gradient numérique de la perte (tâche 2).

Le fichier tests/test_verif_gradient.py se recopie depuis S3 (tâche 0).
"""
import numpy as np

# Décommentez au fur et à mesure que les fonctions existent :
# import pytest
# from couches import Lineaire, ReLU, softmax, SoftmaxEntropieCroisee
# from verif_gradient import gradient_numerique, erreur_relative


# ---------------------------------------------------------------------------
# Tâche 0 : recopiés de S3
# ---------------------------------------------------------------------------

def test_lineaire_valeurs_a_la_main():
    """Recopiez le test de S3 (W = [[1, 2], [3, 4], [5, 6]], b = [0.5, -0.5], X et G de 1)."""
    pass


def test_relu_valeurs():
    """Recopiez le test de S3 (Z = [[-1, 2], [0, -3]])."""
    pass


def test_gradient_lineaire_en_W():
    """Recopiez le test de S3 (perte artificielle np.sum(C * couche.avant(X)))."""
    pass


# ---------------------------------------------------------------------------
# Tâche 1 : softmax
# ---------------------------------------------------------------------------

def test_softmax_valeurs():
    """Valeurs à la main.

    - softmax(np.array([[1., 2., 3.]])) proche de [[0.0900, 0.2447, 0.6652]] (atol=1e-4)
    - softmax(np.zeros((1, 4))) proche de 0.25 partout
    - la forme de la sortie est celle de l'entrée : essayez (5, 3).
    """
    pass


def test_softmax_lignes_somment_a_1():
    """Chaque ligne est une distribution de probabilité.

    Étapes :
    1. Z = np.random.default_rng(0).normal(size=(6, 10)) * 5
    2. P = softmax(Z)
    3. assert np.all(P >= 0) et np.allclose(P.sum(axis=1), 1)
    """
    pass


def test_softmax_invariant_par_translation():
    """Ajouter la même constante à une ligne ne change rien (GUIDE.md, 3.1).

    Étapes : Z aléatoire (4, 3) ; assert np.allclose(softmax(Z + 100), softmax(Z)).
    Ajoutez un cas où chaque LIGNE reçoit sa propre constante :
    c = np.array([[1.], [-50.], [300.], [0.]]) (forme (4, 1)) ;
    softmax(Z + c) proche de softmax(Z).
    """
    pass


def test_softmax_stable():
    """Aucun débordement avec de très grands scores.

    Étapes :
    1. with np.errstate(over="raise", invalid="raise"):
           P = softmax(np.array([[1000., 1000.], [1000., 0.]]))
       (np.errstate transforme les warnings de débordement en erreurs : le test
       échoue si exp déborde.)
    2. np.allclose(P, [[0.5, 0.5], [1., 0.]])
    """
    pass


# ---------------------------------------------------------------------------
# Tâche 2 : SoftmaxEntropieCroisee
# ---------------------------------------------------------------------------

def test_perte_valeurs():
    """Valeurs de la perte.

    1. perte = SoftmaxEntropieCroisee()
    2. Z = np.zeros((2, 10)) ; Y : one-hot des classes 3 et 7, construit à la
       main (Y = np.zeros((2, 10)) ; Y[0, 3] = 1 ; Y[1, 7] = 1)
       -> perte proche de np.log(10)
    3. Z = [[2., 1., 0.]], Y = [[1., 0., 0.]] -> proche de -np.log(softmax(Z)[0, 0])
       (≈ 0.4076)
    """
    pass


def test_perte_refuse_mauvaise_forme():
    """Y de forme (2,) au lieu de (2, 3) doit lever une AssertionError.

    with pytest.raises(AssertionError):
        SoftmaxEntropieCroisee().avant(np.zeros((2, 3)), np.array([0, 2]))
    """
    pass


def test_perte_arriere_vaut_p_moins_y_sur_n():
    """Le résultat clé : arriere() == (softmax(Z) - Y) / n.

    Étapes :
    1. rng = np.random.default_rng(0) ; Z = rng.normal(size=(5, 4))
    2. Y = np.eye(4)[rng.integers(0, 4, size=5)]
       (astuce : la ligne c de la matrice identité est le one-hot de c)
    3. perte.avant(Z, Y) ; assert np.allclose(perte.arriere(), (softmax(Z) - Y) / 5)
    4. Vérifiez aussi que chaque ligne de perte.arriere() somme à 0.
    """
    pass


def test_gradient_softmax_entropie():
    """LE test de la séance : dL/dZ à la main contre les différences finies.

    Étapes :
    1. rng = np.random.default_rng(0) ; Z = rng.normal(size=(4, 3))
       Y = np.eye(3)[rng.integers(0, 3, size=4)]
    2. À la main : perte = SoftmaxEntropieCroisee() ; perte.avant(Z, Y) ;
       g_main = perte.arriere().copy()
    3. Numérique : g_num = gradient_numerique(lambda V: perte.avant(V, Y), Z)
    4. assert erreur_relative(g_main, g_num) < 1e-6
       (référence : environ 2e-11 ; si vous trouvez 0.6 exactement, vous avez
       oublié de diviser par n = 4 : (4 - 1) / (4 + 1) = 0.6)

    Ce test valide en une fois le softmax, la perte et la formule (P - Y)/n.
    """
    pass
