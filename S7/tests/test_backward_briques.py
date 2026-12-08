"""Une brique, un test de gradient. Lancer depuis S7/ : python -m pytest -v tests/test_backward_briques.py

ORDRE STRICT : on n'écrit le test (et la brique) suivant que si le précédent passe.

Méthode commune (la même qu'en S3) : une perte artificielle L = np.sum(C * sortie),
avec C tiré au hasard. Son gradient par rapport à la sortie vaut C : on appelle
brique.arriere(C). Puis on compare chaque gradient à la main avec
gradient_numerique_en_place(f, tableau), où f = lambda: float(np.sum(C * brique.avant(X))).
Seuil : erreur relative < 1e-7 (références : environ 1e-11).
"""
import numpy as np

# Décommentez au fur et à mesure :
# from attention import Attention, MultiTete
# from couches import LayerNorm, softmax, softmax_arriere
# from transformer import Bloc
# from verif_gradient import erreur_relative, gradient_numerique, gradient_numerique_en_place


def test_gradient_numerique_en_place():
    """L'outil de la tâche 0.

    p = np.array([1., 2., 3.]) ; f = lambda: float(np.sum(p ** 2))
    - gradient_numerique_en_place(f, p) proche de [2., 4., 6.]
    - après l'appel, p vaut toujours [1., 2., 3.] (np.array_equal)
    """
    pass


# ---------------------------------------------------------------------------
# Tâche 1 : softmax
# ---------------------------------------------------------------------------

def test_softmax_arriere_exemple():
    """softmax_arriere([[0.5, 0.5]], [[1., 0.]]) proche de [[0.25, -0.25]]."""
    pass


def test_softmax_arriere_lignes_somment_a_0():
    """rng = np.random.default_rng(0) ; Z, C de forme (3, 4) ; S = softmax(Z)

    - softmax_arriere(S, C)[0] proche de [-0.2550, 0.1708, -0.0186, 0.1028] (atol=1e-4)
    - np.allclose(softmax_arriere(S, C).sum(axis=1), 0)
    - G constant (np.ones((3, 4))) -> résultat nul
    """
    pass


def test_gradient_softmax():
    """L = np.sum(C * softmax(Z)) : gradient_numerique(lambda z: ..., Z) contre softmax_arriere(softmax(Z), C).

    Erreur relative < 1e-7 (référence : 3e-11). Ici gradient_numerique de S3
    suffit : la fonction prend directement Z en argument.
    """
    pass


# ---------------------------------------------------------------------------
# Tâche 2 : attention à une tête
# ---------------------------------------------------------------------------

def test_gradient_attention():
    """rng = np.random.default_rng(0) ; att = Attention(6, 4, rng) ;
    X = rng.normal(size=(5, 6)) ; C = rng.normal(size=(5, 4))  (dans cet ordre)

    1. À la main : att.avant(X) ; dX = att.arriere(C) ; copier dX et att.gradients()
       (valeurs : dWv[0, :3] ≈ [-1.2725, 0.1447, -2.1219])
    2. f = lambda: float(np.sum(C * att.avant(X)))
    3. Pour Wq, Wk, Wv : erreur_relative(gradient_numerique_en_place(f, att.Wq), dWq) < 1e-7, etc.
    4. Pour X aussi : gradient_numerique_en_place(f, X) contre dX.
    5. Recommencer avec att.causal = False.
    """
    pass


# ---------------------------------------------------------------------------
# Tâche 3 : LayerNorm
# ---------------------------------------------------------------------------

def test_gradient_layernorm():
    """rng = np.random.default_rng(0) ; ln = LayerNorm(5) ;
    ln.gamma[...] = rng.normal(size=5) ; ln.beta[...] = rng.normal(size=5) ;
    X = rng.normal(size=(4, 5)) ; C = rng.normal(size=(4, 5))

    - gradients de X, gamma et beta contre les différences finies (< 1e-7)
    - chaque ligne de dX somme à 0
    gamma et beta ALÉATOIRES : avec gamma = 1, l'oubli de gamma passerait inaperçu.
    """
    pass


# ---------------------------------------------------------------------------
# Tâche 4 : multi-tête et bloc
# ---------------------------------------------------------------------------

def test_gradient_multi_tete():
    """rng = np.random.default_rng(0) ; mha = MultiTete(8, 2, rng) ;
    X = rng.normal(size=(4, 8)) ; C = rng.normal(size=(4, 8))

    - X, Wo et chacun des tableaux de mha.parametres() (boucle sur les clés)
    - les clés de mha.gradients() sont celles de mha.parametres()
    """
    pass


def test_gradient_bloc():
    """rng = np.random.default_rng(0) ; b = Bloc(8, 2, rng) ;
    X = rng.normal(size=(4, 8)) ; C = rng.normal(size=(4, 8))

    - b.arriere(C)[0, :3] proche de [-0.4735, -0.7139, -0.8942]
    - X et les 15 tableaux de b.parametres() (référence : erreur maximale 1e-10)
    """
    pass
