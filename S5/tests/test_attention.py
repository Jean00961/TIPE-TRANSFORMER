"""Tests de attention.py. Lancer depuis S5/ : python -m pytest -v tests/test_attention.py

Les 4 propriétés du plan (lignes qui somment à 1, A triangulaire avec masque,
permutation, un seul token), plus un exemple à la main et les formes.
Règle : toujours T différent de d_k, pour qu'un K au lieu de K.T lève une erreur.
"""
import numpy as np

# Décommentez quand les fonctions existent :
# from attention import masque_causal, attention_produit_scalaire, Attention


def test_masque_causal():
    """masque_causal(3) == [[F, T, T], [F, F, T], [F, F, F]] ; dtype booléen ;
    masque_causal(1) == [[False]]."""
    pass


def test_attention_exemple_a_la_main():
    """Q = K = np.eye(2), V = [[1., 2.], [3., 4.]] (GUIDE.md, partie 3.2, menu « Exemple à la main »).

    - sans masque : A proche de [[0.6698, 0.3302], [0.3302, 0.6698]],
      Y proche de [[1.6605, 2.6605], [2.3395, 3.3395]] (atol=1e-4)
    - avec masque : A proche de [[1, 0], [0.3302, 0.6698]], Y[0] == V[0]
    """
    pass


def test_lignes_de_A_somment_a_1():
    """Avec et sans masque, chaque ligne de A est une distribution.

    1. rng = np.random.default_rng(0) ; Q, K, V de forme (6, 4) tirés avec rng.normal
    2. Pour causal dans (False, True) : A >= 0 et np.allclose(A.sum(axis=1), 1)
    """
    pass


def test_masque_rend_A_triangulaire():
    """Avec causal=True, A est triangulaire inférieure.

    - np.allclose(A, np.tril(A)) (tril garde le triangle inférieur, diagonale comprise)
    - A[0] vaut [1, 0, 0, ...] : la position 0 ne voit qu'elle-même
    - donc Y[0] == V[0]
    """
    pass


def test_un_seul_token():
    """T = 1 : A == [[1.]] et Y == V, avec ou sans masque. Q, K, V de forme (1, 3)."""
    pass


def test_classe_attention_formes():
    """La classe : formes et valeurs de départ.

    1. att = Attention(16, 8, np.random.default_rng(0))  (d_k = 8, différent de T)
    2. X = np.random.default_rng(1).normal(size=(5, 16))
    3. att.avant(X).shape == (5, 8) ; att.A.shape == (5, 5)
    4. Attention(16, 16, np.random.default_rng(0)).Wq[0, :4] proche de
       [0.0314, -0.0330, 0.1601, 0.0262] (atol=1e-4)
    """
    pass


def test_permutation():
    """Sans masque, permuter les entrées permute les sorties (GUIDE.md, tâche 3).

    1. att = Attention(16, 8, np.random.default_rng(0), causal=False)
    2. X = np.random.default_rng(2).normal(size=(5, 16)) ; perm = np.array([3, 0, 4, 1, 2])
    3. np.allclose(att.avant(X[perm]), att.avant(X)[perm])
    4. Contre-épreuve : avec causal=True, ce n'est plus vrai (assert not np.allclose(...)).
    """
    pass
