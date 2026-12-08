"""Tests de LayerNorm. Lancer depuis S6/ : python -m pytest -v tests/test_layernorm.py"""
import numpy as np

# Décommentez quand la classe existe :
# from couches import LayerNorm, Lineaire


def test_layernorm_valeurs():
    """Exemple à la main (GUIDE.md, partie 3.3, menu « la ligne (1, 2, 3, 4) »).

    LayerNorm(4).avant(np.array([[1., 2., 3., 4.], [2., 2., 2., 6.]])) proche de
    [[-1.3416, -0.4472, 0.4472, 1.3416], [-0.5773, -0.5773, -0.5773, 1.7320]] (atol=1e-4)
    """
    pass


def test_moyenne_0_variance_1_par_ligne():
    """Le test du plan.

    1. X = np.random.default_rng(0).normal(3.0, 5.0, size=(6, 10))  (moyenne 3, écart-type 5)
    2. Y = LayerNorm(10).avant(X)
    3. np.allclose(Y.mean(axis=1), 0) et np.allclose(Y.var(axis=1), 1, atol=1e-4)
    """
    pass


def test_gamma_beta():
    """gamma et beta agissent après la normalisation.

    ln = LayerNorm(4) ; ln.gamma[:] = 2.0 ; ln.beta[:] = 1.0
    Pour une ligne quelconque : la sortie a une moyenne 1 et un écart-type environ 2.
    """
    pass


def test_ligne_constante_sans_warning():
    """[[5., 5., 5., 5.]] donne des zéros, sans division par 0.

    with np.errstate(divide="raise", invalid="raise"):
        Y = LayerNorm(4).avant(np.full((1, 4), 5.0))
    np.allclose(Y, 0)
    """
    pass


def test_lineaire_ecart_type():
    """Le nouveau paramètre de Lineaire ne change pas l'ancien comportement.

    - Lineaire(2, 4, np.random.default_rng(0)).W[0] proche de [0.1257, -0.1321, 0.6404, 0.1049]
    - Lineaire(200, 300, np.random.default_rng(0), ecart_type=0.02).W.std() proche de 0.02 (rtol=0.05)
    """
    pass
