"""Tests de embedding.py. Lancer depuis S5/ : python -m pytest -v tests/test_embedding.py"""
import numpy as np

# Décommentez quand les fonctions existent :
# from data import tokeniser
# from embedding import Embedding
# from verif_gradient import gradient_numerique, erreur_relative

TOKENS_BONJOUR = [1, 8, 7, 4, 8, 10, 9, 0, 5, 3, 0, 6, 8, 7, 2, 3]  # « bonjour le monde »


def test_formes_et_valeurs():
    """Le forward lit les bonnes lignes.

    1. emb = Embedding(11, 8, np.random.default_rng(0))
    2. emb.E[0, :4] proche de [0.1257, -0.1321, 0.6404, 0.1049] (atol=1e-4)
    3. X = emb.avant(TOKENS_BONJOUR) : X.shape == (16, 8)
    4. X[0] est égal à emb.E[1] ; X[1] est égal à X[4] (deux « o »)
    """
    pass


def test_egal_one_hot_fois_E():
    """L'embedding est une couche linéaire sans biais appliquée à un one-hot.

    1. Y = np.zeros((16, 11)) ; Y[np.arange(16), TOKENS_BONJOUR] = 1
    2. np.allclose(Y @ emb.E, emb.avant(TOKENS_BONJOUR))
    """
    pass


def test_arriere_compte_les_repetitions():
    """Chaque symbole reçoit autant de contributions qu'il a d'apparitions.

    1. emb.avant(TOKENS_BONJOUR) ; emb.arriere(np.ones((16, 8)))
    2. emb.dE[:, 0] == [2, 1, 1, 2, 1, 1, 1, 2, 3, 1, 1]
    3. emb.dE.shape == emb.E.shape
    Ce test échoue avec dE[tokens] += G (on obtient 1 partout).
    """
    pass


def test_gradient_embedding():
    """Le backward contre les différences finies (GUIDE.md, tâche 1, menu déroulant).

    1. emb = Embedding(11, 8, np.random.default_rng(0)) ; C = np.random.default_rng(1).normal(size=(16, 8))
    2. À la main : emb.avant(TOKENS_BONJOUR) ; emb.arriere(C) ; g_main = emb.dE.copy()
    3. Numérique : E0 = emb.E.copy() ;
       f(E_essai) : emb.E[...] = E_essai ; renvoie float(np.sum(C * emb.avant(TOKENS_BONJOUR)))
       g_num = gradient_numerique(f, E0) ; puis emb.E[...] = E0
    4. erreur_relative(g_main, g_num) < 1e-7   (référence : environ 1e-11)
    """
    pass
