"""Tests de mlp.py. Lancer depuis S4/ : python -m pytest -v tests/test_mlp.py"""
import numpy as np

# Décommentez quand les classes existent :
# from couches import Lineaire, SoftmaxEntropieCroisee
# from mlp import MLP, charger_mlp
# from verif_gradient import gradient_numerique, erreur_relative


def test_structure():
    """MLP([64, 128, 10]) : 3 couches, pas d'activation en sortie, 9610 paramètres.

    - [type(c).__name__ for c in mlp.couches] == ['Lineaire', 'ReLU', 'Lineaire']
    - mlp.nombre_parametres() == 9610
    - MLP([64, 16, 10]).nombre_parametres() == 1210
    """
    pass


def test_formes_et_predire():
    """Formes du forward et de predire.

    1. mlp = MLP([64, 128, 10]) ; X = np.random.default_rng(0).random((7, 64))
    2. assert mlp.avant(X).shape == (7, 10)
    3. p = mlp.predire(X) : p.shape == (7,), et 0 <= p < 10
    4. p == np.argmax(mlp.avant(X), axis=1)
    """
    pass


def test_gradient_mlp_entier():
    """Le backward du réseau ENTIER, avec la nouvelle perte, contre les différences finies.

    Un petit réseau, pour que le test soit rapide :
    1. mlp = MLP([5, 4, 3], graine=1) ; rng = np.random.default_rng(2)
       X = rng.normal(size=(6, 5)) ; Y = np.eye(3)[rng.integers(0, 3, size=6)]
       perte = SoftmaxEntropieCroisee()
    2. À la main : perte.avant(mlp.avant(X), Y) ; mlp.arriere(perte.arriere())
       (perte initiale ≈ 1.2480)
    3. Pour la couche 0 puis la couche 2 : copiez dW, écrivez f(W_essai) qui
       remplace couche.W, calcule perte.avant(mlp.avant(X), Y), remet le vrai W
       et renvoie la valeur ; comparez avec gradient_numerique(f, couche.W).
    4. assert erreur_relative(...) < 1e-6 (référence : environ 2e-11 et 3e-11)

    C'est le même test qu'en S3 (test_gradient_mlp_entier) : recopiez-le et
    remplacez la perte.
    """
    pass


def test_sauvegarde_et_chargement(tmp_path):
    """Un MLP sauvegardé puis rechargé calcule exactement la même chose.

    tmp_path est fourni par pytest : un dossier temporaire, effacé après le test.
    1. mlp = MLP([64, 16, 10], graine=3) ; chemin = tmp_path / "essai.npz"
    2. mlp.sauvegarder(chemin)
    3. assert list(np.load(chemin).keys()) == ['tailles', 'W0', 'b0', 'W1', 'b1']
    4. m2 = charger_mlp(chemin) ; X = np.random.default_rng(0).random((5, 64))
       assert np.allclose(m2.avant(X), mlp.avant(X))
    5. Les poids sont des COPIES : modifier m2.couches[0].W ne change pas mlp.
    """
    pass
