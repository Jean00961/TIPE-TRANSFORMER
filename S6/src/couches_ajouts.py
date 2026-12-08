"""Nouveautés de S6 pour couches.py (tâche 0 du GUIDE : coller à la fin de
S6/src/couches.py, recopié de S5, puis supprimer ce fichier).

1. Lineaire reçoit un paramètre facultatif ecart_type (tâche 2, étape 4).
   Ce n'est PAS une nouvelle classe : on modifie le __init__ de votre Lineaire.
2. LayerNorm : nouvelle classe (tâche 2). Forward seulement ; le backward en S7.
3. Chaque classe qui a des poids reçoit une méthode parametres() (voir le
   GUIDE, tâche 1, menu « À quoi sert la méthode parametres() ? »).
"""
import numpy as np


# ---------------------------------------------------------------------------
# 1. À reporter dans votre classe Lineaire (ne collez pas cette classe-ci)
# ---------------------------------------------------------------------------
#
#   def __init__(self, d_entree, d_sortie, rng, ecart_type=None):
#       """Si ecart_type vaut None : init de He, sqrt(2 / d_entree), comme avant.
#       Sinon : on tire W avec cet écart-type (la tête du mini-GPT utilise 0.02,
#       GUIDE.md, partie 3.5).
#
#       Valeurs de contrôle :
#       - Lineaire(2, 4, np.random.default_rng(0)).W[0] -> [0.1257, -0.1321, 0.6404, 0.1049]
#         (inchangé depuis S3)
#       - Lineaire(32, 11, np.random.default_rng(0), ecart_type=0.02).W.std() -> environ 0.02
#       """
#
#   def parametres(self):
#       """Renvoie {"W": self.W, "b": self.b} : les VRAIS tableaux, pas des copies."""


class LayerNorm:
    """Normalisation de chaque ligne : moyenne 0, variance 1, puis échelle gamma et décalage beta.

    Pour chaque ligne x (une position), de dimension d :
        mu = moyenne de x ; sigma = sqrt(variance de x + eps)
        x_chapeau = (x - mu) / sigma ;  y = gamma * x_chapeau + beta

    Attributs : self.gamma (d,), self.beta (d,), self.eps ;
    après avant : self.Xc (x_chapeau, (T, d)) et self.sigma ((T, 1)), gardés pour S7.
    """

    def __init__(self, d, eps=1e-5):
        """gamma = np.ones(d), beta = np.zeros(d), self.eps = eps.

        Au départ, la couche ne fait que normaliser (gamma = 1, beta = 0).
        Pas de rng : rien n'est tiré au hasard.
        """
        pass

    def avant(self, X):
        """Normalise chaque ligne de X.

        Reçoit : X de forme (T, d).
        Renvoie : Y de forme (T, d).

        Étapes :
        1. mu = X.mean(axis=1, keepdims=True)              # (T, 1)
        2. var = X.var(axis=1, keepdims=True)              # (T, 1), divise par d (ddof=0)
        3. self.sigma = np.sqrt(var + self.eps)            # (T, 1)
        4. self.Xc = (X - mu) / self.sigma                 # (T, d)
        5. Renvoyez self.gamma * self.Xc + self.beta       # gamma (d,) diffusé sur chaque ligne

        Valeurs de contrôle (LayerNorm(4)) :
        - X = [[1., 2., 3., 4.], [2., 2., 2., 6.]]
          -> environ [[-1.3416, -0.4472, 0.4472, 1.3416],
                      [-0.5773, -0.5773, -0.5773, 1.7320]]
        - chaque ligne de la sortie : moyenne 0, variance environ 1 (à 1e-5 près)
        - X = [[5., 5., 5., 5.]] -> [[0., 0., 0., 0.]], sans warning (grâce à eps)

        Pièges :
        - axis=0 : on normaliserait les colonnes, c'est-à-dire qu'on mélangerait
          les positions entre elles. Le test de causalité du modèle le détecte.
        - Oublier keepdims=True : mu de forme (T,) ne se soustrait pas ligne par ligne.
        - np.var(..., ddof=1) : divise par d - 1 au lieu de d.
        """
        pass

    def parametres(self):
        """Renvoie {"gamma": self.gamma, "beta": self.beta}."""
        pass
