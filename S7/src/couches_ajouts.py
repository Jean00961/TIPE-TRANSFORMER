"""Nouveautés de S7 pour couches.py (tâche 0 : intégrer dans S7/src/couches.py,
recopié de S6, puis supprimer ce fichier).

1. softmax_arriere : une FONCTION, à coller après softmax (tâche 1).
2. Lineaire.gradients et LayerNorm.arriere / LayerNorm.gradients : des
   MÉTHODES, à coller À L'INTÉRIEUR des classes (tâches 3 et 4).
"""
import numpy as np


def softmax_arriere(S, G):
    """Backward du softmax ligne par ligne, SANS entropie croisée derrière.

    Reçoit : S = softmax(Z), la sortie du forward, de forme (T, T) (ou (n, k)) ;
    G = dL/dS, le gradient qui arrive d'en haut, de même forme.
    Renvoie : dZ = dL/dZ, de même forme.

    Formule (GUIDE.md, partie 3.1) : pour chaque ligne,
        dz_i = s_i * (g_i - somme_j g_j s_j)
    En NumPy, une ligne : S * (G - np.sum(G * S, axis=1, keepdims=True))

    Valeurs de contrôle :
    - S = [[0.5, 0.5]], G = [[1., 0.]] -> [[0.25, -0.25]]
    - rng = np.random.default_rng(0) ; Z = rng.normal(size=(3, 4)) ; C = rng.normal(size=(3, 4)) ;
      softmax_arriere(softmax(Z), C)[0] -> environ [-0.2550, 0.1708, -0.0186, 0.1028]
    - chaque ligne du résultat somme à 0
    - G constant sur une ligne -> 0 sur cette ligne
    - là où S vaut 0 (positions masquées), le résultat vaut exactement 0

    Pièges :
    - G @ S (produit matriciel) au lieu de G * S (terme à terme) : avec des
      matrices carrées (T, T), aucune erreur de forme.
    - np.sum(G * S) sans axis : une seule somme pour toute la matrice.
    """
    pass


# ---------------------------------------------------------------------------
# À coller DANS la classe Lineaire
# ---------------------------------------------------------------------------
#
#   def gradients(self):
#       """Renvoie {"W": self.dW, "b": self.db}, dans le même ordre que parametres().
#       À appeler APRÈS arriere (avant, self.dW n'existe pas)."""


# ---------------------------------------------------------------------------
# À coller DANS la classe LayerNorm
# ---------------------------------------------------------------------------
#
#   def arriere(self, G):
#       """Backward de LayerNorm (GUIDE.md, partie 3.3).
#
#       Reçoit : G = dL/dY de forme (T, d).
#       Renvoie : dX de forme (T, d). Stocke self.dgamma (d,) et self.dbeta (d,).
#
#       Étapes (self.Xc et self.sigma viennent du forward) :
#       1. self.dgamma = np.sum(G * self.Xc, axis=0)
#       2. self.dbeta = np.sum(G, axis=0)
#       3. dXc = G * self.gamma                                      # (T, d)
#       4. renvoyez (dXc - dXc.mean(axis=1, keepdims=True)
#                    - self.Xc * np.mean(dXc * self.Xc, axis=1, keepdims=True)) / self.sigma
#
#       Valeurs de contrôle : rng = np.random.default_rng(0) ; ln = LayerNorm(5) ;
#       ln.gamma[...] = rng.normal(size=5) ; ln.beta[...] = rng.normal(size=5) ;
#       X = rng.normal(size=(4, 5)) ; C = rng.normal(size=(4, 5)) ;
#       ln.avant(X) ; dX = ln.arriere(C) :
#       - dX[0, :3] -> environ [-0.1071, 0.0270, 0.0470]
#       - ln.dgamma[:3] -> environ [-0.1331, 1.1511, -4.0311]
#       - ln.dbeta[:3] -> environ [-2.2272, 2.1089, 3.0173]
#       - chaque ligne de dX somme à 0
#
#       Diagnostic (erreur relative sur dX) : 0.46 = gradient naïf G * gamma / sigma ;
#       0.45 = terme en Xc oublié ; 0.15 = moyenne oubliée ; 0.72 = gamma oublié.
#
#       Pièges : axis=0 pour les moyennes de l'étape 4 (elles sont PAR LIGNE) ;
#       axis=1 pour dgamma et dbeta (ils sont sommés sur les LIGNES, donc axis=0).
#       """
#
#   def gradients(self):
#       """Renvoie {"gamma": self.dgamma, "beta": self.dbeta}."""
