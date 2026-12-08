"""Brique 7 : les couches du MLP multiclasse.

Deux parties :
1. Lineaire et ReLU : RECOPIEZ le corps de vos classes de S3/src/couches.py
   (tâche 0 du GUIDE). Elles ne changent pas.
2. softmax et SoftmaxEntropieCroisee : la nouveauté de S4 (tâches 1 et 2).

On ne recopie PAS Sigmoide ni EntropieCroiseeBinaire : avec 10 classes, la
sortie du réseau passe par un softmax, et ce softmax est fusionné avec la perte
dans une seule brique (GUIDE.md, partie 3.2, pour savoir pourquoi).

Convention de formes (la même depuis S1) : une LIGNE par exemple.
Z (n, k) : les « logits », un score par classe et par exemple (k = 10 ici).
Y (n, k) : les étiquettes en codage one-hot.
"""
import numpy as np


# ---------------------------------------------------------------------------
# Tâche 0 : recopier S3 (aucune modification)
# ---------------------------------------------------------------------------

class Lineaire:
    """Couche linéaire Z = X @ W + b. Recopiez votre classe de S3, telle quelle.

    Rappel des formes : X (n, d_entree), W (d_entree, d_sortie), b (d_sortie,).
    Rappel du backward, avec G = dL/dZ de forme (n, d_sortie) :
        self.dW = X^T G     self.db = somme des lignes de G     renvoyer G W^T

    Valeur de contrôle (inchangée depuis S3) :
    - Lineaire(2, 4, np.random.default_rng(0)).W[0] -> environ [0.1257, -0.1321, 0.6404, 0.1049]
    """

    def __init__(self, d_entree, d_sortie, rng):
        """Init de He : self.W = rng.normal(0.0, np.sqrt(2.0 / d_entree), size=(d_entree, d_sortie)),
        self.b = zéros. Le même appel EXACT qu'en S3."""
        pass

    def avant(self, X):
        """Met X en cache et renvoie X @ W + b."""
        pass

    def arriere(self, G):
        """Stocke self.dW et self.db, renvoie dX."""
        pass


class ReLU:
    """Activation ReLU. Recopiez votre classe de S3, telle quelle."""

    def avant(self, Z):
        """Met le masque Z > 0 en cache et renvoie max(0, Z)."""
        pass

    def arriere(self, G):
        """Renvoie G * masque (produit terme à terme)."""
        pass


# ---------------------------------------------------------------------------
# Tâche 1 : le softmax stable
# ---------------------------------------------------------------------------

def softmax(Z):
    """Softmax ligne par ligne, stable numériquement.

    Pour chaque ligne z = (z_1, ..., z_k) :
        softmax(z)_j = exp(z_j) / (exp(z_1) + ... + exp(z_k))

    Reçoit : Z de forme (n, k) (un tableau 2D, même pour un seul exemple).
    Renvoie : P de forme (n, k), chaque ligne est une distribution de
    probabilité (coefficients dans [0, 1], somme de la ligne = 1).

    Étapes :
    1. Z = np.asarray(Z, dtype=float).
    2. Soustrayez à chaque ligne son maximum :
           Zc = Z - Z.max(axis=1, keepdims=True)
       C'est l'astuce de stabilité (GUIDE.md, partie 3.1) : le résultat ne
       change pas, mais le plus grand exposant vaut 0, donc exp ne déborde plus.
    3. E = np.exp(Zc), puis divisez chaque ligne par sa somme
       (E.sum(axis=1, keepdims=True)).

    Valeurs de contrôle :
    - softmax(np.array([[1., 2., 3.]])) -> environ [[0.0900, 0.2447, 0.6652]]
    - softmax(np.zeros((1, 4))) -> [[0.25, 0.25, 0.25, 0.25]]
    - softmax(np.array([[1000., 1000.]])) -> [[0.5, 0.5]], SANS warning
    - softmax(np.array([[1000., 0.]])) -> [[1., 0.]], SANS warning
    - softmax(Z + 100) donne le même résultat que softmax(Z)

    Pièges :
    - Oublier keepdims=True : Z.max(axis=1) a la forme (n,), et Z - (n,) avec
      Z de forme (n, k) soustrait... colonne par colonne si n == k, ou lève une
      erreur sinon. Avec keepdims, la forme est (n, 1) : on soustrait bien
      ligne par ligne. Vérifiez dans IDLE : np.ones((2, 3)).max(axis=1).shape
      puis avec keepdims=True.
    - Z.max() (sans axis) prend le maximum de TOUT le tableau : le résultat
      reste juste mathématiquement, mais une ligne de petits scores peut alors
      donner exp(-1000) = 0 partout, puis 0 / 0.
    - axis=0 au lieu de axis=1 : on normaliserait les COLONNES (les exemples
      d'une même classe), ce qui n'a aucun sens.
    """
    pass


# ---------------------------------------------------------------------------
# Tâche 2 : softmax et entropie croisée fusionnés
# ---------------------------------------------------------------------------

class SoftmaxEntropieCroisee:
    """Dernière brique du réseau : softmax puis entropie croisée, en une seule fois.

    L = - (1/n) * somme sur i et j de  Y_ij * ln(P_ij),   avec P = softmax(Z)

    Comme Y est one-hot, seule la classe vraie compte : pour l'exemple i de
    classe c, sa contribution est -ln(P_ic). On pénalise une faible probabilité
    donnée à la bonne classe.

    Le résultat clé (GUIDE.md, partie 3.2) : dL/dZ = (P - Y) / n.
    C'est LA MÊME formule qu'en S2 et S3, mais maintenant en k dimensions.

    Comme EntropieCroiseeBinaire en S3, c'est la fin du graphe :
    avant renvoie un NOMBRE, arriere ne reçoit rien et renvoie dL/dZ.
    Attributs après avant : self.P (n, k) et self.Y (n, k).
    """

    def avant(self, Z, Y):
        """Calcule la perte (un float) à partir des logits Z et des étiquettes one-hot Y.

        Reçoit : Z (n, k), les logits (la sortie de la dernière Lineaire, SANS
        activation) ; Y (n, k), les étiquettes one-hot.
        Renvoie : un float positif.

        Étapes :
        1. assert Z.shape == Y.shape, f"formes différentes : {Z.shape} et {Y.shape}"
           (même protection qu'en S3 : Y doit être one-hot (n, k), pas (n,)).
        2. Calculez le log du softmax, de façon stable :
               Zc = Z - Z.max(axis=1, keepdims=True)
               log_P = Zc - np.log(np.exp(Zc).sum(axis=1, keepdims=True))
           (c'est ln(softmax(Z)) écrit sans jamais calculer ln(0) : voir le
           GUIDE, partie 3.1).
        3. self.P = np.exp(log_P) et self.Y = Y (le cache pour arriere).
        4. Renvoyez float(-np.sum(Y * log_P) / n), avec n = nombre de lignes.

        Valeurs de contrôle :
        - Z = np.zeros((2, 10)), Y = one-hot des classes 3 et 7
          -> ln 10 = 2.302585...  (un réseau qui ne sait rien répond 1/10 partout)
        - Z = [[2., 1., 0.]], Y = [[1., 0., 0.]] -> environ 0.4076 (= -ln 0.6652)
        - Z = [[2., 1., 0.]], Y = [[0., 0., 1.]] -> environ 2.4076 (= -ln 0.0900)
        - Z de forme (2, 3) et Y de forme (2,) -> AssertionError

        Pièges :
        - np.log(softmax(Z)) marche presque toujours, mais donne -inf (et un
          warning) dès qu'une probabilité vaut 0 en flottants, par exemple
          softmax([[1000., 0.]]). La formule de l'étape 2 n'a pas ce problème.
        - Oublier de diviser par n : la perte (et le gradient) grandit avec la
          taille du lot, et le bon pas eta dépendrait de la taille du lot.
        """
        pass

    def arriere(self):
        """Renvoie dL/dZ = (P - Y) / n, de forme (n, k).

        Valeurs de contrôle :
        - après avant(np.zeros((2, 10)), one-hot de [3, 7]) : la première ligne
          vaut 0.05 partout, sauf -0.45 en colonne 3 ((0.1 - 1) / 2).
        - après avant([[2., 1., 0.]], [[1., 0., 0.]]) -> environ [[-0.3348, 0.2447, 0.0900]]

        Remarque : chaque ligne de (P - Y) somme à 0. Pourquoi ? (P et Y sont
        deux distributions de probabilité.) Conséquence : augmenter TOUS les
        logits d'un exemple de la même quantité ne change pas la perte.

        Piège : renvoyer P - Y sans diviser par n. Le test de gradient numérique
        (tâche 2) le détecte : l'erreur relative vaut alors environ 0.6.
        """
        pass
