"""Brique 12 : la self-attention à une tête, avec masque causal (forward seulement).

Voir GUIDE.md, parties 3.2 à 3.5, tâches 2 et 3. Le backward viendra en S7.

    Q = X Wq,  K = X Wk,  V = X Wv          (T, d_k)
    S = Q K^T / sqrt(d_k)                   (T, T)
    S[i, j] = -inf si j > i (masque causal, AVANT le softmax)
    A = softmax(S) ligne par ligne          (T, T)
    Y = A V                                 (T, d_k)

Le softmax est CELUI DE S4, importé tel quel depuis couches.py (tâche 0).

Formes : écrivez-les en commentaire à côté de chaque ligne de code. Deux
sortes de matrices coexistent : (T, d_k), indexées par (position, coordonnée),
et (T, T), indexées par (position qui regarde, position regardée).
"""
import numpy as np

from couches import softmax


def masque_causal(T):
    """Tableau booléen (T, T) : True là où la position i NE DOIT PAS voir j, c'est-à-dire j > i.

    Étape : np.triu(np.ones((T, T), dtype=bool), k=1)
    (triu garde le triangle supérieur ; k=1 exclut la diagonale).

    Valeur de contrôle :
    - masque_causal(3) -> [[False, True,  True ],
                           [False, False, True ],
                           [False, False, False]]

    Piège : k=0 masque aussi la diagonale. La position 0 n'a alors plus
    aucune case visible, sa ligne vaut -inf partout, et le softmax donne nan.
    """
    pass


def attention_produit_scalaire(Q, K, V, causal=False):
    """L'attention proprement dite, à partir de Q, K et V déjà calculés.

    Reçoit : Q, K, V de forme (T, d_k) ; causal (bool).
    Renvoie : le couple (Y, A), avec Y (T, d_k) et A (T, T).

    Étapes :
    1. d_k = Q.shape[1]
    2. S = Q @ K.T / np.sqrt(d_k)                     # (T, T)
    3. Si causal : S = np.where(masque_causal(T), -np.inf, S)
       (np.where(condition, a, b) prend a là où la condition est vraie, b ailleurs)
    4. A = softmax(S)                                 # (T, T), chaque ligne somme à 1
    5. Y = A @ V                                      # (T, d_k)
    6. Renvoyez Y, A

    Valeurs de contrôle (Q = K = np.eye(2), V = [[1., 2.], [3., 4.]]) :
    - causal=False : A -> environ [[0.6698, 0.3302], [0.3302, 0.6698]]
                     Y -> environ [[1.6605, 2.6605], [2.3395, 3.3395]]
      (0.6698 = sigma(1/sqrt(2)) : le lien softmax / sigmoïde de S4)
    - causal=True  : A -> environ [[1., 0.], [0.3302, 0.6698]]
                     Y -> environ [[1., 2.], [2.3395, 3.3395]]
    - un seul token (Q, K, V de forme (1, d_k)) : A == [[1.]] et Y == V

    Pièges :
    - Q @ K au lieu de Q @ K.T : erreur de forme... SAUF si d_k == T, où le
      calcul passe et donne un résultat faux. Testez avec T différent de d_k.
    - Masquer APRÈS le softmax (A * ...) : les lignes ne somment plus à 1.
    - Diviser par np.sqrt(T) au lieu de np.sqrt(d_k).
    - Pas d'avertissement à craindre avec -np.inf : le softmax stable de S4
      retire le maximum de chaque ligne, qui est fini (la diagonale n'est
      jamais masquée), et np.exp(-np.inf) vaut exactement 0.
    """
    pass


class Attention:
    """Une tête d'attention : les trois projections Wq, Wk, Wv et le calcul ci-dessus.

    Attributs : self.Wq, self.Wk, self.Wv (d_modele, d_k) ; self.causal ;
    après avant : self.X, self.Q, self.K, self.V, self.A (gardés pour S7).
    """

    def __init__(self, d_modele, d_k, rng, causal=True):
        """Tire les trois matrices de projection, sans biais.

        Étapes :
        1. e = np.sqrt(1.0 / d_modele)
        2. self.Wq, puis self.Wk, puis self.Wv (DANS CET ORDRE, pour retrouver
           les valeurs de contrôle) : rng.normal(0.0, e, size=(d_modele, d_k))
        3. self.causal = causal

        Pourquoi sqrt(1/d_modele) et pas He (sqrt(2/d)) : pas de ReLU ici.
        Avec des lignes de X de variance 1, chaque coordonnée de q et k a une
        variance d'environ 1 (GUIDE.md, tâche 3).

        Valeur de contrôle :
        - Attention(16, 16, np.random.default_rng(0)).Wq[0, :4]
          -> environ [0.0314, -0.0330, 0.1601, 0.0262]
        """
        pass

    def avant(self, X):
        """Forward d'une tête.

        Reçoit : X de forme (T, d_modele).
        Renvoie : Y de forme (T, d_k).

        Étapes :
        1. self.X = X
        2. self.Q = X @ self.Wq ; self.K = X @ self.Wk ; self.V = X @ self.Wv   # (T, d_k)
        3. Y, self.A = attention_produit_scalaire(self.Q, self.K, self.V, self.causal)
        4. Renvoyez Y

        Valeurs de contrôle :
        - X de forme (5, 16), Attention(16, 16, ...) : Y (5, 16), self.A (5, 5)
        - sur « bonjour le monde » (un seul rng = default_rng(0), utilisé par
          Embedding(11, 16, rng) PUIS Attention(16, 16, rng)) :
          self.A[1, :2] -> environ [0.4642, 0.5358]
        """
        pass
