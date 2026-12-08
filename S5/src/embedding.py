"""Brique 11 : l'embedding, qui transforme des tokens (entiers) en vecteurs.

Voir GUIDE.md, partie 3.1 et tâche 1.

Idée : chaque symbole du vocabulaire a un vecteur de dimension d_modele, rangé
dans une ligne de la matrice E (|V|, d_modele). Pour une séquence de T tokens,
on lit T lignes de E.

C'est une couche linéaire SANS biais dont l'entrée est un one-hot :
    E[tokens] == one_hot(tokens) @ E
On lit la ligne au lieu de faire le produit (qui multiplierait surtout par 0).

Convention de formes : une LIGNE par position dans la séquence.
tokens (T,) entiers ; X = E[tokens] (T, d_modele).
"""
import numpy as np


class Embedding:
    """Table de vecteurs E (n_symboles, d_modele), apprise comme un poids.

    Attributs : self.E ; après avant : self.tokens ; après arriere : self.dE.
    """

    def __init__(self, n_symboles, d_modele, rng):
        """Tire E au hasard.

        Reçoit : n_symboles (|V|, la taille du vocabulaire), d_modele (la
        dimension des vecteurs), rng (un np.random.default_rng créé par
        l'appelant).

        Étape : self.E = rng.normal(0.0, 1.0, size=(n_symboles, d_modele))
        (écart-type 1 : chaque coordonnée d'un vecteur de token est d'ordre 1).

        Valeur de contrôle :
        - Embedding(11, 8, np.random.default_rng(0)).E[0, :4]
          -> environ [0.1257, -0.1321, 0.6404, 0.1049]
          (les mêmes nombres que Lineaire(2, 4, ...) en S3 : même graine et,
          pour une entrée de dimension 2, même écart-type sqrt(2/2) = 1)
        """
        pass

    def avant(self, tokens):
        """Renvoie les vecteurs des tokens, une ligne par position.

        Reçoit : tokens, une liste ou un tableau d'entiers de forme (T,),
        chacun entre 0 et n_symboles - 1.
        Renvoie : X de forme (T, d_modele).

        Étapes :
        1. self.tokens = np.asarray(tokens) (le cache pour arriere).
        2. Renvoyez self.E[self.tokens] (indexation par un tableau d'entiers :
           NumPy renvoie les lignes demandées, dans l'ordre, avec répétitions).

        Valeurs de contrôle (E de Embedding(11, 8, default_rng(0)), tokens de
        « bonjour le monde » = [1, 8, 7, 4, 8, 10, 9, 0, 5, 3, 0, 6, 8, 7, 2, 3]) :
        - X.shape == (16, 8)
        - X[0, :4] -> environ [-0.7037, -1.2654, -0.6233, 0.0413]  (c'est E[1], le « b »)
        - X[1] et X[4] sont égaux (deux « o »)
        """
        pass

    def arriere(self, G):
        """Calcule self.dE, le gradient de la perte par rapport à E. Ne renvoie rien.

        Reçoit : G = dL/dX de forme (T, d_modele).

        Formule (GUIDE.md, partie 3.1) : dE = one_hot(tokens)^T @ G, de forme
        (n_symboles, d_modele). La ligne i de dE est la SOMME des lignes de G
        aux positions où le token vaut i.

        Étapes :
        1. self.dE = np.zeros_like(self.E)
        2. np.add.at(self.dE, self.tokens, G)
           (pour chaque position t : self.dE[tokens[t]] += G[t], en comptant
           vraiment chaque répétition)

        Valeurs de contrôle (mêmes E et tokens, G = np.ones((16, 8))) :
        - self.dE[:, 0] -> [2, 1, 1, 2, 1, 1, 1, 2, 3, 1, 1]
          (le nombre d'apparitions de chaque symbole : 3 « o », 2 espaces...)

        Pièges :
        - self.dE[self.tokens] += G NE compte PAS les répétitions : on obtient
          1 partout dans la colonne 0. Même piège que la matrice de confusion de S4.
        - Ne rien renvoyer : on ne dérive pas par rapport à des entiers.
          L'embedding est toujours la première couche du réseau.
        """
        pass
