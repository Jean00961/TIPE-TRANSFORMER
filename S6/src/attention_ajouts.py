"""Nouveautés de S6 pour attention.py (tâche 0 du GUIDE : coller à la fin de
S6/src/attention.py, recopié de S5, puis supprimer ce fichier).

1. Ajoutez à votre classe Attention une méthode parametres() :
       def parametres(self):
           return {"Wq": self.Wq, "Wk": self.Wk, "Wv": self.Wv}
2. MultiTete : nouvelle classe (tâche 1). Forward seulement ; le backward en S7.
"""
import numpy as np


class MultiTete:
    """h têtes d'attention de taille d_k = d_modele / h, concaténées puis projetées par Wo.

        Y_i = tete_i.avant(X)                 (T, d_k)    pour i = 0, ..., h - 1
        Yc  = [Y_0 | Y_1 | ... | Y_{h-1}]     (T, d_modele)   concaténation en COLONNES
        sortie = Yc @ Wo                      (T, d_modele)

    Nombre de paramètres : 3 * d_modele * d_k par tête, donc 3 d^2 pour les h
    têtes, plus d^2 pour Wo : 4 d^2 quel que soit h (GUIDE.md, partie 3.1).

    Attributs : self.tetes (liste de h objets Attention), self.Wo (d_modele, d_modele) ;
    après avant : self.Yc (T, d_modele), gardé pour S7.
    """

    def __init__(self, d_modele, h, rng, causal=True):
        """Crée les h têtes, PUIS Wo (dans cet ordre, pour les valeurs de contrôle).

        Étapes :
        1. assert d_modele % h == 0, "d_modele doit être divisible par h"
        2. d_k = d_modele // h
        3. self.tetes = [Attention(d_modele, d_k, rng, causal) for _ in range(h)]
        4. self.Wo = rng.normal(0.0, np.sqrt(1.0 / d_modele), size=(d_modele, d_modele))

        Valeurs de contrôle (MultiTete(8, 2, np.random.default_rng(0))) :
        - len(self.tetes) == 2 ; self.tetes[0].Wq.shape == (8, 4)
        - self.Wo[0, :3] -> environ [0.3843, -0.0179, -0.1001]
        """
        pass

    def avant(self, X):
        """Forward : chaque tête, concaténation, projection.

        Reçoit : X (T, d_modele). Renvoie : (T, d_modele).

        Étapes :
        1. sorties = [t.avant(X) for t in self.tetes]          # h tableaux (T, d_k)
        2. self.Yc = np.concatenate(sorties, axis=1)           # (T, d_modele)
        3. Renvoyez self.Yc @ self.Wo

        Valeurs de contrôle (MultiTete(8, 2, default_rng(0)),
        X = np.random.default_rng(1).normal(size=(4, 8))) :
        - sortie (4, 8), première ligne -> environ [0.1301, 1.2816, 0.9356, -0.5140, ...]
        - self.tetes[0].A[1, :2] -> environ [0.5106, 0.4894]
        - h = 1 et Wo remplacée par np.eye(8) : la sortie est celle de
          Attention(8, 8, np.random.default_rng(0)).avant(X)

        Piège : axis=0 empile les positions : forme (h * T, d_k), et Wo ne
        s'applique plus (ou, pire, s'applique par hasard si les tailles collent).
        """
        pass

    def parametres(self):
        """Dictionnaire de TOUS les tableaux de poids, avec des noms préfixés.

        Renvoie : {"tete0.Wq": ..., "tete0.Wk": ..., "tete0.Wv": ...,
                   "tete1.Wq": ..., ..., "Wo": self.Wo}

        Étapes :
        1. d = {}
        2. Pour i, t dans enumerate(self.tetes) : pour chaque (nom, tableau) de
           t.parametres().items() : d[f"tete{i}.{nom}"] = tableau
        3. d["Wo"] = self.Wo ; renvoyez d

        Valeur de contrôle : MultiTete(8, 2, ...) -> 7 tableaux, 256 coefficients
        en tout (sum(p.size for p in d.values()) == 4 * 8 ** 2).
        """
        pass
