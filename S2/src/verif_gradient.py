"""Brique 4 : vérifier un gradient par différences finies centrées.

Cet outil est GÉNÉRIQUE : il ne connaît rien à la régression logistique.
Il prend n'importe quelle fonction f qui reçoit un vecteur et renvoie un nombre.
On s'en servira jusqu'en S10 pour vérifier tous les gradients à la main.
"""
import numpy as np


def gradient_numerique(f, w, eps=1e-5):
    w= np.asarray(w,dtype=float)
    g= np.zeros_like(w)

    d = g.shape[0]
    memo = []

    for i in range(d):
        w_plus = w.copy()
        w_plus[i] += eps

        w_moins = w.copy()
        w_moins[i] -= eps

        g[i] = (f(w_plus) - f(w_moins))/(2*eps)
    return g
   


def erreur_relative(g1, g2):
    
    G1 = np.linalg.norm(g1)
    G2 = np.linalg.norm(g2)
    G12 = np.linalg.norm(g1 - g2)

    if G1 == 0 and G2 == 0:
        return 0.0
    
    return G12/(G1 + G2)
