"""Brique 3 : la régression logistique, entraînée par descente de gradient.

Un neurone dont l'activation est la sigmoïde : p = sigma(X @ w + b).
Formes : X (n, d), y (n,), w (d,), b scalaire, p (n,).
Voir GUIDE.md, partie 1, pour la théorie et la dérivation de dL/dz = p - y.
"""
import numpy as np


def sigmoide(z):
    """Sigmoïde sigma(z) = 1 / (1 + exp(-z)), stable numériquement."""
    t = np.array(z,dtype=float)
    e = np.exp(-np.abs(t))

    return np.where(t >= 0,1 / (1+e), e/(1+e))


def derivee_sigmoide(z):

    s =sigmoide(z)

    return s*(1-s)


def probabilites(X, w, b):

    z = X @ w + b

    return sigmoide(z)


def cout(X, y, w, b):

    p0 = probabilites(X,w,b)
    p = np.clip(p0,10**-12,1-10**-12)
    n = len(p)

    res = np.mean(y*(np.log(p)) + (1-y)*(np.log(1-p)))

    return (-res)
        

def gradient(X, y, w, b):

    p = probabilites(X,w,b)
    n = X.shape[0]
    grad_w = X.T @ (p - y) / n
    grad_b = np.mean(p-y)

    return (grad_w, grad_b)


def entrainer(X, y, eta, n_iterations):

    d = X.shape[1]
    w = np.zeros(d)

    b = 0.0
    couts = []

    for k in range(n_iterations):

        couts.append(cout(X,y,w,b))
        maj_w,maj_b = gradient(X, y, w, b)
        
        w += -eta * maj_w
        b += -eta * maj_b

    return w,b,couts


