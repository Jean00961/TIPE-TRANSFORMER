"""Brique 8 : les données réelles, les chiffres manuscrits 8x8.

Le jeu de données « digits » contient 1797 images de chiffres écrits à la main,
de 8 x 8 pixels en niveaux de gris (de 0 à 16). On le charge avec scikit-learn,
qui ne sert QU'À ÇA : tout le reste (réseau, entraînement, mesures) est à nous.

Installation (une fois) :
    & "$env:LOCALAPPDATA\\Programs\\Python\\Python311\\python.exe" -m pip install scikit-learn

Voir GUIDE.md, partie 3.4, pour le découpage train / validation / test.
"""
import numpy as np


def charger_chiffres():
    """Charge les 1797 images, aplaties et normalisées, et leurs étiquettes.

    Reçoit : rien.
    Renvoie : (X, y)
    - X de forme (1797, 64) : une ligne par image, les 8 x 8 pixels mis bout à
      bout, ligne de l'image après ligne de l'image. Valeurs dans [0, 1].
    - y de forme (1797,) : le chiffre représenté (un entier de 0 à 9).

    Étapes (version A, avec scikit-learn) :
    1. from sklearn.datasets import load_digits  (dans la fonction : ainsi le
       reste du fichier marche même sans scikit-learn)
    2. donnees = load_digits()
    3. X = donnees.data / 16.0  (normalisation : les pixels vont de 0 à 16)
    4. y = donnees.target.astype(int)

    Version B, si scikit-learn ne s'installe pas (réseau du lycée) : le dossier
    S4/donnees/ contient une copie exacte du jeu, chiffres.npz. Remplacez les
    étapes 1 et 2 par :
        dossier_s4 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        donnees = np.load(os.path.join(dossier_s4, "donnees", "chiffres.npz"))
    puis X = donnees["X"] / 16.0 et y = donnees["y"].astype(int) (ajoutez
    « import os » en haut du fichier). Les valeurs de contrôle sont les mêmes.
    Source des données : UCI, « Optical Recognition of Handwritten Digits »
    (Alpaydin et Kaynak, 1998), licence CC BY 4.0.

    Valeurs de contrôle :
    - X.shape == (1797, 64), X.min() == 0.0, X.max() == 1.0
    - y[:12] -> [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1]
    - np.bincount(y) -> [178, 182, 177, 183, 181, 182, 181, 179, 174, 180]
      (les 10 classes sont presque équilibrées : environ 180 images chacune)
    - (X[0] * 16).reshape(8, 8) : on doit reconnaître un 0. Essayez dans IDLE :
          import matplotlib.pyplot as plt
          plt.imshow(X[0].reshape(8, 8), cmap="gray_r") ; plt.show()

    Piège : donnees.images a la forme (1797, 8, 8) ; c'est donnees.data qui est
    déjà aplati en (1797, 64). Le MLP veut une ligne par exemple.
    """
    pass


def one_hot(y, k=10):
    """Codage one-hot : l'étiquette c devient le vecteur de k zéros avec un 1 en position c.

    Reçoit : y de forme (n,), des entiers entre 0 et k - 1 ; k le nombre de classes.
    Renvoie : Y de forme (n, k), des flottants 0. et 1.

    Étapes :
    1. Y = np.zeros((len(y), k))
    2. Mettez un 1 en (i, y[i]) pour chaque i. Sans boucle :
           Y[np.arange(len(y)), y] = 1.0
       (indexation par deux tableaux : la case (np.arange(n)[i], y[i]) pour chaque i).
       Une boucle for marche aussi : commencez par elle si l'indexation vous
       paraît obscure, puis comparez.

    Valeurs de contrôle :
    - one_hot(np.array([2, 0]), 4) -> [[0., 0., 1., 0.], [1., 0., 0., 0.]]
    - pour tout y : one_hot(y).sum(axis=1) vaut 1 partout,
      et one_hot(y).argmax(axis=1) redonne y.

    Piège : Y[:, y] = 1 (sans np.arange) met des 1 dans des COLONNES entières.
    """
    pass


def decouper(X, y, graine=0):
    """Découpe le jeu en entraînement (60 %), validation (20 %) et test (20 %), au hasard.

    Reçoit : X (n, d), y (n,), graine (pour np.random.default_rng).
    Renvoie : le 6-uplet (X_train, y_train, X_val, y_val, X_test, y_test).

    Étapes :
    1. n = len(y) ; perm = np.random.default_rng(graine).permutation(n)
       (une permutation aléatoire des indices 0, ..., n - 1).
    2. n_train = int(0.6 * n) ; n_val = int(0.2 * n) ; le test prend le reste.
    3. Les indices d'entraînement sont perm[:n_train], ceux de validation
       perm[n_train:n_train + n_val], ceux de test perm[n_train + n_val:].
    4. Renvoyez X[indices], y[indices] pour chacun des trois.

    Valeurs de contrôle (avec X, y = charger_chiffres() et graine = 0) :
    - tailles : 1078, 359, 360 (int(0.6 * 1797) = 1078, int(0.2 * 1797) = 359)
    - y_train[:10] -> [6, 6, 6, 2, 5, 6, 6, 2, 2, 1]
    - y_val[:5] -> [3, 0, 0, 3, 0] ; y_test[:5] -> [0, 8, 8, 9, 8]
    - les trois ensembles d'indices sont disjoints et leur réunion est tout le jeu.

    Pièges :
    - Ne PAS mélanger X et y séparément (deux permutations différentes) :
      chaque image perdrait son étiquette. Une seule permutation, appliquée
      aux deux.
    - Ne pas découper sans mélanger : le fichier est rangé 0, 1, 2, ..., 9,
      0, 1, ... ; ici ce serait presque équilibré par chance, mais sur
      beaucoup de jeux de données réels, l'ordre n'est pas aléatoire.
    - La graine est FIXE : le jeu de test est toujours le même, d'une séance à
      l'autre. Les mesures restent comparables pendant toute la phase
      d'élagage (S9 à S11).
    """
    pass
