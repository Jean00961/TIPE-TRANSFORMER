"""Expérience S4 : le MLP de référence sur les chiffres manuscrits.

1. entrainer_reference : entraîne le 64-128-10, mesure la précision en TEST
   (une seule fois), et sauvegarde modeles/mlp_ref.npz (tâche 7)
2. figure_courbes : coût et précision, entraînement et validation, par époque
   -> figures/s4_courbes.png (tâche 7)
3. figure_confusion : la matrice de confusion du test
   -> figures/s4_confusion.png (tâche 8)
4. figure_erreurs : les images du test mal classées -> figures/s4_erreurs.png (BONUS B1)

Lancer depuis S4/ :  python experiences/s4_chiffres.py
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

# Rend src/ visible quand on lance ce script directement. Fourni.
DOSSIER_S4 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(DOSSIER_S4, "src"))
# from donnees_chiffres import charger_chiffres, decouper
# from entrainement import entrainer, matrice_confusion, precision
# from mlp import MLP

CHEMIN_MODELE = os.path.join(DOSSIER_S4, "modeles", "mlp_ref.npz")
DOSSIER_FIGURES = os.path.join(DOSSIER_S4, "figures")

# Les hyperparamètres du modèle de référence. Ils sont écrits ICI, une seule
# fois, et repris dans les titres des figures : une figure doit se suffire à
# elle-même pour être reproduite.
TAILLES = [64, 128, 10]
ETA = 0.1
N_EPOQUES = 30
TAILLE_LOT = 32
GRAINE = 0


def entrainer_reference():
    """Entraîne le modèle de référence, le sauvegarde et renvoie ce qu'il faut pour les figures.

    Renvoie : (mlp, historique, X_test, y_test).

    Étapes :
    1. X, y = charger_chiffres() ; découpage avec la graine GRAINE.
    2. mlp = MLP(TAILLES, graine=GRAINE) ; historique = entrainer(...) avec les
       constantes ci-dessus (sur train et validation SEULEMENT).
    3. Mesurez la précision en test (UNE fois) et affichez-la avec print, ainsi
       que la précision de validation finale et le nombre de paramètres.
    4. os.makedirs(os.path.dirname(CHEMIN_MODELE), exist_ok=True), puis
       mlp.sauvegarder(CHEMIN_MODELE).

    Valeurs de contrôle : 9610 paramètres ; validation ≈ 0.9638 ; test ≈ 0.9806.
    NOTEZ la précision de test dans journal.md : c'est la référence de toute la
    phase d'élagage (S9 à S11). Chaque modèle élagué sera comparé à ce nombre.
    """
    pass


def figure_courbes(historique):
    """Deux panneaux côte à côte : coût, puis précision, en fonction de l'époque.

    Étapes :
    1. fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    2. epoques = np.arange(1, N_EPOQUES + 1)
    3. ax1 : cout_train et cout_val (deux courbes, avec label=...), ax1.legend().
    4. ax2 : precision_train et precision_val ; une ligne horizontale à 0.95
       (ax2.axhline(0.95, ls="--", color="gray")) : le jalon.
    5. Axes titrés (« époque », « coût (entropie croisée) », « précision ») et
       un titre général avec les hyperparamètres :
       fig.suptitle(f"MLP {TAILLES}, eta = {ETA}, lots de {TAILLE_LOT}, graine {GRAINE}")
    6. fig.tight_layout() ; fig.savefig(os.path.join(DOSSIER_FIGURES, "s4_courbes.png"), dpi=150)

    À observer : l'écart entre les courbes d'entraînement et de validation.
    Il grandit avec les époques : c'est le début du surapprentissage
    (GUIDE.md, partie 3.4). Est-il grave ici ?
    """
    pass


def figure_confusion(mlp, X_test, y_test):
    """La matrice de confusion du test, en image, avec le nombre écrit dans chaque case.

    Étapes :
    1. M = matrice_confusion(y_test, mlp.predire(X_test))
    2. fig, ax = plt.subplots(figsize=(6, 5)) ; im = ax.imshow(M, cmap="Blues")
       fig.colorbar(im)
    3. Le nombre dans chaque case : deux boucles i, j et
       ax.text(j, i, M[i, j], ha="center", va="center"). Attention à l'ordre :
       en abscisse la colonne j (classe prédite), en ordonnée la ligne i
       (vraie classe).
    4. ax.set_xticks(range(10)), ax.set_yticks(range(10)), axes titrés
       « classe prédite » et « vraie classe », titre avec la précision.
    5. Enregistrez figures/s4_confusion.png.

    Valeur de contrôle (référence) : 353 sur la diagonale, 7 erreurs en tout,
    toutes isolées (aucune case hors diagonale ne dépasse 1). Quatre de ces
    erreurs sont des chiffres pris pour un 8.
    """
    pass


def figure_erreurs(mlp, X_test, y_test):
    """BONUS B1 : afficher les images mal classées, avec « vrai / prédit » en titre.

    Étapes :
    1. predit = mlp.predire(X_test) ; erreurs = np.where(predit != y_test)[0]
    2. Une grille de petits panneaux (plt.subplots(1, len(erreurs))), un par
       erreur : ax.imshow(X_test[i].reshape(8, 8), cmap="gray_r"),
       ax.set_title(f"vrai {y_test[i]}, prédit {predit[i]}"), ax.axis("off").
    3. Enregistrez figures/s4_erreurs.png.

    Question pour le journal : un humain aurait-il fait mieux sur ces images
    de 8 x 8 pixels ?
    """
    pass


if __name__ == "__main__":
    # Décommentez au fur et à mesure :
    # mlp, historique, X_test, y_test = entrainer_reference()
    # figure_courbes(historique)
    # figure_confusion(mlp, X_test, y_test)
    # figure_erreurs(mlp, X_test, y_test)
    pass
