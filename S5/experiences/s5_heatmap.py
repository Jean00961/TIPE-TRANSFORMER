"""Expérience S5 (tâche 4) : la matrice d'attention sur « bonjour le monde ».

Lancer depuis S5/ :  python experiences/s5_heatmap.py
Produit figures/s5_attention.png.

Les poids sont tirés au hasard : la figure montre la MÉCANIQUE (triangle,
lignes qui somment à 1, première ligne (1, 0, ...)), pas un sens linguistique.
On refera cette figure après l'entraînement (S8).
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

# Rend src/ visible quand on lance ce script directement. Fourni.
DOSSIER_S5 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(DOSSIER_S5, "src"))
# from attention import Attention
# from data import tokeniser
# from embedding import Embedding

TEXTE = "bonjour le monde"
D_MODELE = 16
GRAINE = 0


def figure_heatmap():
    """Calcule A sur TEXTE et l'affiche en image, caractères en abscisse et en ordonnée.

    Étapes :
    1. tokens, vocabulaire, stoi, itos = tokeniser(TEXTE)
    2. rng = np.random.default_rng(GRAINE), UN SEUL, utilisé d'abord par
       Embedding(len(vocabulaire), D_MODELE, rng), puis par
       Attention(D_MODELE, D_MODELE, rng) (causal=True par défaut).
    3. X = emb.avant(tokens) ; att.avant(X) ; A = att.A   # (16, 16)
    4. fig, ax = plt.subplots(figsize=(6, 5)) ; im = ax.imshow(A, cmap="viridis") ;
       fig.colorbar(im)
    5. Les caractères sur les axes : T = len(TEXTE) ;
       ax.set_xticks(range(T)) ; ax.set_xticklabels(list(TEXTE))  (idem en y).
       L'espace s'affiche mal : remplacez-le par "␣" dans les étiquettes.
    6. Axes : « position regardée (j) » en abscisse, « position qui regarde (i) »
       en ordonnée ; titre : f"Attention causale, poids aléatoires (d = {D_MODELE}, graine {GRAINE})".
    7. fig.tight_layout() ; fig.savefig(os.path.join(DOSSIER_S5, "figures", "s5_attention.png"), dpi=150)
    8. Affichez avec print : A[1, :2], A[-1].argmax() et A.sum(axis=1).

    Valeurs de contrôle :
    - A[1, :2] -> environ [0.4642, 0.5358]
    - la dernière ligne a son maximum (environ 0.60) en position 3 (le « j »)
    - A.sum(axis=1) -> 1 partout ; triangle supérieur à 0
    """
    pass


if __name__ == "__main__":
    # figure_heatmap()
    pass
