"""LE test du jalon de la phase 2 : tous les gradients du micro-modèle, vérifiés.

Lancer depuis S7/ : python -m pytest -v tests/test_gradients_transformer.py

Micro-modèle du plan : d = 8, h = 2, T = 4, L = 1, en float64 (le type par
défaut de NumPy), erreur relative < 1e-5 sur CHAQUE tableau de paramètres.
Référence : 21 tableaux, 973 coefficients, erreur maximale environ 2e-9, 0.3 s.
"""
import numpy as np

# Décommentez quand tout existe :
# from transformer import MiniGPT
# from verif_gradient import erreur_relative, gradient_numerique_en_place


def micro_modele():
    """Le micro-modèle et ses données. Fourni (décommentez le corps).

    Renvoie : (modele, tokens, cibles), avec tokens == [2, 2, 3, 4] et cibles == [0, 0, 4, 4].
    """
    # modele = MiniGPT(5, d_modele=8, h=2, L=1, T_max=4, graine=0)
    # r = np.random.default_rng(1)
    # tokens = r.integers(0, 5, size=4)
    # cibles = r.integers(0, 5, size=4)
    # return modele, tokens, cibles
    pass


def test_cles_identiques():
    """gradients() et parametres() ont exactement les mêmes clés, dans le même ordre, et les mêmes formes.

    1. modele, tokens, cibles = micro_modele() ; modele.perte(tokens, cibles) ; modele.arriere()
    2. list(modele.gradients().keys()) == list(modele.parametres().keys())   (21 clés)
    3. pour chaque clé : gradients()[cle].shape == parametres()[cle].shape
    4. modele.nombre_parametres() == 973
    """
    pass


def test_tous_les_gradients():
    """Chaque tableau de paramètres contre les différences finies.

    1. modele, tokens, cibles = micro_modele()
    2. À la main : perte = modele.perte(tokens, cibles) (≈ 1.6155) ; modele.arriere() ;
       g_main = {cle: g.copy() for cle, g in modele.gradients().items()}
       (le .copy() est indispensable : les appels suivants à perte() réécriraient
       les caches, et un nouvel arriere réécrirait les gradients)
    3. f = lambda: modele.perte(tokens, cibles)
    4. erreurs = {} ; pour chaque (cle, p) de modele.parametres().items() :
           erreurs[cle] = erreur_relative(g_main[cle], gradient_numerique_en_place(f, p))
    5. pire = max(erreurs, key=erreurs.get)
       assert erreurs[pire] < 1e-5, f"gradient faux pour {pire} : {erreurs[pire]:.2e}"
       (le message dit QUEL tableau est faux : GUIDE.md, tâche 4, dernier menu)
    """
    pass


def test_perte_inchangee_apres_verification():
    """La vérification a bien remis tous les poids en place.

    Après test_tous_les_gradients (refaire les étapes 1 à 4 ici), modele.perte(tokens, cibles)
    redonne exactement la perte du début (== , pas seulement proche).
    """
    pass
