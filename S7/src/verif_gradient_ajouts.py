"""Nouveauté de S7 pour verif_gradient.py (tâche 0 : coller à la fin de
S7/src/verif_gradient.py, recopié de S6, puis supprimer ce fichier).
"""
import numpy as np


def gradient_numerique_en_place(f, p, eps=1e-5):
    """Gradient numérique de f() par rapport à un tableau p RANGÉ DANS UN MODÈLE.

    Différence avec gradient_numerique(f, w) : ici, f ne prend AUCUN argument.
    Elle lit les poids directement dans le modèle (par exemple
    f = lambda: modele.perte(tokens, cibles)). On écrit donc chaque valeur
    d'essai DANS le tableau p, puis on remet les vraies valeurs.
    (GUIDE.md, tâche 0, menu « Pourquoi une nouvelle fonction ? »)

    Reçoit : f, une fonction sans argument qui renvoie un float ; p, un
    tableau NumPy du modèle (par exemple modele.parametres()["tete.W"]) ; eps.
    Renvoie : g, de la même forme que p. Après l'appel, p a retrouvé ses valeurs.

    Étapes (5 lignes) :
    1. original = p.copy()
    2. def f_de_w(w): p[...] = w ; return f()
       (p[...] = w copie les valeurs DANS le tableau existant ; « p = w » ne
       ferait que donner un nouveau nom local, le modèle ne verrait rien)
    3. g = gradient_numerique(f_de_w, original)
    4. p[...] = original
    5. renvoyez g

    Valeur de contrôle :
    - p = np.array([1., 2., 3.]) ; f = lambda: float(np.sum(p ** 2))
      gradient_numerique_en_place(f, p) -> environ [2., 4., 6.], et p vaut
      toujours [1., 2., 3.] après l'appel.

    Piège : oublier l'étape 4. Le dernier essai (w - eps dans la dernière
    case) resterait dans le modèle, et tous les tests suivants seraient faussés.
    """
    pass
