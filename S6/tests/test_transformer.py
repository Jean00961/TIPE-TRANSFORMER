"""Tests de transformer.py. Lancer depuis S6/ : python -m pytest -v tests/test_transformer.py

Les 4 tests du plan : formes, perte initiale ≈ ln|V|, causalité, nombre de paramètres.
AVANT de lancer test_perte_initiale_proche_de_ln_V : écrire la prédiction
dans journal.md (GUIDE.md, tâche 4).
"""
import numpy as np

# Décommentez quand les classes existent :
# from transformer import Bloc, MiniGPT

TOKENS_BONJOUR = np.array([1, 8, 7, 4, 8, 10, 9, 0, 5, 3, 0, 6, 8, 7, 2, 3])


def test_bloc_formes():
    """Bloc(32, 4, np.random.default_rng(0)) ; X = np.random.default_rng(1).normal(size=(5, 32))

    - sortie (5, 32) ; sortie[0, :3] proche de [-2.1969, 1.4952, -0.7825] (atol=1e-4)
    - sum(p.size for p in bloc.parametres().values()) == 12 * 32**2 + 9 * 32
    """
    pass


def test_formes_du_modele():
    """MiniGPT(11) sur « bonjour le monde ».

    - Z = modele.avant(TOKENS_BONJOUR[:-1]) : Z.shape == (15, 11)
    - Z[0, :4] proche de [0.0375, -0.0598, -0.1433, 0.3883] (atol=1e-4)
    - une séquence de 33 tokens lève une AssertionError (T_max = 32)
    """
    pass


def test_perte_initiale_proche_de_ln_V():
    """Un modèle qui ne sait rien répond presque 1/|V| partout.

    1. MiniGPT(11) : abs(perte(TOKENS_BONJOUR[:-1], TOKENS_BONJOUR[1:]) - np.log(11)) < 0.1
       (référence : 2.3616 contre 2.3979)
    2. MiniGPT(82) : r = np.random.default_rng(1) ; tok = r.integers(0, 82, size=32) ;
       cib = r.integers(0, 82, size=32) ; abs(perte(tok, cib) - np.log(82)) < 0.1
       (référence : 4.4221 contre 4.4067)
    """
    pass


def test_causalite():
    """Modifier le token t ne change AUCUNE sortie de position < t.

    1. modele = MiniGPT(82) ; tok comme ci-dessus (32 tokens)
    2. Z = modele.avant(tok) ; tok2 = tok.copy() ; tok2[10] = (tok2[10] + 1) % 82
    3. Z2 = modele.avant(tok2)
    4. np.array_equal(Z2[:10], Z[:10])   (égalité EXACTE : GUIDE.md, tâche 4, menu)
    5. not np.allclose(Z2[10:], Z[10:])  (référence : écart maximal environ 0.29)
    """
    pass


def test_nombre_de_parametres():
    """Le compte correspond à la formule exacte (GUIDE.md, partie 3.5).

    Pour V dans (11, 82), avec d = 32, L = 2, T_max = 32 :
    MiniGPT(V).nombre_parametres() == L * (12 * d**2 + 9 * d) + V * d + T_max * d + 2 * d + d * V + V
    Valeurs : 26 955 et 31 570.
    """
    pass
