"""Tests de MultiTete. Lancer depuis S6/ : python -m pytest -v tests/test_multi_tete.py"""
import numpy as np

# Décommentez quand les classes existent :
# from attention import Attention, MultiTete


def test_formes_et_valeurs():
    """mha = MultiTete(8, 2, np.random.default_rng(0)) ; X = np.random.default_rng(1).normal(size=(4, 8))

    - mha.avant(X).shape == (4, 8)
    - mha.avant(X)[0, :4] proche de [0.1301, 1.2816, 0.9356, -0.5140] (atol=1e-4)
    - len(mha.tetes) == 2 et mha.tetes[0].Wq.shape == (8, 4)
    - chaque tête a sa propre matrice A, triangulaire inférieure, de forme (4, 4)
    """
    pass


def test_une_tete_redonne_l_attention_de_S5():
    """h = 1 et Wo = identité : on retrouve exactement l'attention de S5.

    1. m1 = MultiTete(8, 1, np.random.default_rng(0)) ; m1.Wo = np.eye(8)
    2. a1 = Attention(8, 8, np.random.default_rng(0))
    3. np.allclose(m1.avant(X), a1.avant(X))
    (GUIDE.md, tâche 1, menu « Pourquoi le test h = 1 marche-t-il ? »)
    """
    pass


def test_nombre_de_parametres_independant_de_h():
    """4 d^2 quel que soit h.

    Pour h dans (1, 2, 4, 8) : MultiTete(8, h, np.random.default_rng(0)) a
    sum(p.size for p in mha.parametres().values()) == 4 * 8 ** 2.
    Et MultiTete(8, 3, ...) lève une AssertionError (8 n'est pas divisible par 3) :
    utilisez « with pytest.raises(AssertionError): ».
    """
    pass
