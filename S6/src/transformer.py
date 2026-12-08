"""Brique 13 : le bloc du Transformer et le mini-GPT complet (forward seulement).

Voir GUIDE.md, parties 3.4 et 3.5, tâches 3 et 4. Le backward viendra en S7.

Avant de commencer, ajoutez à votre classe Embedding (embedding.py) :
    def parametres(self):
        return {"E": self.E}

Le bloc pre-norm (à la GPT-2) :
    X1 = X  + MHA(LN1(X))
    X2 = X1 + MLP(LN2(X1)),    MLP(Z) = ReLU(Z W1 + b1) W2 + b2,  d -> 4d -> d

Le modèle :
    tokens (T,) -> E[tokens] + P[0..T-1] -> L blocs -> LN_f -> tête (d, |V|) -> logits (T, |V|)
"""
import numpy as np

from attention import MultiTete
from couches import LayerNorm, Lineaire, ReLU, SoftmaxEntropieCroisee
from embedding import Embedding


def prefixer(prefixe, dictionnaire):
    """Ajoute « prefixe. » devant chaque clé. Fourni.

    prefixer("ln1", {"gamma": g, "beta": b}) -> {"ln1.gamma": g, "ln1.beta": b}
    """
    return {f"{prefixe}.{cle}": valeur for cle, valeur in dictionnaire.items()}


class Bloc:
    """Un bloc pre-norm : attention multi-tête puis MLP de position, chacun avec sa connexion résiduelle.

    Attributs : self.ln1, self.mha, self.ln2, self.lin1, self.relu, self.lin2.
    """

    def __init__(self, d_modele, h, rng):
        """Crée les briques, DANS CET ORDRE (le rng est consommé dans cet ordre) :

        1. self.ln1 = LayerNorm(d_modele)
        2. self.mha = MultiTete(d_modele, h, rng)          (causal par défaut)
        3. self.ln2 = LayerNorm(d_modele)
        4. self.lin1 = Lineaire(d_modele, 4 * d_modele, rng)
        5. self.relu = ReLU()
        6. self.lin2 = Lineaire(4 * d_modele, d_modele, rng)
        """
        pass

    def avant(self, X):
        """Forward du bloc.

        Reçoit : X (T, d_modele). Renvoie : (T, d_modele).

        Étapes :
        1. X = X + self.mha.avant(self.ln1.avant(X))
        2. renvoyez X + self.lin2.avant(self.relu.avant(self.lin1.avant(self.ln2.avant(X))))

        Valeur de contrôle (Bloc(32, 4, np.random.default_rng(0)),
        X = np.random.default_rng(1).normal(size=(5, 32))) :
        - sortie (5, 32), première ligne -> environ [-2.1969, 1.4952, -0.7825, ...]

        Pièges :
        - oublier « X + » : plus de connexion résiduelle (la valeur de contrôle change) ;
        - écrire X = self.ln1.avant(X) puis X = X + self.mha.avant(X) : le flux
          résiduel est normalisé, c'est du post-norm déguisé.
        """
        pass

    def parametres(self):
        """Tous les tableaux du bloc, préfixés par le nom de la brique.

        Étapes : d = {} ; pour (nom, brique) dans [("ln1", self.ln1), ("mha", self.mha),
        ("ln2", self.ln2), ("lin1", self.lin1), ("lin2", self.lin2)] :
        d.update(prefixer(nom, brique.parametres())) ; renvoyez d.
        (La ReLU n'a pas de poids.)

        Valeur de contrôle : Bloc(32, 4, ...) -> 12 576 coefficients = 12 * 32**2 + 9 * 32.
        """
        pass


class MiniGPT:
    """Le modèle complet : deux embeddings, L blocs, une LayerNorm finale et la tête de sortie.

    Attributs : self.n_symboles, self.T_max, self.emb_tok, self.emb_pos,
    self.blocs (liste), self.ln_f, self.tete, self.fonction_perte.
    """

    def __init__(self, n_symboles, d_modele=32, h=4, L=2, T_max=32, graine=0):
        """Crée les briques avec UN SEUL rng, DANS CET ORDRE :

        1. rng = np.random.default_rng(graine) ; self.n_symboles = n_symboles ; self.T_max = T_max
        2. self.emb_tok = Embedding(n_symboles, d_modele, rng)     # E, (|V|, d)
        3. self.emb_pos = Embedding(T_max, d_modele, rng)          # P, (T_max, d)
        4. self.blocs = [Bloc(d_modele, h, rng) for _ in range(L)]
        5. self.ln_f = LayerNorm(d_modele)
        6. self.tete = Lineaire(d_modele, n_symboles, rng, ecart_type=0.02)
           (petits poids : logits proches de 0, softmax presque uniforme,
           perte initiale proche de ln |V| : GUIDE.md, partie 3.5)
        7. self.fonction_perte = SoftmaxEntropieCroisee()
        """
        pass

    def avant(self, tokens):
        """Forward : des tokens aux logits.

        Reçoit : tokens, entiers de forme (T,), avec T <= T_max.
        Renvoie : les logits Z de forme (T, n_symboles).

        Étapes :
        1. tokens = np.asarray(tokens) ; T = len(tokens)
        2. assert T <= self.T_max, f"séquence de {T} tokens, au plus {self.T_max}"
        3. X = self.emb_tok.avant(tokens) + self.emb_pos.avant(np.arange(T))   # (T, d)
        4. pour chaque bloc : X = bloc.avant(X)
        5. renvoyez self.tete.avant(self.ln_f.avant(X))

        Valeurs de contrôle (MiniGPT(11), entrée = les 15 premiers tokens de
        « bonjour le monde » : [1, 8, 7, 4, 8, 10, 9, 0, 5, 3, 0, 6, 8, 7, 2]) :
        - Z.shape == (15, 11)
        - Z[0, :4] -> environ [0.0375, -0.0598, -0.1433, 0.3883]
        """
        pass

    def perte(self, tokens, cibles):
        """Entropie croisée moyenne sur les T positions (un float).

        Reçoit : tokens (T,) et cibles (T,), les tokens décalés d'un cran
        (cibles[t] est le caractère qui suit tokens[t]).

        Étapes :
        1. Z = self.avant(tokens)
        2. Y = np.eye(self.n_symboles)[cibles]      # one-hot (T, |V|) : la ligne cibles[t] de l'identité
        3. renvoyez self.fonction_perte.avant(Z, Y)

        Valeurs de contrôle :
        - MiniGPT(11), t = tokens de « bonjour le monde » : perte(t[:-1], t[1:])
          -> environ 2.3616 (ln 11 ≈ 2.3979)
        - MiniGPT(82), r = np.random.default_rng(1) ; tok = r.integers(0, 82, size=32) ;
          cib = r.integers(0, 82, size=32) : perte -> environ 4.4221 (ln 82 ≈ 4.4067)
        """
        pass

    def parametres(self):
        """Tous les tableaux du modèle, préfixés.

        Ordre et préfixes : "emb_tok", "emb_pos", "bloc0", "bloc1", ..., "ln_f", "tete".
        Exemple de clés : "emb_tok.E", "bloc0.mha.tete0.Wq", "bloc1.lin2.b", "tete.W".

        Valeur de contrôle : MiniGPT(11).parametres() contient 48 tableaux.
        """
        pass

    def nombre_parametres(self):
        """Nombre total de coefficients : sum(p.size for p in self.parametres().values()), en int.

        Valeurs de contrôle : MiniGPT(11) -> 26 955 ; MiniGPT(82) -> 31 570.
        Formule exacte (GUIDE.md, partie 3.5) :
        L (12 d^2 + 9 d) + |V| d + T_max d + 2 d + d |V| + |V|
        """
        pass
