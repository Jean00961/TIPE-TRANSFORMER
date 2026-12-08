"""Nouveautés de S7 pour transformer.py et embedding.py (tâche 4 : intégrer,
puis supprimer ce fichier).

Des MÉTHODES à coller À L'INTÉRIEUR des classes Embedding, Bloc et MiniGPT.
"""

# ---------------------------------------------------------------------------
# À coller DANS la classe Embedding (embedding.py)
# ---------------------------------------------------------------------------
#
#   def gradients(self):
#       """Renvoie {"E": self.dE}. (arriere existe depuis S5.)"""


# ---------------------------------------------------------------------------
# À coller DANS la classe Bloc
# ---------------------------------------------------------------------------
#
#   def arriere(self, G):
#       """Backward du bloc pre-norm, dans l'ordre INVERSE du forward (GUIDE.md, partie 3.4).
#
#       Reçoit : G = dL/dX2 de forme (T, d). Renvoie : dL/dX de forme (T, d).
#
#       Rappel du forward :  X1 = X + MHA(LN1(X))  ;  X2 = X1 + MLP(LN2(X1))
#
#       Étapes :
#       1. Deuxième connexion résiduelle : le gradient se recopie dans les deux branches.
#          dX1 = G + self.ln2.arriere(self.lin1.arriere(self.relu.arriere(self.lin2.arriere(G))))
#       2. Première connexion résiduelle :
#          renvoyez dX1 + self.ln1.arriere(self.mha.arriere(dX1))
#
#       Valeur de contrôle (rng = np.random.default_rng(0) ; b = Bloc(8, 2, rng) ;
#       X = rng.normal(size=(4, 8)) ; C = rng.normal(size=(4, 8)) ; b.avant(X)) :
#       - b.arriere(C)[0, :3] -> environ [-0.4735, -0.7139, -0.8942]
#       - erreur relative 0.39 sur dX si on oublie le « G + » de l'étape 1
#       """
#
#   def gradients(self):
#       """Comme parametres() de S6, avec brique.gradients() à la place de brique.parametres().
#       Mêmes clés, même ordre."""


# ---------------------------------------------------------------------------
# À coller DANS la classe MiniGPT
# ---------------------------------------------------------------------------
#
#   def arriere(self):
#       """Backward du modèle entier, à appeler juste après perte(tokens, cibles).
#
#       Ne reçoit rien, ne renvoie rien : comme en S4, on part de la perte, et
#       la première brique est un embedding. Après l'appel, gradients() est prêt.
#
#       Étapes :
#       1. G = self.tete.arriere(self.fonction_perte.arriere())   # (T, d) ; la perte renvoie (P - Y) / T
#       2. G = self.ln_f.arriere(G)
#       3. pour chaque bloc, EN PARTANT DU DERNIER (reversed(self.blocs)) : G = bloc.arriere(G)
#       4. self.emb_tok.arriere(G) ; self.emb_pos.arriere(G)
#          (X = E[tokens] + P[0..T-1] : le même G va aux deux embeddings)
#
#       Valeurs de contrôle (micro-modèle du plan) :
#       m = MiniGPT(5, d_modele=8, h=2, L=1, T_max=4, graine=0) ;
#       r = np.random.default_rng(1) ; tok = r.integers(0, 5, size=4) -> [2, 2, 3, 4] ;
#       cib = r.integers(0, 5, size=4) -> [0, 0, 4, 4] ;
#       m.perte(tok, cib) -> environ 1.6155 ; m.arriere() ; g = m.gradients() :
#       - g["tete.W"][0, :3] -> environ [0.2479, -0.1037, -0.1099]
#       - g["emb_tok.E"][:, 0] -> environ [0, 0, 0.0062, 0.0036, 0.0041]
#         (les symboles 0 et 1 n'apparaissent pas dans l'entrée)
#       - 21 tableaux, 973 coefficients
#       """
#
#   def gradients(self):
#       """Comme parametres() de S6, avec gradients(). Mêmes clés, même ordre."""
