"""Nouveautés de S7 pour attention.py (tâche 0 : intégrer dans S7/src/attention.py,
recopié de S6, puis supprimer ce fichier).

Ajoutez en haut du fichier : from couches import softmax, softmax_arriere

Des MÉTHODES à coller À L'INTÉRIEUR des classes Attention (tâche 2) et
MultiTete (tâche 4). Elles utilisent ce que le forward a gardé en cache :
self.X, self.Q, self.K, self.V, self.A (Attention) et self.Yc (MultiTete).
"""

# ---------------------------------------------------------------------------
# À coller DANS la classe Attention (tâche 2)
# ---------------------------------------------------------------------------
#
#   def arriere(self, dY):
#       """Backward d'une tête (GUIDE.md, partie 3.2, tableau des 7 étapes).
#
#       Reçoit : dY = dL/dY de forme (T, d_k).
#       Renvoie : dX de forme (T, d_modele).
#       Stocke : self.dWq, self.dWk, self.dWv, de forme (d_modele, d_k).
#
#       Étapes (écrire la forme en commentaire à chaque ligne) :
#       1. d_k = self.Q.shape[1]
#       2. dA = dY @ self.V.T                         # (T, T)
#       3. dV = self.A.T @ dY                         # (T, d_k)
#       4. dS = softmax_arriere(self.A, dA)           # (T, T)
#       5. dQ = dS @ self.K / np.sqrt(d_k)            # (T, d_k)
#       6. dK = dS.T @ self.Q / np.sqrt(d_k)          # (T, d_k)   attention au .T
#       7. self.dWq = self.X.T @ dQ ; idem pour dWk (avec dK) et dWv (avec dV)
#       8. renvoyez dQ @ self.Wq.T + dK @ self.Wk.T + dV @ self.Wv.T   # X sert 3 fois
#
#       Le masque causal n'apparaît nulle part : là où A vaut 0, dS vaut 0.
#
#       Valeurs de contrôle (rng = np.random.default_rng(0) ; att = Attention(6, 4, rng) ;
#       X = rng.normal(size=(5, 6)) ; C = rng.normal(size=(5, 4)) ;
#       att.avant(X) ; dX = att.arriere(C)) :
#       - att.dWv[0, :3] -> environ [-1.2725, 0.1447, -2.1219]
#       - att.dWq[0, :3] -> environ [0.2041, 0.0666, -0.1087]
#       - dX[0, :3] -> environ [-0.0639, 0.3070, 0.2197]
#
#       Diagnostic (erreur relative dans test_gradient_attention) :
#       1/3 exactement sur Wq et Wk = sqrt(d_k) oublié (d_k = 4) ;
#       0.57 sur Wk = dS @ Q sans .T ; 0.90 sur Wq = softmax_arriere oublié ;
#       0.48 sur X = un des trois termes de l'étape 8 oublié.
#       """
#
#   def gradients(self):
#       """Renvoie {"Wq": self.dWq, "Wk": self.dWk, "Wv": self.dWv}."""


# ---------------------------------------------------------------------------
# À coller DANS la classe MultiTete (tâche 4)
# ---------------------------------------------------------------------------
#
#   def arriere(self, G):
#       """Backward de la multi-tête (GUIDE.md, partie 3.4).
#
#       Reçoit : G de forme (T, d_modele). Renvoie : dX de forme (T, d_modele).
#       Stocke : self.dWo (d_modele, d_modele).
#
#       Étapes :
#       1. self.dWo = self.Yc.T @ G                   # (d, d)
#       2. dYc = G @ self.Wo.T                        # (T, d)
#       3. d_k = dYc.shape[1] // len(self.tetes)
#       4. dX = 0 ; pour i, t dans enumerate(self.tetes) :
#             dX = dX + t.arriere(dYc[:, i * d_k:(i + 1) * d_k])
#          (la concaténation devient un découpage ; X sert à toutes les têtes : on somme)
#       5. renvoyez dX
#
#       Valeurs de contrôle (rng = np.random.default_rng(0) ; mha = MultiTete(8, 2, rng) ;
#       X = rng.normal(size=(4, 8)) ; C = rng.normal(size=(4, 8))) :
#       - dX[0, :3] -> environ [-1.6580, -0.6568, 0.5173]
#       - mha.dWo[0, :3] -> environ [-0.1101, -0.0794, 0.9085]
#       """
#
#   def gradients(self):
#       """Même structure que parametres() de S6 : {"tete0.Wq": ..., ..., "Wo": self.dWo}.
#       Les clés doivent être EXACTEMENT celles de parametres() (le test compare les deux)."""
