"""Brique 9 : le MLP multiclasse, et sa sauvegarde.

Presque le MLP de S3. Trois différences seulement (GUIDE.md, tâche 4) :
1. Après la DERNIÈRE couche linéaire, plus de Sigmoide : le réseau renvoie les
   « logits » Z (n, k). Le softmax est dans la perte (SoftmaxEntropieCroisee).
2. predire renvoie la classe de plus grand score : argmax sur chaque ligne.
3. On peut sauvegarder les poids dans un fichier .npz et les recharger.

Exemple : MLP([64, 128, 10]) = Lineaire(64, 128) -> ReLU -> Lineaire(128, 10).
"""
import numpy as np

from couches import Lineaire, ReLU


class MLP:
    """Couches linéaires séparées par des ReLU, sans activation en sortie.

    Attributs : self.tailles (la liste reçue), self.couches (dans l'ordre du forward).
    """

    def __init__(self, tailles, graine=0):
        """Construit la liste des couches, comme en S3, sauf la fin.

        Étapes :
        1. self.tailles = list(tailles) (sert à la sauvegarde).
        2. rng = np.random.default_rng(graine), UNE seule fois.
        3. Pour i de 0 à len(tailles) - 2 : ajoutez Lineaire(tailles[i],
           tailles[i + 1], rng), puis ReLU() SAUF après la dernière Lineaire.

        Valeurs de contrôle :
        - MLP([64, 128, 10]) : couches ['Lineaire', 'ReLU', 'Lineaire'], 9610 paramètres
        - MLP([64, 128, 10], graine=0).couches[0].W[0, :4] -> environ [0.0222, -0.0234, 0.1132, 0.0185]
        - MLP([64, 128, 10], graine=0).couches[2].W[0, :4] -> environ [0.1364, -0.0941, 0.0514, -0.0404]
        - MLP([2, 4, 1], graine=0).couches[0].W[0] -> [0.1257, -0.1321, 0.6404, 0.1049],
          comme en S3 (même rng, mêmes appels).
        """
        pass

    def avant(self, X):
        """Forward : renvoie les logits Z (n, tailles[-1]). Recopiez S3."""
        pass

    def arriere(self, G):
        """Backward dans l'ordre inverse (reversed). Recopiez S3.

        Reçoit : G = dL/dZ (n, tailles[-1]), c'est-à-dire SoftmaxEntropieCroisee.arriere().
        """
        pass

    def maj(self, eta):
        """Un pas de descente de gradient sur chaque Lineaire. Recopiez S3."""
        pass

    def nombre_parametres(self):
        """Somme de W.size + b.size sur les couches linéaires. Recopiez S3.

        Valeurs de contrôle : MLP([64, 128, 10]) -> 9610 ; MLP([64, 16, 10]) -> 1210.
        """
        pass

    def predire(self, X):
        """Classe prédite pour chaque exemple : l'indice du plus grand logit.

        Reçoit : X (n, tailles[0]).
        Renvoie : un tableau d'entiers de forme (n,) (comme y, PAS (n, 1)).

        Étapes : np.argmax(self.avant(X), axis=1).

        Pourquoi pas de softmax ici ? Le softmax est croissant : la plus grande
        probabilité est toujours celle du plus grand logit. Le calculer ne
        changerait pas la réponse.

        Valeur de contrôle (graine 0, avant entraînement, sur les 10 premières
        images d'entraînement de decouper(..., graine=0)) :
        -> [9, 9, 9, 2, 6, 9, 9, 2, 2, 2]  (le réseau répond presque au hasard)
        """
        pass

    def sauvegarder(self, chemin):
        """Enregistre tailles et poids dans un fichier .npz.

        Reçoit : chemin, par exemple "modeles/mlp_ref.npz".
        Ne renvoie rien.

        Étapes :
        1. Un dictionnaire d = {"tailles": np.array(self.tailles)}.
        2. Pour la i-ème couche LINÉAIRE (i = 0, 1, ...) : d[f"W{i}"] = sa W
           et d[f"b{i}"] = son b. Attention : i compte les couches linéaires,
           pas toutes les couches (la ReLU n'a pas de poids).
        3. np.savez(chemin, **d)  (les ** passent chaque clé comme un argument nommé).

        Valeur de contrôle : list(np.load(chemin).keys())
        -> ['tailles', 'W0', 'b0', 'W1', 'b1'] pour un MLP à deux couches linéaires.

        Piège : si le dossier modeles/ n'existe pas, np.savez lève une erreur.
        Le script d'expérience le crée avec os.makedirs(..., exist_ok=True).
        """
        pass


def charger_mlp(chemin):
    """Recrée un MLP à partir d'un fichier écrit par sauvegarder.

    Reçoit : chemin du fichier .npz.
    Renvoie : un MLP dont les poids sont ceux du fichier.

    Étapes :
    1. d = np.load(chemin)
    2. mlp = MLP(d["tailles"].tolist())  (la graine importe peu : on écrase les poids)
    3. Pour la i-ème couche linéaire : W = d[f"W{i}"].copy(), b = d[f"b{i}"].copy().
    4. Renvoyez mlp.

    Valeur de contrôle : après mlp.sauvegarder(chemin) puis m2 = charger_mlp(chemin),
    np.allclose(m2.avant(X), mlp.avant(X)) pour n'importe quel X.

    C'est cette fonction qui permettra, en phase 3 (élagage, S9 à S11), de
    repartir TOUJOURS du même modèle de référence.
    """
    pass
