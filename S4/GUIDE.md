# S4 : Classification multiclasse sur données réelles

**Mardi 15 décembre 2026, 2 h. Pilote : Martin. Copilote : Jean.**

**Objectif** : faire passer le MLP de S3 de 2 classes à 10. Il doit reconnaître des chiffres manuscrits de 8 × 8 pixels avec **au moins 95 % de précision en test**. On ajoute pour cela le softmax, l'entropie croisée multiclasse et l'entraînement par mini-lots. Le modèle obtenu est sauvegardé : c'est le **modèle de référence** de la phase d'élagage (S9 à S11).

**S4 est bloquante.** C'est le jalon de sortie de la phase 1 : « MLP ≥ 95 % en test, gradients vérifiés ». Si on ne l'atteint pas mardi, on rattrape pendant les vacances de Noël, avant S5 (mardi 5 janvier).

**Livrables** : `src/couches.py`, `src/donnees_chiffres.py`, `src/mlp.py` et `src/entrainement.py` testés (tests vraiment écrits). Puis `modeles/mlp_ref.npz`, la précision de test notée dans le journal, `figures/s4_courbes.png` et `figures/s4_confusion.png`. Enfin, `journal.md` rempli et le commit « S4 » poussé.

Comme pour S2 et S3, ce guide ne donne pas le code. Il donne l'ordre, les dimensions, les questions à se poser et des **valeurs de contrôle**. Toutes ont été obtenues avec une solution de référence.

Bonne nouvelle : l'essentiel du travail difficile est fait. Le backward de `Lineaire` et de `ReLU` ne change pas. La seule dérivée nouvelle est celle de la dernière brique. Son résultat est **la même formule qu'en S2 et S3** : $(P - Y)/n$.

---

## Sommaire

0. [Avant la séance : récupérer les fichiers, installer scikit-learn, faire le point](#0-avant-la-séance)
1. [Rappel actif (10 min)](#1-rappel-actif-010010-seul-sans-notes)
2. [Relance (5 min)](#2-relance-010015)
3. [Théorie (25 min)](#3-théorie-015040-au-tableau)
4. [Code (65 min)](#4-code-040145)
5. [Bonus](#5-bonus-seulement-si-tout-le-reste-est-vert)
6. [Explication croisée et bilan de phase (10 min)](#6-explication-croisée-et-bilan-de-phase-145155)
7. [Clôture (5 min)](#7-clôture-155200)
8. [Fiche-équation n°4](#8-fiche-équation-n4-à-recopier-sur-une-feuille-a5)
9. [Questions possibles du jury](#9-questions-possibles-du-jury)
10. [Plan B](#10-plan-b-si-ça-bloque)
11. [Préparer S5](#11-préparer-s5-après-les-vacances)

## Déroulé minuté

| Créneau | Contenu | Qui |
| --- | --- | --- |
| 0:00–0:10 | Rappel actif sur S3 (partie 1) | Chacun seul, sans notes |
| 0:10–0:15 | Relance : `pytest` dans `S3/` puis `S4/` (partie 2) | Martin |
| 0:15–0:40 | Théorie au tableau (partie 3) | Les deux |
| 0:40–1:45 | Code, tâches 0 à 8 (partie 4) | Martin au clavier, Jean vérifie les dimensions |
| 1:45–1:55 | Explication croisée et bilan de la phase 1 (partie 6) | Jean, puis Martin |
| 1:55–2:00 | Journal, commit, push (partie 7) | Martin |

Si S3 n'est pas fini (partie 0.2), on finit d'abord S3. On coupe alors dans cet ordre : les bonus, puis la tâche 8 (confusion), puis les figures de la tâche 7. Le jalon passe avant tout : modèle entraîné, sauvegardé et mesuré en test.

---

## 0. Avant la séance

### 0.1 Récupérer les fichiers

```
cd "U:\TIPE TRANSFORMER"
git pull
```

On obtient :

```
S4/
├── GUIDE.md                      ← ce guide
├── journal.md                    ← à remplir à la clôture
├── pytest.ini                    ← rend src/ visible pour pytest
├── donnees/
│   └── chiffres.npz              ← copie du jeu de données (plan B sans scikit-learn)
├── src/
│   ├── couches.py                ← Lineaire, ReLU (à recopier), softmax, SoftmaxEntropieCroisee
│   ├── donnees_chiffres.py       ← chargement, one-hot, découpage 60/20/20
│   ├── mlp.py                    ← MLP multiclasse, sauvegarde et chargement
│   └── entrainement.py           ← mini-lots, précision, boucle d'entraînement, confusion
├── tests/
│   ├── test_couches.py
│   ├── test_donnees.py
│   ├── test_mlp.py
│   └── test_entrainement.py
├── experiences/
│   ├── s4_chiffres.py            ← modèle de référence, courbes, matrice de confusion
│   └── s4_bonus.py               ← largeur de la couche cachée, taille des lots
├── modeles/                      ← mlp_ref.npz y sera écrit
└── figures/
```

`verif_gradient.py` et son test ne sont pas fournis : on les recopie depuis `S3/` (tâche 0).

### 0.2 Faire le point : où en est S3 ?

S4 réutilise **tout** S3. Avant mardi, on cherche les fonctions et les tests encore vides :

```
cd "U:\TIPE TRANSFORMER"
Select-String -Path S3\src\*.py, S3\tests\*.py -Pattern "^\s+pass$"
```

Il faut au minimum, **finis et testés** :

| Élément de S3 | Où il sert en S4 |
| --- | --- |
| `gradient_numerique`, `erreur_relative` | test de gradient de la nouvelle perte et du MLP entier |
| `Lineaire` (avec `test_gradient_lineaire_*`) | recopiée telle quelle |
| `ReLU` (avec `test_gradient_relu`) | recopiée telle quelle |
| `MLP` : `__init__`, `avant`, `arriere`, `maj` | recopié, puis adapté (tâche 4) |
| `test_gradient_mlp_entier` | recopié, avec la nouvelle perte |

Ce qui manque passe **en premier** mardi : voir le plan B (partie 10). `Sigmoide`, `EntropieCroiseeBinaire`, la figure de XOR et les bonus de S3 ne servent pas en S4. On les note dans le journal et on les fait à la maison.

### 0.3 Installer scikit-learn (avant mardi)

scikit-learn sert **uniquement** à charger les images.

```
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m pip install scikit-learn
```

Vérification dans IDLE : `from sklearn.datasets import load_digits`, puis `load_digits().data.shape` doit donner `(1797, 64)`.

Si l'installation échoue (réseau du lycée, droits), on n'est pas bloqués. `S4/donnees/chiffres.npz` contient exactement les mêmes données : voir la « version B » dans le docstring de `charger_chiffres`.

---

## 1. Rappel actif (0:00–0:10, seul, sans notes)

Chacun écrit sur une feuille, de tête. Puis on compare entre nous, puis avec la fiche n°3 et le journal de S3.

1. Les trois formules du backward de `Lineaire`, avec la forme de chaque objet si `X` est `(n, d_e)` et `W` est `(d_e, d_s)`.
2. Que met `ReLU` en cache pendant le forward, et que fait son backward ?
3. Pourquoi ne pas initialiser tous les poids à la même valeur ? Écrire l'init de He.
4. Le piège n°1 de S3 : que donne `P - y` si `P` est `(4, 1)` et `y` est `(4,)` ?

<details>
<summary>Réponses (à ouvrir seulement après avoir écrit)</summary>

1. Avec $G = \partial L/\partial Z$ `(n, d_s)` : $\partial L/\partial W = X^\top G$ `(d_e, d_s)`, $\partial L/\partial b = \sum_\text{lignes} G$ `(d_s,)`, $\partial L/\partial X = G W^\top$ `(n, d_e)`. On les retrouve par les dimensions : le gradient a la forme de ce qu'on dérive.
2. Le masque `Z > 0`. Le backward renvoie `G * masque` (produit terme à terme) : le gradient passe là où le neurone était actif et il est coupé ailleurs.
3. Des neurones identiques calculent la même chose et reçoivent le même gradient. Ils restent donc identiques pour toujours (symétrie). He : $W \sim \mathcal{N}(0,\ 2/d_e)$, $b = 0$, avec l'**écart-type** $\sqrt{2/d_e}$ dans `rng.normal`.
4. Une matrice `(4, 4)` par broadcasting, sans aucune erreur : le réseau apprend n'importe quoi. D'où le `assert P.shape == Y.shape` dans la perte.

</details>

Si l'un de nous n'a pas retrouvé la question 1 : on refait la méthode des dimensions au tableau (3 min) avant la théorie.

---

## 2. Relance (0:10–0:15)

```
cd "U:\TIPE TRANSFORMER\S3"
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m pytest -v
cd "U:\TIPE TRANSFORMER\S4"
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m pytest -v
```

Dans `S3/`, tout doit être vert **et** écrit. Dans `S4/`, tout est « vert » au départ parce que tout est vide.

---

## 3. Théorie (0:15–0:40, au tableau)

### 3.1 Le softmax et sa stabilité (5 min)

Le réseau sort, pour chaque image, **10 scores** (les *logits*) : $z = (z_0, \dots, z_9)$. Un score n'est pas une probabilité : il peut être négatif, et les 10 scores ne somment pas à 1. Le softmax les transforme en probabilités :

$$\text{softmax}(z)_j = \frac{e^{z_j}}{\sum_{m=0}^{9} e^{z_m}}$$

- Chaque $e^{z_j}$ est positif, donc chaque probabilité est dans $]0, 1[$.
- On divise par la somme, donc les 10 probabilités somment à 1.
- Le plus grand score reçoit la plus grande probabilité : l'ordre est conservé.

**Invariance par translation (à démontrer au tableau, 1 min).** Pour toute constante $c$ :

$$\text{softmax}(z - c)_j = \frac{e^{z_j - c}}{\sum_m e^{z_m - c}} = \frac{e^{-c}\, e^{z_j}}{e^{-c} \sum_m e^{z_m}} = \text{softmax}(z)_j$$

**Pourquoi c'est utile.** $e^{1000}$ déborde en flottants (`inf`), et $\text{inf}/\text{inf}$ donne `nan`. On choisit $c = \max_j z_j$ : le plus grand exposant devient $0$, et tous les autres sont négatifs. Plus aucun débordement, et le résultat est **exactement** le même.

En NumPy, sur un lot `Z` de forme `(n, 10)`, on retire **à chaque ligne** son propre maximum : `Z - Z.max(axis=1, keepdims=True)`.

| Objet | Forme |
| --- | --- |
| `Z` | `(n, 10)` |
| `Z.max(axis=1)` | `(n,)` : piège, ne se soustrait pas ligne par ligne |
| `Z.max(axis=1, keepdims=True)` | `(n, 1)` : se soustrait à chaque ligne par broadcasting |
| `P = softmax(Z)` | `(n, 10)`, chaque ligne somme à 1 |

**Lien avec S2** : avec 2 classes, $\text{softmax}(z_1, z_2)_1 = \dfrac{1}{1 + e^{-(z_1 - z_2)}} = \sigma(z_1 - z_2)$. Le softmax généralise la sigmoïde. Contrôle : `softmax([[1.5, -0.5]])[0, 0]` vaut $\sigma(2) \approx 0{,}8808$, la valeur de contrôle de S2.

### 3.2 L'entropie croisée multiclasse et le retour de « P − Y » (8 min, la partie la plus importante)

**Codage one-hot.** L'étiquette « 3 » devient le vecteur $y = (0, 0, 0, 1, 0, 0, 0, 0, 0, 0)$. Sur un lot, $Y$ a la forme `(n, 10)`, comme $P$.

**La perte.** Pour un exemple :

$$L = -\sum_{j} y_j \ln p_j$$

Comme $y$ est one-hot, il ne reste qu'un terme : $L = -\ln p_c$, où $c$ est la vraie classe. On pénalise une faible probabilité donnée à la bonne réponse. Si $p_c = 1$, alors $L = 0$. Si $p_c \to 0$, alors $L \to +\infty$. Un réseau qui ne sait rien répond $1/10$ partout et obtient $L = \ln 10 \approx 2{,}303$. C'est la **perte initiale attendue**, un bon test.

Sur un lot de $n$ exemples, on fait la moyenne : $L = -\dfrac{1}{n}\sum_{i}\sum_{j} Y_{ij} \ln P_{ij}$.

**Dérivation au tableau (pour un exemple).** L'astuce consiste à écrire le log du softmax :

$$\ln p_j = z_j - \ln \sum_m e^{z_m} \qquad\Longrightarrow\qquad \frac{\partial \ln p_j}{\partial z_i} = \delta_{ij} - \frac{e^{z_i}}{\sum_m e^{z_m}} = \delta_{ij} - p_i$$

($\delta_{ij}$ vaut 1 si $i = j$ et 0 sinon). Donc :

$$\frac{\partial L}{\partial z_i} = -\sum_j y_j\,(\delta_{ij} - p_i) = -y_i + p_i \sum_j y_j = p_i - y_i$$

car $\sum_j y_j = 1$. Sur un lot, avec la moyenne :

$$\boxed{\dfrac{\partial L}{\partial Z} = \dfrac{P - Y}{n}} \qquad \text{forme } (n, 10)$$

**C'est la même formule qu'en S2 et S3** ($p - y$, puis $(P - Y)/n$). On peut la lire ainsi : le gradient pousse vers le haut le score de la bonne classe ($p_c - 1 < 0$) et vers le bas les scores des autres, d'autant plus fort que leur probabilité est grande.

À vérifier : chaque ligne de $P - Y$ somme à $1 - 1 = 0$.

**Pourquoi fusionner le softmax et la perte en une seule brique ?** En S3, la sigmoïde et la perte étaient deux briques. Le backward de la perte divisait par $P(1-P)$, ce qui était instable près de 0 et 1 (d'où le `np.clip`). Avec 10 classes, un softmax séparé aurait un backward encore plus lourd : sa jacobienne $\partial p_j/\partial z_i = p_j(\delta_{ij} - p_i)$ est une matrice $10 \times 10$ **par exemple**. Une fois fusionnés, tout se simplifie en $(P - Y)/n$ : plus de division, plus de jacobienne. La perte se calcule avec la formule du log ci-dessus, sans jamais calculer $\ln 0$.

À garder pour S7 : la jacobienne du softmax reviendra dans le backward de l'attention, où le softmax n'est **pas** suivi d'une entropie croisée.

### 3.3 Mini-lots et époques (4 min)

En S3, chaque pas de gradient utilisait les 4 exemples de XOR. Ici, on a 1078 images d'entraînement.

| Méthode | Exemples par pas | Pas par époque | Gradient |
| --- | --- | --- | --- |
| Descente complète (S2, S3) | 1078 | 1 | exact, mais un seul pas par passage |
| **Mini-lots de 32** | 32 | 34 | estimation bruitée, mais 34 pas par passage |
| Un exemple à la fois | 1 | 1078 | très bruité, lent en Python (boucle) |

- Une **époque** est un passage complet sur l'entraînement. Avec des lots de 32 : $\lceil 1078 / 32 \rceil = 34$ lots, dont le dernier a $1078 - 33 \times 32 = 22$ exemples.
- Le gradient d'un lot tiré au hasard est une **estimation** du gradient complet : il est juste en moyenne, mais bruité. On fait beaucoup plus de pas pour le même calcul, et le bruit aide parfois à sortir des mauvais minima.
- On **mélange** les données à chaque époque, avec une nouvelle permutation. Sinon les lots seraient toujours les mêmes, dans le même ordre, et le réseau verrait par exemple tous les 0 d'affilée.
- C'est ce qui fait la différence de temps : 30 époques prennent moins d'une seconde (référence : 0,4 s). C'est décisif pour les campagnes d'expériences de la phase d'élagage.

Pourquoi le $1/n$ de la perte compte ici : avec la moyenne, l'ordre de grandeur du gradient ne dépend pas de la taille du lot. Le même $\eta$ marche pour 32 ou pour 128.

### 3.4 Entraînement, validation, test, et surapprentissage (4 min)

On découpe les 1797 images **au hasard**, une fois pour toutes (graine fixe) :

| Ensemble | Taille | Sert à | On le regarde |
| --- | --- | --- | --- |
| Entraînement | 1078 (60 %) | ajuster les poids | à chaque pas |
| Validation | 359 (20 %) | choisir les hyperparamètres ($\eta$, époques, largeur) et surveiller le surapprentissage | à chaque époque |
| Test | 360 (20 %) | mesurer la performance finale | **une seule fois**, à la fin |

**Pourquoi trois et pas deux ?** Si on choisit $\eta$ ou la largeur d'après le résultat sur le test, le test participe au réglage, et sa précision devient optimiste. La validation joue ce rôle de réglage. Le test reste une mesure honnête de ce que ferait le réseau sur des images jamais vues.

**Surapprentissage.** Le coût d'entraînement baisse toujours, parce que le réseau peut apprendre par cœur. Le coût de validation, lui, finit par stagner ou remonter : le réseau apprend des détails propres aux images d'entraînement, qui ne se généralisent pas. Sur les courbes, c'est l'**écart** entre les deux qui compte. Référence, à l'époque 30 : coût 0,084 en entraînement contre 0,129 en validation ; précision 98,2 % contre 96,4 %. L'écart est réel mais modéré.

**Normalisation.** Les pixels valent de 0 à 16 ; on divise par 16 pour les ramener dans $[0, 1]$. L'init de He suppose des entrées d'ordre de grandeur 1. Avec des entrées 16 fois plus grandes, les logits de départ sont 16 fois plus grands, le softmax sature, et le pas $\eta$ devient trop grand. Référence sans normalisation, avec $\eta = 0{,}1$ : le coût **remonte** de 0,89 à 1,55 entre les époques 1 et 2 avant de redescendre.

### 3.5 Mesurer : précision et matrice de confusion (2 min)

- **Précision** : proportion d'images bien classées. La prédiction est la classe de plus grand logit, `argmax` sur chaque ligne. Pas besoin du softmax pour ça : il conserve l'ordre.
- **Matrice de confusion** $M$ `(10, 10)` : $M_{ij}$ = nombre d'images de vraie classe $i$ prédites $j$. La diagonale compte les bonnes réponses. Hors de la diagonale, on lit **quelles** erreurs le réseau fait : un 8 pris pour un 1, un 9 pris pour un 8... La précision vaut $\text{trace}(M) / \sum M$.

### 3.6 Le graphe de calcul du 64-128-10 (2 min)

Pour un lot de $n = 32$ images :

| Étape | Calcul | Forme |
| --- | --- | --- |
| entrée | $X$ (pixels / 16) | `(32, 64)` |
| `Lineaire(64, 128)` | $Z_1 = XW_1 + b_1$ | `(32, 128)` |
| `ReLU` | $H$ | `(32, 128)` |
| `Lineaire(128, 10)` | $Z_2 = HW_2 + b_2$ (logits) | `(32, 10)` |
| `SoftmaxEntropieCroisee` | $L$ | nombre |

Backward : la perte renvoie $(P - Y)/32$ `(32, 10)`, puis exactement le chemin de S3. $dW_2 = H^\top G_2$ `(128, 10)`, $dW_1 = X^\top G_1$ `(64, 128)`.

Nombre de paramètres : $64 \times 128 + 128 + 128 \times 10 + 10 = 9\,610$. C'est ce nombre qu'on cherchera à réduire en phase 3.

À faire au tableau : recopier ce tableau en vérifiant chaque produit par les formes.

---

## 4. Code (0:40–1:45)

Les tests se lancent depuis `S4/` :

```
cd "U:\TIPE TRANSFORMER\S4"
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m pytest -v
```

### Vue d'ensemble des tâches

| Ordre | Fichier | Contenu | Tests associés | Durée |
| --- | --- | --- | --- | --- |
| 0 | `src/verif_gradient.py`, `src/couches.py` | recopier S3 | `test_verif_gradient.py`, 3 tests de `test_couches.py` | 5 min |
| 1 | `src/couches.py` | `softmax` | `test_softmax_*` | 5 min |
| 2 | `src/couches.py` | `SoftmaxEntropieCroisee` et son test de gradient | `test_perte_*`, `test_gradient_softmax_entropie` | 8 min |
| 3 | `src/donnees_chiffres.py` | chargement, one-hot, découpage | `tests/test_donnees.py` | 10 min |
| 4 | `src/mlp.py` | MLP multiclasse, sauvegarde | `tests/test_mlp.py` | 8 min |
| 5 | `src/entrainement.py` | `mini_lots`, `precision` | `test_mini_lots_*`, `test_precision` | 5 min |
| 6 | `src/entrainement.py` | `entrainer` | `test_entrainement_depasse_95` | 10 min |
| 7 | `experiences/s4_chiffres.py` | modèle de référence, sauvegarde, courbes | la figure et le fichier `.npz` | 8 min |
| 8 | `src/entrainement.py`, `experiences/s4_chiffres.py` | matrice de confusion | `test_matrice_confusion`, la figure | 6 min |

**Minimum vital** si tout va mal : les tâches 0 à 6, puis l'entraînement et la sauvegarde de la tâche 7 (sans la figure). Le jalon est alors atteint.

### Tâche 0 : recopier S3 (5 min)

1. Dans PowerShell, depuis la racine du dépôt :
   ```
   Copy-Item S3\src\verif_gradient.py S4\src\
   Copy-Item S3\tests\test_verif_gradient.py S4\tests\
   ```
2. Dans `S4/src/couches.py`, recopier le **corps** de `Lineaire` et de `ReLU` depuis `S3/src/couches.py`. Les docstrings de S4 sont plus courts, ceux de S3 restent la référence.
3. Dans `S4/tests/test_couches.py`, recopier au minimum `test_lineaire_valeurs_a_la_main`, `test_relu_valeurs` et `test_gradient_lineaire_en_W`. Décommenter les imports utiles.
4. Lancer `pytest` : ces tests doivent passer **avant** d'écrire une ligne nouvelle.

**Contrôle** : `Lineaire(2, 4, np.random.default_rng(0)).W[0]` vaut environ `[0.1257, -0.1321, 0.6404, 0.1049]`, comme en S3.

### Tâche 1 : `softmax` (5 min)

1. Lire le docstring en entier.
2. Retirer le maximum de chaque ligne avec `keepdims=True` (partie 3.1), prendre l'exponentielle, puis diviser chaque ligne par sa somme.
3. Écrire les 4 tests `test_softmax_*`.

**Valeurs de contrôle :**
- `softmax(np.array([[1., 2., 3.]]))` ≈ `[[0.0900, 0.2447, 0.6652]]` ;
- `softmax(np.zeros((1, 4)))` = `[[0.25, 0.25, 0.25, 0.25]]` ;
- `softmax(np.array([[1000., 1000.], [1000., 0.]]))` = `[[0.5, 0.5], [1., 0.]]`, **sans warning** ;
- `softmax(np.array([[1.5, -0.5]]))[0, 0]` ≈ 0,8808 ($= \sigma(2)$).

**Pièges :**
- `keepdims` oublié. Essayer dans IDLE `np.ones((2, 3)).max(axis=1).shape`, puis la même chose avec `keepdims=True`.
- `axis=0` au lieu de `axis=1` : on normaliserait les colonnes.
- Pour tester l'absence de warning, `np.errstate(over="raise", invalid="raise")` transforme les débordements en erreurs (voir `test_softmax_stable`).

### Tâche 2 : `SoftmaxEntropieCroisee` (8 min)

1. `avant(Z, Y)` : vérifier les formes, calculer `log_P` par la formule stable du docstring, mettre `P` et `Y` en cache, renvoyer la moyenne.
2. `arriere()` : renvoyer `(P - Y) / n`.
3. Écrire `test_perte_valeurs`, `test_perte_refuse_mauvaise_forme`, `test_perte_arriere_vaut_p_moins_y_sur_n`, puis **`test_gradient_softmax_entropie`**.

**Valeurs de contrôle :**
- `Z = np.zeros((2, 10))`, `Y` = one-hot de 3 et 7 : $L = \ln 10 \approx 2{,}3026$ ; la première ligne de `arriere()` vaut 0,05 partout sauf $-0{,}45$ en colonne 3 ;
- `Z = [[2., 1., 0.]]`, `Y = [[1., 0., 0.]]` : $L \approx 0{,}4076$ ; `arriere()` ≈ `[[-0.3348, 0.2447, 0.0900]]` ;
- même `Z`, `Y = [[0., 0., 1.]]` : $L \approx 2{,}4076$ (mauvaise réponse confiante, perte forte) ;
- test de gradient (graine 0, `Z` de forme `(4, 3)`) : erreur relative ≈ 2e-11.

**Pièges :**
- Erreur relative de **0,6 exactement** dans le test de gradient : la division par $n = 4$ est oubliée dans `arriere` (car $(4-1)/(4+1) = 0{,}6$).
- `np.log(softmax(Z))` donne `-inf` dès qu'une probabilité vaut 0 en flottants. La formule `Zc - np.log(np.exp(Zc).sum(axis=1, keepdims=True))` n'a pas ce problème.
- Dans le test de gradient : d'abord le gradient à la main (`.copy()`), ensuite le gradient numérique, comme en S3.

### Tâche 3 : `donnees_chiffres.py` (10 min)

1. `charger_chiffres()` : version A avec scikit-learn, ou version B avec `donnees/chiffres.npz`.
2. `one_hot(y, k=10)` : commencer par une boucle `for` si l'indexation `Y[np.arange(n), y] = 1` paraît obscure, puis comparer.
3. `decouper(X, y, graine=0)` : **une seule** permutation, appliquée à `X` et à `y`.
4. Les 4 tests de `tests/test_donnees.py`.

**Valeurs de contrôle :**
- `X.shape == (1797, 64)`, valeurs dans $[0, 1]$ ; `y[:12]` = `[0, 1, …, 9, 0, 1]` ; `np.bincount(y)` = `[178, 182, 177, 183, 181, 182, 181, 179, 174, 180]` ;
- `plt.imshow(X[0].reshape(8, 8), cmap="gray_r")` montre un 0 ;
- tailles du découpage (graine 0) : 1078, 359, 360 ; `y_train[:10]` = `[6, 6, 6, 2, 5, 6, 6, 2, 2, 1]` ; `y_val[:5]` = `[3, 0, 0, 3, 0]` ; `y_test[:5]` = `[0, 8, 8, 9, 8]`.

**Pièges :**
- Deux permutations différentes pour `X` et `y` : chaque image perd son étiquette. Le réseau plafonne alors vers 10 % de précision, et la perte reste vers $\ln 10$.
- `donnees.images` est de forme `(1797, 8, 8)` ; c'est `donnees.data` qui est déjà aplati.
- L'astuce du test `test_decouper_tailles_et_disjoint` : découper `np.arange(1797)` permet de savoir exactement quels exemples sont tombés où.

### Tâche 4 : le MLP multiclasse (8 min)

1. Recopier `MLP` de S3, puis faire les **trois** changements :
   - plus de `Sigmoide` après la dernière `Lineaire` : le réseau renvoie les logits. Donc `MLP([64, 128, 10])` = `Lineaire`, `ReLU`, `Lineaire` ;
   - `predire(X)` = `np.argmax(self.avant(X), axis=1)`, de forme `(n,)` ;
   - garder `self.tailles = list(tailles)`.
2. `sauvegarder(chemin)` et `charger_mlp(chemin)`.
3. Les 4 tests de `tests/test_mlp.py`. `test_gradient_mlp_entier` est celui de S3, avec la nouvelle perte.

**Valeurs de contrôle :**
- couches `['Lineaire', 'ReLU', 'Lineaire']`, 9610 paramètres, et 1210 pour `MLP([64, 16, 10])` ;
- graine 0 : `couches[0].W[0, :4]` ≈ `[0.0222, -0.0234, 0.1132, 0.0185]` ;
- coût initial sur l'entraînement ≈ 2,5173 : proche de $\ln 10 = 2{,}30$, comme prévu en 3.2 ;
- précision avant entraînement ≈ 0,073 (le hasard donnerait 0,1) ;
- test de gradient du réseau entier (`MLP([5, 4, 3], graine=1)`) : perte ≈ 1,2480, erreurs relatives ≈ 2e-11 et 3e-11 ;
- `list(np.load(chemin).keys())` = `['tailles', 'W0', 'b0', 'W1', 'b1']`.

**Pièges :**
- Laisser une activation en sortie : une ReLU met les logits négatifs à 0, et une sigmoïde applique un deuxième « softmax ». Le test de gradient passe quand même, mais l'apprentissage se dégrade.
- Dans `sauvegarder`, l'indice `i` compte les couches **linéaires** (0 et 1), pas toutes les couches (0 et 2).
- `charger_mlp` doit **copier** les tableaux (`.copy()`), sinon modifier le modèle chargé pourrait modifier le fichier ouvert en mémoire.

### Tâche 5 : `mini_lots` et `precision` (5 min)

1. `mini_lots(n, taille_lot, rng)` : une permutation, puis des tranches `perm[debut:debut + taille_lot]`.
2. `precision(mlp, X, y)` : `np.mean(mlp.predire(X) == y)`, avec `y` en entiers.
3. Tests : `test_mini_lots_partition`, `test_mini_lots_melange`, `test_precision`.

**Valeurs de contrôle :** `mini_lots(10, 4, np.random.default_rng(0))` → `[[4, 6, 2, 7], [3, 5, 9, 0], [8, 1]]`. Un deuxième appel avec **le même** `rng` donne `[[2, 9, 3, 6], [0, 4, 8, 7], [5, 1]]` : c'est ce qui se passe d'une époque à l'autre. Avec 1078 et 32 : 34 lots, le dernier de 22.

**Piège :** créer un `rng` à graine fixe dans `mini_lots` donne le même ordre à toutes les époques.

### Tâche 6 : la boucle d'entraînement (10 min)

1. **Avant de coder**, Martin écrit sur papier ce que fait **une** époque, en 5 lignes. Jean relit et vérifie la forme de chaque objet.
2. Écrire `entrainer` en suivant le docstring : les pas sur les mini-lots, puis les 4 mesures sur les ensembles **entiers** à la fin de chaque époque.
3. Écrire `test_entrainement_depasse_95`.

**Valeurs de contrôle** (graine 0 partout, $\eta = 0{,}1$, lots de 32) :

| Époque | Coût train | Coût val | Précision train | Précision val |
| --- | --- | --- | --- | --- |
| 1 | 1,1669 | 1,1724 | 0,8191 | 0,8329 |
| 2 | 0,6730 | 0,6851 | 0,8776 | 0,8607 |
| 5 | 0,3153 | 0,3316 | 0,9286 | 0,9220 |
| 10 | 0,2039 | 0,2348 | 0,9471 | 0,9359 |
| 20 | 0,1136 | 0,1531 | 0,9777 | 0,9554 |
| 30 | 0,0839 | 0,1289 | 0,9824 | 0,9638 |

Durée de référence : 0,4 s pour les 30 époques.

**Pièges :**
- Le coût reste vers 2,30 ($\ln 10$) : les étiquettes ne correspondent plus aux images (permutation), ou le signe de `maj` est faux.
- Le coût devient `nan` : `softmax` sans la soustraction du maximum, ou $\eta$ beaucoup trop grand.
- Les coûts ne correspondent pas à la référence alors que l'apprentissage marche : l'ordre des appels au `rng` diffère, par exemple un `mini_lots` qui recrée son `rng`. Pas grave pour le jalon, mais on perd la comparaison.
- Mesurer la précision avec `Y` one-hot au lieu de `y`.

### Tâche 7 : le modèle de référence (8 min)

1. Compléter `entrainer_reference` et `figure_courbes` dans `experiences/s4_chiffres.py`, puis lancer le script depuis `S4/` :
   ```
   & "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" experiences/s4_chiffres.py
   ```
2. **Noter la précision de test dans `journal.md`.** C'est **la** référence de toute la phase d'élagage.
3. Vérifier que `modeles/mlp_ref.npz` existe, puis le recharger avec `charger_mlp` et retrouver la même précision de test.

**Valeurs de contrôle :** 9610 paramètres ; validation ≈ 0,9638 ; **test ≈ 0,9806** (353 images sur 360). Le jalon (≥ 95 %) est atteint avec de la marge.

Sur la figure `s4_courbes.png` : les courbes de coût descendent, et un écart se creuse entre l'entraînement et la validation (partie 3.4). La validation franchit la ligne pointillée à 0,95 à l'époque 12, redescend un peu, puis reste au-dessus à partir de l'époque 16.

### Tâche 8 : la matrice de confusion (6 min)

1. `matrice_confusion` dans `src/entrainement.py`, puis `test_matrice_confusion` (avec le cas des doublons).
2. `figure_confusion` dans le script, sur le **test**.

**Valeurs de contrôle :** `matrice_confusion([0, 1, 2, 2], [0, 2, 2, 1], 3)` → `[[1, 0, 0], [0, 0, 1], [0, 1, 1]]`. Sur le test du modèle de référence : 353 sur la diagonale, 7 erreurs, toutes isolées. Quatre d'entre elles sont des chiffres pris pour un 8 (un 1, un 3, un 6 et un 9).

**Piège :** `M[y_vrai, y_predit] += 1` sans boucle ne compte qu'une fois les exemples qui tombent dans la même case. Le deuxième cas du test le détecte.

---

## 5. Bonus (seulement si tout le reste est vert)

Dans l'ordre de priorité. **Avant chaque mesure, on écrit une prédiction chiffrée dans le journal.**

### B1. Les images mal classées (5 min)

`figure_erreurs` dans `experiences/s4_chiffres.py`. On regarde les 7 erreurs du test : un humain aurait-il fait mieux sur ces images de 8 × 8 pixels ? Une phrase dans la ligne *Étonnement*.

### B2. Combien de neurones cachés faut-il vraiment ? (15 min)

`figure_largeur` dans `experiences/s4_bonus.py` : 7 largeurs × 3 graines, environ 10 s.

**Prédiction à écrire avant** : à partir de combien de neurones cachés la validation atteint-elle 95 % ? Le 64-128-10 a-t-il besoin de ses 128 neurones ?

<details>
<summary>Ce qu'a donné la solution de référence (à ouvrir après votre mesure)</summary>

Précision de validation, moyenne sur 3 graines (0, 1, 2), $\eta = 0{,}1$, 30 époques :

| Neurones cachés | Paramètres | Précision val (3 graines) | Moyenne |
| --- | --- | --- | --- |
| 4 | 310 | 0,721 ; 0,741 ; 0,791 | 0,751 |
| 8 | 610 | 0,880 ; 0,942 ; 0,903 | 0,908 |
| 16 | 1 210 | 0,961 ; 0,961 ; 0,964 | 0,962 |
| 32 | 2 410 | 0,967 ; 0,955 ; 0,961 | 0,961 |
| 64 | 4 810 | 0,969 ; 0,961 ; 0,969 | 0,967 |
| 128 | 9 610 | 0,964 ; 0,958 ; 0,972 | 0,965 |
| 256 | 19 210 | 0,969 ; 0,961 ; 0,967 | 0,966 |

**À partir de 16 neurones cachés, la précision ne bouge plus** (aux fluctuations entre graines près, environ ±0,005). Le 64-16-10 a **8 fois moins de paramètres** que le modèle de référence pour la même précision.

C'est exactement la question de la phase d'élagage : si 1 210 paramètres suffisent, à quoi servent les 8 400 autres ? Peut-on les retirer **après** l'entraînement du gros réseau ? Et est-ce la même chose qu'entraîner directement un petit réseau ? (En S3, les petits réseaux échouaient plus souvent sur XOR.) À noter dans la ligne *Étonnement* : c'est une piste de problématique.

Remarque de méthode : avec 3 graines, l'écart entre deux largeurs voisines (0,961 contre 0,967) est du même ordre que la dispersion entre graines. On ne peut pas conclure que 64 est « meilleur » que 32. C'est pour ça qu'en S11 on passera à 5 graines avec barres d'erreur.

</details>

### B3. Petits lots ou gros lots ? (10 min)

`figure_taille_lot` dans `experiences/s4_bonus.py`.

**Prédiction à écrire avant** : quelle taille de lot donne la meilleure précision après 30 époques ? Laquelle est la plus lente ?

<details>
<summary>Ce qu'a donné la solution de référence (à ouvrir après votre mesure)</summary>

| Taille de lot | Pas par époque | Temps (30 époques) | Précision val | Coût train final |
| --- | --- | --- | --- | --- |
| 1 | 1 078 | ≈ 1,8 s | 0,983 | 0,0002 |
| 8 | 135 | ≈ 0,4 s | 0,978 | 0,018 |
| 32 | 34 | ≈ 0,25 s | 0,964 | 0,084 |
| 128 | 9 | ≈ 0,3 s | 0,936 | 0,218 |
| 1 078 | 1 | ≈ 0,3 s | 0,827 | 1,234 |

À nombre d'époques égal, **les petits lots apprennent plus** : ils font beaucoup plus de pas. Mais un lot de 1 est le plus lent, parce que la boucle Python tourne 1 078 fois par époque et que NumPy n'a qu'un exemple à la fois à traiter. La descente complète (1 078) ne fait que 30 pas en tout : elle est loin d'avoir convergé. Le lot de 32 est un compromis : rapide, et assez de pas. Les temps dépendent du poste.

</details>

---

## 6. Explication croisée et bilan de phase (1:45–1:55)

C'est la fin de la phase 1 : le plan demande un **bilan** à voix haute, comme devant le jury.

1. **Jean (3 min, sans regarder l'écran)** : le trajet d'un pixel jusqu'à la prédiction. On part d'une image 8 × 8, puis le vecteur de 64 valeurs, `Lineaire`, `ReLU`, `Lineaire`, les 10 logits, le softmax et l'argmax. Chaque forme est donnée.
2. **Martin (3 min)** : le trajet d'un gradient jusqu'à un poids de la première couche. On part de $(P - Y)/n$, puis $dW_2$, $G_2 W_2^\top$, le masque de ReLU, $dW_1 = X^\top G_1$, puis la mise à jour.
3. **Questions croisées (4 min)**, chacun pose à l'autre :
   - « Pourquoi soustraire le maximum dans le softmax ? Le résultat change-t-il ? »
   - « Dérivez $\partial L/\partial z_i = p_i - y_i$. »
   - « À quoi sert le jeu de validation, puisqu'on a déjà un jeu de test ? »
   - « Combien de pas de gradient fait-on par époque ? »

Ce qui bloque devient la **priorité** de la ligne *Bloqué* du journal. Ce sera le rappel actif de S5.

---

## 7. Clôture (1:55–2:00)

1. Remplir `S4/journal.md`, avec la **précision de référence en test**. La ligne *Première action* doit être concrète, par exemple « relire `src/data.py` et la fiche n°4 » ou « finir `figure_confusion` ».
2. Si une tâche est inachevée : laisser un test qui **échoue**, nommé d'après ce qui reste à faire.
3. Commit et push, **avec le modèle** (`modeles/mlp_ref.npz` fait moins de 100 ko) :

```
cd "U:\TIPE TRANSFORMER"
git add S4
git commit -m "S4 : softmax, mini-lots, MLP de référence à 98 % en test"
git push origin main
```

---

## 8. Fiche-équation n°4 (à recopier sur une feuille A5)

**Softmax** : $p_j = \dfrac{e^{z_j}}{\sum_m e^{z_m}}$, ligne par ligne. Stable : on retire $\max_j z_j$ avant l'exponentielle (invariance par translation). Avec 2 classes : $\sigma(z_1 - z_2)$.

**Entropie croisée** : $L = -\dfrac{1}{n}\sum_i \sum_j Y_{ij} \ln P_{ij}$, avec $Y$ one-hot `(n, k)`. Perte initiale ≈ $\ln k$.

**Résultat clé** : $\dfrac{\partial L}{\partial Z} = \dfrac{P - Y}{n}$ `(n, k)`. Dérivation : $\ln p_j = z_j - \ln\sum_m e^{z_m}$.

**Mini-lots** : 34 pas de 32 exemples par époque, nouvel ordre à chaque époque.

**Découpage** : 60 / 20 / 20 avec une graine fixe. Validation pour régler, test **une fois**.

**Référence** : 64-128-10, 9 610 paramètres, $\eta = 0{,}1$, 30 époques, test ≈ 98 %.

**Pièges** : `keepdims=True` ; pas d'activation après la dernière couche ; une seule permutation pour `X` et `y` ; `predire` renvoie `(n,)`.

**Phrase à retenir** : « softmax + entropie croisée, c'est encore P − Y ».

---

## 9. Questions possibles du jury

1. **Pourquoi soustraire le maximum dans le softmax ?** *Piste : $e^{z}$ déborde dès $z \approx 710$ en flottants 64 bits. Le softmax est invariant par translation (démonstration en une ligne), donc retirer le maximum ne change pas le résultat, et le plus grand exposant vaut 0.*
2. **Pourquoi fusionner le softmax et la perte ?** *Piste : le gradient se simplifie en $(P - Y)/n$, sans jacobienne $k \times k$ ni division par des probabilités proches de 0. Le calcul par $\ln p_j = z_j - \ln \sum e^{z_m}$ ne calcule jamais $\ln 0$.*
3. **Pourquoi trois ensembles ? Que vaut votre 98 % ?** *Piste : le test n'a servi ni à entraîner ni à régler, c'est donc une estimation honnête sur des images jamais vues. Avec 360 images de test, une image vaut 0,28 point : 98,1 % correspond à 7 erreurs.*
4. **Pourquoi des mini-lots ?** *Piste : un gradient estimé sur 32 exemples coûte 34 fois moins cher qu'un gradient complet ; à calcul égal, on fait 34 fois plus de pas. Mesure à l'appui (bonus B3).*
5. **Votre réseau a 9 610 paramètres : en faut-il autant ?** *Piste : bonus B2. 16 neurones cachés (1 210 paramètres) donnent la même précision de validation à la dispersion près. C'est la question de départ de l'élagage.*

---

## 10. Plan B (si ça bloque)

- **S3 n'est pas fini** : on termine d'abord `Lineaire`, `ReLU`, leurs tests de gradient et `MLP.avant/arriere/maj`, en suivant `S3/GUIDE.md`, tâches 2 à 5 (25 min au plus). Puis S4 dans l'ordre jusqu'à la tâche 6. Ce qui reste se fait pendant les vacances : **S4 est bloquante**, on ne commence pas S5 sans le modèle de référence.
- **scikit-learn ne s'installe pas** : version B de `charger_chiffres`, avec `donnees/chiffres.npz`.
- **Le test de gradient de la perte échoue** : vérifier la division par $n$ (0,6 exactement), puis `keepdims`, puis l'ordre « à la main d'abord, numérique ensuite ».
- **Le coût reste vers 2,30** : afficher `y_train[:10]`, puis regarder les images correspondantes (`plt.imshow`). Si elles ne correspondent pas, la permutation est en cause. Sinon, regarder le signe de la mise à jour.
- **La précision plafonne sous 95 %** : vérifier la division par 16, puis passer à 50 époques. Regarder les courbes : si la validation monte encore à la dernière époque, il manque des époques.
- **Python ne trouve pas un module** : lancer `pytest` depuis `S4/`, là où se trouve `pytest.ini`.

---

## 11. Préparer S5 (après les vacances)

**Attention, le plan a changé** : les phases « Optimisation du MLP » et « Transformer » sont inversées. Après S4, on construit **d'abord le Transformer** (S5 à S8), puis on revient au MLP pour l'élagage (S9 à S11). Le modèle `mlp_ref.npz` attendra S9.

- **S5 (mardi 5 janvier 2027) : Embeddings et self-attention.** On réutilise le softmax d'aujourd'hui **tel quel**, sur chaque ligne de la matrice d'attention $QK^\top/\sqrt{d_k}$. Et `src/data.py` (la tokenisation par caractères, déjà faite) fournit les séquences.
- **Échéance SCEI** : titre et MCOT à saisir **du 14 janvier au 4 février 2027**. La problématique v1 sera écrite en S8 (26 janvier). Pendant les vacances, chacun note ses idées : la ligne *Étonnement* de S3 et de S4, et le bonus B2.
- **Relire la veille (10 min)** : la fiche n°4, la ligne *Première action* du journal de S4, et `src/data.py`.
- **Rappel actif de S5** : réécrire de tête le softmax stable et $\partial L/\partial Z = (P - Y)/n$ avec sa dérivation.
