# S6 : Multi-head, bloc et modèle complet (forward)

**Mardi 12 janvier 2027, 2 h. Pilote : Martin. Copilote : Jean.**

**Objectif** : assembler un **mini-GPT complet** dont le forward prend une suite de tokens et renvoie, pour chaque position, une distribution de probabilité sur le caractère suivant. On ajoute pour cela l'attention à plusieurs têtes, la normalisation par ligne (LayerNorm), les connexions résiduelles et le bloc du Transformer. Aucun apprentissage aujourd'hui : le backward vient en S7, l'entraînement en S8.

**Livrables** : `src/attention.py` (avec `MultiTete`), `src/couches.py` (avec `LayerNorm`) et `src/transformer.py` (`Bloc`, `MiniGPT`), testés (tests vraiment écrits). En particulier, les 4 tests du modèle : formes, **perte initiale ≈ ln|V|**, causalité, nombre de paramètres. Puis `journal.md` rempli avec la **prédiction de la perte initiale écrite avant le test**, et le commit « S6 » poussé.

Comme dans les séances précédentes, ce guide ne donne pas le code. Il donne l'ordre, les dimensions, les questions à se poser et des **valeurs de contrôle**. Toutes ont été obtenues avec une solution de référence.

**Ce qui est réutilisé, et ce qui est nouveau.**

| Brique | D'où elle vient | Ce qui change |
| --- | --- | --- |
| `Lineaire`, `ReLU` | S3 | un paramètre facultatif `ecart_type` pour `Lineaire` |
| `softmax`, `SoftmaxEntropieCroisee` | S4 | rien |
| `Embedding` | S5 | sert deux fois : tokens **et** positions |
| `Attention` | S5 | devient une tête parmi $h$ |
| `MultiTete`, `LayerNorm`, `Bloc`, `MiniGPT` | **S6** | nouveaux |

<details>
<summary>Pourquoi n'y a-t-il pas de backward aujourd'hui ?</summary>

Le plan sépare volontairement le forward (S6) et le backward (S7). Un forward se teste par ses **propriétés** : les formes, la perte de départ, la causalité, le nombre de paramètres. Si ces quatre tests passent, on sait que l'architecture est juste avant d'écrire une seule dérivée. En S7, on n'aura plus qu'une question à se poser : « le gradient est-il juste ? ». Mélanger les deux, c'est ne plus savoir d'où vient une erreur.

</details>

---

## Sommaire

0. [Avant la séance](#0-avant-la-séance)
1. [Rappel actif (10 min)](#1-rappel-actif-010010-seul-sans-notes)
2. [Relance (5 min)](#2-relance-010015)
3. [Théorie (25 min)](#3-théorie-015040-au-tableau)
4. [Code (65 min)](#4-code-040145)
5. [Bonus](#5-bonus-seulement-si-tout-le-reste-est-vert)
6. [Explication croisée (10 min)](#6-explication-croisée-145155)
7. [Clôture (5 min)](#7-clôture-155200)
8. [Fiche-équation n°6](#8-fiche-équation-n6-à-recopier-sur-une-feuille-a5)
9. [Questions possibles du jury](#9-questions-possibles-du-jury)
10. [Plan B](#10-plan-b-si-ça-bloque)
11. [Préparer S7](#11-préparer-s7)

## Déroulé minuté

| Créneau | Contenu | Qui |
| --- | --- | --- |
| 0:00–0:10 | Rappel actif sur S5 (partie 1) | Chacun seul, sans notes |
| 0:10–0:15 | Relance : `pytest` dans `S5/` puis `S6/` (partie 2) | Martin |
| 0:15–0:40 | Théorie au tableau (partie 3) | Les deux |
| 0:40–1:45 | Code, tâches 0 à 4 (partie 4) | Martin au clavier, Jean vérifie les dimensions |
| 1:45–1:55 | Explication croisée (partie 6) | Jean |
| 1:55–2:00 | Journal, commit, push (partie 7) | Martin |

Si S5 n'est pas finie, ses tâches 0 à 3 passent d'abord (l'attention testée est indispensable). On coupe alors dans cet ordre : le bonus, puis le test du nombre de paramètres, puis `MultiTete` avec une seule tête (on garde la boucle pour plus tard).

---

## 0. Avant la séance

### 0.1 Récupérer les fichiers

```
cd "U:\TIPE TRANSFORMER"
git pull
```

On obtient :

```
S6/
├── GUIDE.md                      ← ce guide
├── journal.md                    ← à remplir à la clôture
├── pytest.ini
├── src/
│   ├── couches_ajouts.py         ← LayerNorm et le paramètre ecart_type, à coller dans couches.py
│   ├── attention_ajouts.py       ← MultiTete, à coller dans attention.py
│   └── transformer.py            ← Bloc et MiniGPT
├── tests/
│   ├── test_multi_tete.py
│   ├── test_layernorm.py
│   └── test_transformer.py
├── experiences/
│   └── s6_parametres.py          ← où sont les paramètres ? (et bonus sinusoïdal)
└── figures/
```

Les fichiers `*_ajouts.py` contiennent seulement les **nouveautés**, avec leurs docstrings. On les colle à la fin des fichiers recopiés de S5 (tâche 0), puis on supprime les `*_ajouts.py`.

### 0.2 Faire le point sur S5

Il faut, **finis et testés** : `Embedding` (avec son test de gradient), `masque_causal`, `attention_produit_scalaire` et la classe `Attention`. La heatmap et le chronométrage ne bloquent pas S6 : s'ils manquent, on les finit à la maison.

```
cd "U:\TIPE TRANSFORMER"
Select-String -Path S5\src\*.py, S5\tests\*.py -Pattern "^\s+pass$"
```

### 0.3 La prédiction à préparer

Avant mardi, chacun réfléchit seul à la question posée à la fin de S5 : **quelle est la perte d'un modèle non entraîné sur un vocabulaire de $|V|$ symboles ?** On l'écrira dans le journal en début de tâche 4, **avant** de lancer le test.

---

## 1. Rappel actif (0:00–0:10, seul, sans notes)

1. Les quatre formules de l'attention à une tête, avec la forme de chaque matrice.
2. Pourquoi divise-t-on par $\sqrt{d_k}$ ? Le calcul de variance en deux lignes.
3. Où met-on le masque causal, et avec quelle valeur ? Que vaut la première ligne de $A$ ?
4. Pourquoi le backward de l'embedding utilise-t-il `np.add.at` ?

<details>
<summary>Réponses (à ouvrir seulement après avoir écrit)</summary>

1. $Q = XW_q$, $K = XW_k$, $V = XW_v$ `(T, d_k)` ; $A = \text{softmax}(QK^\top/\sqrt{d_k})$ `(T, T)` ; $Y = AV$ `(T, d_k)`.
2. Si les coordonnées de $q$ et $k$ sont indépendantes, de moyenne 0 et de variance 1, $\text{Var}(q \cdot k) = \sum_m \text{Var}(q_m k_m) = d_k$. Diviser par $\sqrt{d_k}$ ramène la variance à 1, et le softmax ne sature plus.
3. $-\infty$ sur le triangle strictement supérieur ($j > i$), **avant** le softmax. La première ligne vaut $(1, 0, \dots, 0)$.
4. Un symbole répété reçoit la somme des gradients de toutes ses positions. `dE[tokens] += G` écrase les répétitions.

</details>

---

## 2. Relance (0:10–0:15)

```
cd "U:\TIPE TRANSFORMER\S5"
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m pytest -v
cd "U:\TIPE TRANSFORMER\S6"
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m pytest -v
```

---

## 3. Théorie (0:15–0:40, au tableau)

### 3.1 Plusieurs têtes (6 min)

Une seule tête calcule **une** façon de regarder la séquence : une seule matrice $A$. Avec $h$ têtes, chacune a ses propres $W_q$, $W_k$, $W_v$, et donc sa propre matrice $A$. Une tête peut regarder le caractère précédent pendant qu'une autre regarde le début du mot.

Pour garder le même coût, on **découpe** la dimension : chaque tête travaille en $d_k = d_\text{modèle} / h$.

$$Y_i = \text{Attention}_i(X) \quad (T, d_k), \qquad Y_c = [Y_1 \,|\, Y_2 \,|\, \dots \,|\, Y_h] \quad (T, d_\text{modèle}), \qquad \text{sortie} = Y_c W_o \quad (T, d_\text{modèle})$$

La concaténation se fait **en colonnes** (`np.concatenate(..., axis=1)`), puis la matrice $W_o$ `(d, d)` mélange les têtes entre elles.

**Nombre de paramètres** : chaque tête a 3 matrices $(d, d_k)$, soit $3 d\, d_k$. Pour $h$ têtes : $3 d\, h\, d_k = 3d^2$. Plus $W_o$ : $d^2$. Total : $4d^2$, **quel que soit $h$**.

<details>
<summary>Exemple chiffré avec la configuration du mini-GPT</summary>

$d_\text{modèle} = 32$ et $h = 4$, donc $d_k = 8$. Chaque tête a 3 matrices $32 \times 8 = 256$ coefficients, soit 768 par tête et $4 \times 768 = 3\,072$ pour les 4 têtes. $W_o$ a $32 \times 32 = 1\,024$ coefficients. Total : $4\,096 = 4 \times 32^2$. Avec une seule tête de taille 32, on aurait $3 \times 32 \times 32 + 1\,024 = 4\,096$ aussi.

Le calcul de $QK^\top$, lui, coûte $T^2 d_k$ **par tête**, soit $T^2 d$ pour les $h$ têtes : le même coût qu'une grosse tête.

</details>

<details>
<summary>Pourquoi a-t-on besoin de Wo après la concaténation ?</summary>

Sans $W_o$, la sortie serait juste les têtes posées côte à côte : les colonnes 0 à 7 viendraient de la tête 1, les colonnes 8 à 15 de la tête 2, etc. Chaque coordonnée ne contiendrait l'information que d'**une** tête. $W_o$ est une couche linéaire qui recombine : chaque coordonnée de sortie devient une combinaison des résultats de toutes les têtes.

En S12, quand on retirera une tête, on retirera ses 3 matrices **et** les $d_k$ lignes de $W_o$ qui lui correspondent. C'est un élagage **structuré** : les matrices rétrécissent vraiment.

</details>

### 3.2 L'encodage de position (3 min)

On l'a vu en S5 : sans information de position, l'attention ne connaît pas l'ordre. On ajoute à chaque vecteur de token un vecteur qui dépend **seulement de sa position** :

$$X = E[\text{tokens}] + P[0, 1, \dots, T-1] \qquad E \text{ de forme } (|V|, d), \quad P \text{ de forme } (T_\text{max}, d)$$

$P$ est appris, exactement comme $E$. C'est donc une deuxième `Embedding`, de $T_\text{max}$ « symboles » (les positions), qu'on interroge avec `np.arange(T)`. Rien à écrire de nouveau.

<details>
<summary>Pourquoi additionner plutôt que concaténer ?</summary>

On pourrait concaténer $[E_\text{token} \,|\, P_\text{position}]$, mais la dimension doublerait, et avec elle le coût de tout le réseau. L'addition garde la dimension $d$. Elle ne mélange pas irrémédiablement les deux informations : en dimension 32, le réseau peut apprendre à ranger l'information de position et celle du caractère dans des directions différentes.

Conséquence pratique : le modèle ne peut pas traiter plus de $T_\text{max}$ positions, car $P$ n'a que $T_\text{max}$ lignes. D'où l'`assert T <= T_max` dans `MiniGPT.avant`, et la fenêtre glissante de la génération en S8.

L'encodage **sinusoïdal** de l'article original (bonus B2) n'est pas appris : il est calculé par une formule, et marche pour n'importe quelle position.

</details>

### 3.3 LayerNorm : normaliser chaque ligne (5 min)

Pour chaque ligne $x$ (une position), de dimension $d$ :

$$\mu = \frac{1}{d}\sum_{j} x_j, \qquad \sigma^2 = \frac{1}{d}\sum_j (x_j - \mu)^2, \qquad \hat{x}_j = \frac{x_j - \mu}{\sqrt{\sigma^2 + \varepsilon}}, \qquad y_j = \gamma_j\, \hat{x}_j + \beta_j$$

- Après la normalisation, chaque ligne $\hat{x}$ a une moyenne 0 et une variance (presque) 1.
- $\gamma$ et $\beta$, de forme `(d,)`, sont appris. Ils permettent au réseau de choisir une autre échelle si c'est utile. Au départ, $\gamma = 1$ et $\beta = 0$.
- $\varepsilon = 10^{-5}$ évite la division par 0 si une ligne est constante.

| Objet | Forme |
| --- | --- |
| $X$, $\hat{X}$, $Y$ | `(T, d)` |
| $\mu$, $\sigma$ | `(T, 1)` : `keepdims=True` |
| $\gamma$, $\beta$ | `(d,)` : diffusés sur chaque ligne |

<details>
<summary>Exemple chiffré : la ligne (1, 2, 3, 4)</summary>

$\mu = 2{,}5$. Écarts : $(-1{,}5 ;\ -0{,}5 ;\ 0{,}5 ;\ 1{,}5)$. $\sigma^2 = (2{,}25 + 0{,}25 + 0{,}25 + 2{,}25)/4 = 1{,}25$, donc $\sigma \approx 1{,}1180$. Résultat : $(-1{,}3416 ;\ -0{,}4472 ;\ 0{,}4472 ;\ 1{,}3416)$.

C'est la valeur de contrôle de `test_layernorm_valeurs`.

</details>

<details>
<summary>Quelle différence avec la normalisation des pixels en S4 ?</summary>

En S4, on divisait **tous** les pixels par la même constante (16), une fois pour toutes, avant l'entraînement. LayerNorm normalise **chaque ligne avec ses propres statistiques**, à chaque passage, à l'intérieur du réseau. Le but est le même : garder des valeurs d'ordre de grandeur 1, pour que le pas d'apprentissage et l'initialisation restent adaptés. Mais ici, la normalisation s'adapte à ce que produisent les couches précédentes, qui change pendant l'entraînement.

Attention au piège de NumPy : `np.var` divise par $d$ par défaut (`ddof=0`). C'est ce qu'on veut. Ne pas mettre `ddof=1`.

</details>

### 3.4 Connexion résiduelle et bloc pre-norm (6 min)

**Connexion résiduelle** : au lieu de remplacer $X$ par $f(X)$, on **ajoute** : $X \leftarrow X + f(X)$. Chaque bloc apporte une correction à un « flux » qui traverse tout le réseau.

**Le bloc à la GPT-2 (pre-norm)** :

$$X_1 = X + \text{MHA}(\text{LN}_1(X)), \qquad X_2 = X_1 + \text{MLP}(\text{LN}_2(X_1))$$

avec le **MLP de position** $\text{MLP}(Z) = \text{ReLU}(ZW_1 + b_1)\,W_2 + b_2$, de $d$ vers $4d$ puis de $4d$ vers $d$, appliqué à chaque ligne séparément. Ce sont deux `Lineaire` et une `ReLU` de S3.

```
     X ──────────────┬───────────────► (+) ── X1 ─────────────┬──────────────► (+) ── X2
                     │                  ▲                     │                 ▲
                     └► LN1 ► MHA ──────┘                     └► LN2 ► MLP ─────┘
```

- **L'attention** fait communiquer les positions entre elles (elle mélange les lignes).
- **Le MLP** transforme chaque position séparément (il ne mélange pas les lignes).

<details>
<summary>Pourquoi les connexions résiduelles aident-elles ?</summary>

Deux raisons, qu'on reverra en S7.

1. **Au départ**, si $f(X)$ est petit, le bloc est proche de l'identité : $X + f(X) \approx X$. Empiler des blocs ne détruit donc pas l'information de l'embedding, même avec des poids aléatoires.
2. **Pour le gradient**, la dérivée de $X + f(X)$ par rapport à $X$ est $I + f'(X)$. Le terme $I$ fait passer le gradient **directement**, sans être multiplié par les dérivées de chaque couche. Sans lui, le gradient traverserait $L$ produits de matrices et pourrait s'éteindre (c'est le même problème que l'init trop petite de S3, vu dans le visuel « Initialisation et profondeur »).

En S7, cela se traduit par une règle très simple : **à une addition, les gradients se recopient dans les deux branches, puis s'additionnent**.

</details>

<details>
<summary>Pre-norm ou post-norm : lequel choisir, et pourquoi ? (question de jury probable)</summary>

L'article original (*Attention Is All You Need*, 2017) utilise le **post-norm** : $X_1 = \text{LN}(X + \text{MHA}(X))$. La normalisation est appliquée **après** l'addition. GPT-2 (2019) utilise le **pre-norm** : on normalise l'entrée de chaque branche, et le flux résiduel $X$ n'est jamais normalisé.

On choisit le **pre-norm**, pour trois raisons :

1. Le chemin résiduel $X \to X_1 \to X_2$ est une **somme pure**. Le gradient y passe sans traverser aucune LayerNorm (voir le menu précédent). En post-norm, il traverse une LayerNorm à chaque bloc.
2. En pratique, le pre-norm s'entraîne de façon plus stable, sans période d'« échauffement » du pas d'apprentissage. C'est ce qu'utilisent GPT-2 et ses successeurs.
3. Il faut alors **une LayerNorm finale** (`ln_f`) avant la dernière couche, car le flux résiduel n'a jamais été normalisé.

Le README décrit les deux variantes. Ce choix doit être écrit dans le journal, avec sa justification.

</details>

### 3.5 Le modèle complet et sa perte de départ (5 min)

```
tokens (T,) ──► E[tokens] + P[0..T-1] ──► Bloc 1 ──► ... ──► Bloc L ──► LN_f ──► Lineaire(d, |V|) ──► logits (T, |V|)
```

Pour chaque position $t$, la ligne $t$ des logits donne, après softmax, une distribution sur le **caractère suivant**. La perte est l'entropie croisée de S4, avec pour cibles les tokens décalés d'un cran :

$$\text{entrée} = (x_0, \dots, x_{T-1}), \qquad \text{cibles} = (x_1, \dots, x_T), \qquad L = -\frac{1}{T}\sum_{t} \ln p_t(x_{t+1})$$

<details>
<summary>Exemple : entrée et cibles sur « bonjour »</summary>

| Position | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- | --- |
| Entrée | b | o | n | j | o | u |
| Cible | o | n | j | o | u | r |

À la position 2, le modèle a vu « bon » (grâce au masque, rien d'autre) et doit prédire « j ». Une seule séquence de longueur $T$ donne donc **$T$ exemples d'entraînement** à la fois. C'est ce qui rend l'entraînement efficace.

</details>

**La prédiction de la perte initiale.** Si le modèle ne sait rien, il répond $1/|V|$ pour chaque caractère, et la perte vaut $-\ln(1/|V|) = \ln|V|$. Pour y arriver vraiment, on initialise la **dernière** couche avec de tout petits poids (écart-type 0,02). Les logits sont alors proches de 0 et le softmax est presque uniforme.

<details>
<summary>Que se passerait-il avec l'init de He pour la dernière couche ?</summary>

Après `ln_f`, chaque ligne a une variance proche de 1. Avec l'init de He, chaque logit est une somme de $d$ termes de variance $2/d$ : sa variance est d'environ 2, son écart-type d'environ 1,4. Le softmax n'est plus uniforme : certains caractères reçoivent au hasard une forte probabilité, et la perte de départ est plus haute que $\ln|V|$ (d'environ 1 ici). Le modèle commence par « désapprendre » ces préférences aléatoires.

Avec un écart-type de 0,02, les logits ont un écart-type d'environ 0,12 (valeur de référence) : la perte de départ est à quelques centièmes de $\ln|V|$. C'est pour cela que `Lineaire` reçoit aujourd'hui un paramètre facultatif `ecart_type`.

</details>

**Nombre de paramètres.** Pour un bloc : $4d^2$ (attention) $+\ 8d^2 + 5d$ (MLP : $d \times 4d + 4d + 4d \times d + d$) $+\ 4d$ (deux LayerNorm). Total $12d^2 + 9d$. Pour le modèle :

$$N = L(12d^2 + 9d) + \underbrace{|V| d}_{E} + \underbrace{T_\text{max} d}_{P} + \underbrace{2d}_{\text{LN}_f} + \underbrace{d|V| + |V|}_{\text{tête}}$$

Le plan donne l'approximation $N \approx 12 L d^2 + |V| d$, qui oublie les petits termes en $d$ et suppose que la tête de sortie **réutilise** $E$.

<details>
<summary>Le calcul pour notre configuration (d = 32, h = 4, L = 2, T_max = 32)</summary>

Avec $|V| = 82$ (le corpus des Fables, S8) :

- 2 blocs : $2 \times (12 \times 1\,024 + 9 \times 32) = 2 \times 12\,576 = 25\,152$ ;
- $E$ : $82 \times 32 = 2\,624$ ; $P$ : $32 \times 32 = 1\,024$ ; $\text{LN}_f$ : 64 ;
- tête : $32 \times 82 + 82 = 2\,706$.

Total : **31 570**. L'approximation du plan donne $24\,576 + 2\,624 = 27\,200$. L'écart vient surtout de la tête (2 706) et de $P$ (1 024).

Avec $|V| = 11$ (« bonjour le monde ») : **26 955**.

Remarque pour l'élagage (S12) : les MLP pèsent $8d^2$ sur $12d^2$ par bloc, soit **les 2/3 des paramètres des blocs**.

</details>

<details>
<summary>Qu'est-ce que « réutiliser E » pour la tête (weight tying) ?</summary>

La tête de sortie a une matrice $(d, |V|)$, et l'embedding une matrice $(|V|, d)$. On pourrait prendre $W_\text{tête} = E^\top$ : le même vecteur sert à **lire** un caractère et à **l'écrire**. GPT-2 le fait. Cela économise $d|V|$ paramètres.

On ne le fait pas : le backward serait plus délicat (le gradient de $E$ recevrait deux contributions, celle de l'embedding et celle de la tête). On garde deux matrices séparées, et on le dit si le jury compare au chiffre du plan.

</details>

---

## 4. Code (0:40–1:45)

### Vue d'ensemble des tâches

| Ordre | Fichier | Contenu | Tests associés | Durée |
| --- | --- | --- | --- | --- |
| 0 | `src/` | recopier S5, coller les `*_ajouts.py` | les tests recopiés | 5 min |
| 1 | `src/attention.py` | `MultiTete` | `tests/test_multi_tete.py` | 15 min |
| 2 | `src/couches.py` | `LayerNorm`, et `ecart_type` pour `Lineaire` | `tests/test_layernorm.py` | 10 min |
| 3 | `src/transformer.py` | `Bloc`, `MiniGPT` | `test_bloc_formes`, `test_formes_du_modele` | 20 min |
| 4 | `tests/test_transformer.py` | perte initiale, causalité, paramètres | les 3 derniers tests | 15 min |

**Minimum vital** si tout va mal : tâches 0 à 3 et le test de la perte initiale.

### Tâche 0 : recopier S5 (5 min)

1. Depuis la racine du dépôt :
   ```
   Copy-Item S5\src\couches.py, S5\src\verif_gradient.py, S5\src\data.py, S5\src\embedding.py, S5\src\attention.py S6\src\
   Copy-Item S5\tests\*.py S6\tests\
   ```
2. Coller le contenu de `S6/src/couches_ajouts.py` à la fin de `S6/src/couches.py` (sans la ligne `import numpy as np`, déjà présente), puis supprimer `couches_ajouts.py`. Même chose pour `attention_ajouts.py` dans `attention.py`.
3. `pytest` dans `S6/` : les tests recopiés passent.

### Tâche 1 : `MultiTete` (15 min)

1. `__init__(d_modele, h, rng, causal=True)` : `assert d_modele % h == 0`, `d_k = d_modele // h`, une liste de `h` objets `Attention(d_modele, d_k, rng, causal)`, **puis** `Wo` tirée avec le même écart-type $\sqrt{1/d}$.
2. `avant(X)` : la liste des sorties des têtes, `np.concatenate(..., axis=1)` gardée dans `self.Yc`, puis `self.Yc @ self.Wo`.
3. `parametres()` : un dictionnaire `{"tete0.Wq": ..., ..., "Wo": ...}` (voir le docstring).
4. Les tests de `tests/test_multi_tete.py`.

**Valeurs de contrôle** (`MultiTete(8, 2, np.random.default_rng(0))`, `X = np.random.default_rng(1).normal(size=(4, 8))`) :
- sortie `(4, 8)` ; `Y[0, :4]` ≈ `[0.1301, 1.2816, 0.9356, -0.5140]` ;
- `Wo[0, :3]` ≈ `[0.3843, -0.0179, -0.1001]` ;
- `tetes[0].A[1, :2]` ≈ `[0.5106, 0.4894]` ;
- 256 paramètres $= 4 \times 8^2$ ;
- avec $h = 1$ et `Wo = np.eye(8)`, la sortie est celle de `Attention(8, 8, np.random.default_rng(0))`.

**Pièges :**
- `axis=0` dans la concaténation : on empile les positions au lieu des coordonnées, la forme devient `(h T, d_k)`.
- Tirer `Wo` **avant** les têtes : le calcul reste juste, mais on ne retrouve plus les valeurs de contrôle.

<details>
<summary>Pourquoi le test h = 1 marche-t-il ?</summary>

Avec $h = 1$, il y a une seule tête de taille $d_k = d$, créée en premier avec le `rng` neuf : ses $W_q$, $W_k$, $W_v$ sont exactement celles de `Attention(8, 8, default_rng(0))`. La concaténation d'une seule sortie ne change rien. Il reste $W_o$ : en la remplaçant par l'identité, $Y_c W_o = Y_c$. Le test vérifie donc que l'assemblage (liste, concaténation, projection) ne casse pas l'attention de S5.

</details>

<details>
<summary>À quoi sert la méthode parametres() ?</summary>

Elle renvoie un dictionnaire `nom → tableau` qui contient **les vrais tableaux** du modèle (pas des copies). On s'en servira trois fois :

1. aujourd'hui, pour **compter** les paramètres : `sum(p.size for p in modele.parametres().values())` ;
2. en S7, pour **vérifier tous les gradients** en une boucle ;
3. en S8, pour que l'optimiseur Adam **modifie les poids en place**.

Pour un objet composé, on préfixe les noms : la tête 0 renvoie `{"Wq": ...}`, et `MultiTete` en fait `"tete0.Wq"`. Le bloc en fera `"mha.tete0.Wq"`, et le modèle `"bloc0.mha.tete0.Wq"`. On sait toujours d'où vient chaque tableau.

</details>

### Tâche 2 : `LayerNorm` (10 min)

1. `__init__(d, eps=1e-5)` : `gamma = np.ones(d)`, `beta = np.zeros(d)`.
2. `avant(X)` : moyenne et variance **par ligne** avec `keepdims=True`, puis $\hat{X}$, puis `gamma * Xc + beta`. Garder `self.Xc` et `self.sigma` (pour S7).
3. `parametres()` : `{"gamma": ..., "beta": ...}`.
4. Dans `Lineaire.__init__`, ajouter le paramètre `ecart_type=None` : s'il vaut `None`, on prend l'écart-type de He comme avant.
5. Les tests de `tests/test_layernorm.py`.

**Valeurs de contrôle :**
- `[[1, 2, 3, 4], [2, 2, 2, 6]]` → `[[-1.3416, -0.4472, 0.4472, 1.3416], [-0.5773, -0.5773, -0.5773, 1.7320]]` ;
- chaque ligne a une moyenne 0 et une variance $\approx 1$ (à $10^{-5}$ près, à cause de $\varepsilon$) ;
- une ligne constante `[[5, 5, 5, 5]]` donne `[[0, 0, 0, 0]]`, **sans warning** ;
- `Lineaire(2, 4, np.random.default_rng(0)).W[0]` vaut toujours `[0.1257, -0.1321, 0.6404, 0.1049]`.

**Pièges :**
- `axis=0` : on normalise les colonnes (les positions entre elles), ce qui mélange l'information des positions futures dans le passé. Le test de causalité de la tâche 4 le détecte.
- `np.std(X, axis=1)` sans `keepdims` : forme `(T,)`, la division se fait colonne par colonne ou échoue.

### Tâche 3 : `Bloc` et `MiniGPT` (20 min)

1. `Bloc.__init__(d_modele, h, rng)` : **dans cet ordre** `ln1`, `mha`, `ln2`, `lin1 = Lineaire(d, 4d, rng)`, `relu`, `lin2 = Lineaire(4d, d, rng)`.
2. `Bloc.avant(X)` : les deux lignes de la partie 3.4.
3. `MiniGPT.__init__(n_symboles, d_modele=32, h=4, L=2, T_max=32, graine=0)` : un seul `rng`, puis **dans cet ordre** `emb_tok`, `emb_pos`, les `L` blocs, `ln_f`, `tete = Lineaire(d, n_symboles, rng, ecart_type=0.02)`.
4. `MiniGPT.avant(tokens)` : partie 3.5. `assert len(tokens) <= self.T_max`.
5. `MiniGPT.perte(tokens, cibles)` : les logits, le one-hot des cibles (`np.eye(n_symboles)[cibles]`), et la `SoftmaxEntropieCroisee` de S4.
6. `parametres()` et `nombre_parametres()`.
7. Les tests `test_bloc_formes` et `test_formes_du_modele`.

**Valeurs de contrôle :**
- `Bloc(32, 4, np.random.default_rng(0))` avec `X = np.random.default_rng(1).normal(size=(5, 32))` : sortie `(5, 32)`, première ligne ≈ `[-2.1969, 1.4952, -0.7825, ...]` ; 12 576 paramètres $= 12 \times 32^2 + 9 \times 32$ ;
- `MiniGPT(11)` sur les tokens de « bonjour le monde » (entrée `t[:-1]`, 15 tokens) : logits `(15, 11)`, `Z[0, :4]` ≈ `[0.0375, -0.0598, -0.1433, 0.3883]` ;
- `MiniGPT(11).parametres()` contient 48 tableaux, dont `"emb_tok.E"` `(11, 32)`, `"emb_pos.E"` `(32, 32)`, `"bloc0.mha.tete0.Wq"` `(32, 8)`, `"bloc0.lin1.W"` `(32, 128)` et `"tete.W"` `(32, 11)`.

**Pièges :**
- `X = self.mha.avant(self.ln1.avant(X))` sans le `X +` : plus de connexion résiduelle. Les formes restent justes, mais la valeur de contrôle du bloc ne correspond plus.
- Normaliser `X` en place : `X = self.ln1.avant(X)` puis `X = X + self.mha.avant(X)`. Le flux résiduel est alors normalisé : c'est du post-norm déguisé.
- Oublier `ln_f` : la perte initiale est un peu plus loin de $\ln|V|$ et la valeur de contrôle de `Z[0, :4]` change.

### Tâche 4 : les tests du modèle (15 min)

1. **Avant de lancer le test**, chacun écrit dans le journal la perte initiale attendue pour $|V| = 11$ et pour $|V| = 82$ (partie 3.5).
2. `test_perte_initiale_proche_de_ln_V` : $|L - \ln|V|| < 0{,}1$.
3. `test_causalite` : changer le token 10 ne change aucune sortie de position < 10, mais change les autres.
4. `test_nombre_de_parametres` : `nombre_parametres()` est égal à la formule exacte de la partie 3.5.

**Valeurs de contrôle :**
- `MiniGPT(11)`, « bonjour le monde » (entrée `t[:-1]`, cibles `t[1:]`) : perte ≈ **2,3616**, contre $\ln 11 \approx 2{,}3979$ ;
- `MiniGPT(82)`, 32 tokens tirés avec `np.random.default_rng(1).integers(0, 82, size=32)` (entrée), puis 32 autres (cibles) : perte ≈ **4,4221**, contre $\ln 82 \approx 4{,}4067$ ; écart-type des logits ≈ 0,117 ;
- causalité, sur la même entrée de 32 tokens : en changeant le token 10, l'écart maximal est **exactement 0** pour les positions 0 à 9, et d'environ 0,29 pour les positions 10 à 31 ;
- paramètres : 26 955 pour $|V| = 11$, **31 570** pour $|V| = 82$.

<details>
<summary>Pourquoi l'écart de causalité est-il exactement 0, et pas seulement très petit ?</summary>

Pour une position $i < 10$, la ligne $i$ de $A$ a des zéros **exacts** sur les colonnes $j > i$ (car $e^{-\infty} = 0$ en flottants). Le token 10 n'entre donc dans aucun calcul de la ligne $i$ : ni dans l'attention, ni dans la LayerNorm (qui ne travaille que sur sa ligne), ni dans le MLP (idem). Les flottants calculés pour les positions 0 à 9 sont donc **les mêmes opérations sur les mêmes nombres** : l'écart vaut 0, pas $10^{-16}$.

Si l'écart n'est pas nul, quelque chose mélange les positions : un masque oublié dans une tête, une LayerNorm sur `axis=0`, ou une moyenne sur toute la matrice.

</details>

<details>
<summary>Pourquoi la perte initiale n'est-elle pas exactement ln|V| ?</summary>

Les logits ne sont pas exactement nuls : ils ont un écart-type d'environ 0,12. Le softmax est donc presque uniforme, mais pas tout à fait, et sur une seule séquence les cibles tombent par hasard sur des caractères un peu plus ou un peu moins probables. L'écart (quelques centièmes) peut être positif ou négatif. Sur des milliers de séquences, la moyenne serait légèrement **au-dessus** de $\ln|V|$ : un softmax non uniforme est, en moyenne, plus mauvais que le hasard pur pour des cibles aléatoires.

</details>

---

## 5. Bonus (seulement si tout le reste est vert)

### B1. Où sont les paramètres ? (5 min)

`repartition` dans `experiences/s6_parametres.py` : pour `MiniGPT(82)`, regrouper les paramètres par famille (embeddings, attention, MLP, LayerNorm, tête), puis afficher les pourcentages. **Prédiction d'abord** : quelle famille est la plus grosse ?

<details>
<summary>Réponse de référence (à ouvrir après)</summary>

Sur 31 570 : MLP 16 704 (52,9 %), attention 8 192 (25,9 %), embeddings 3 648 (11,6 %), tête 2 706 (8,6 %), LayerNorm 320 (1,0 %). Les MLP font bien les 2/3 des paramètres des blocs (16 704 sur 25 152). C'est une donnée clé pour l'élagage de S12 : retirer des têtes ne touche qu'un quart du modèle.

</details>

### B2. L'encodage sinusoïdal (15 min, *bonus du plan*)

`encodage_sinusoidal(T_max, d)` dans `experiences/s6_parametres.py` :

$$P_{t,\,2i} = \sin\!\left(\frac{t}{10000^{2i/d}}\right), \qquad P_{t,\,2i+1} = \cos\!\left(\frac{t}{10000^{2i/d}}\right)$$

Afficher $P$ en image (`imshow`), et le produit scalaire $P_t \cdot P_{t'}$ en fonction de $|t - t'|$.

<details>
<summary>Que doit-on observer, et pourquoi c'est intéressant ?</summary>

Chaque paire de colonnes oscille à une fréquence différente : rapide pour les premières colonnes, très lente pour les dernières. Une position est donc codée comme l'heure sur plusieurs aiguilles. Le produit scalaire $P_t \cdot P_{t'}$ ne dépend que de l'écart $t - t'$ (formule $\cos a \cos b + \sin a \sin b = \cos(a - b)$) : il est maximal pour $t = t'$ et diminue avec la distance. L'attention, qui calcule des produits scalaires, a donc accès aux distances relatives.

Ce n'est **pas** utilisé dans notre modèle (on garde $P$ appris). C'est une piste pour l'oral, si on parle des choix d'architecture.

</details>

---

## 6. Explication croisée (1:45–1:55)

Jean explique, sans regarder le code :

1. Le trajet complet d'une séquence de 15 tokens, jusqu'aux logits `(15, 11)`, avec la forme après chaque brique.
2. La différence entre ce que fait l'attention (mélanger les positions) et ce que fait le MLP (transformer chaque position).
3. Le choix pre-norm, en trois phrases.

Martin pose ensuite deux questions de la partie 9.

---

## 7. Clôture (1:55–2:00)

1. Remplir `S6/journal.md` : la prédiction de la perte initiale (et l'heure à laquelle elle a été écrite), le choix pre-norm avec sa justification.
2. Commit et push :

```
cd "U:\TIPE TRANSFORMER"
git add S6
git commit -m "S6 : multi-head, LayerNorm, bloc pre-norm et mini-GPT (forward)"
git push origin main
```

---

## 8. Fiche-équation n°6 (à recopier sur une feuille A5)

**Multi-head** : $h$ têtes de $d_k = d/h$ ; $[Y_1 | \dots | Y_h]\,W_o$ ; $4d^2$ paramètres quel que soit $h$.

**Position** : $X = E[\text{tokens}] + P[0..T-1]$, $P$ `(T_max, d)` appris.

**LayerNorm** (par ligne) : $\hat{x} = (x - \mu)/\sqrt{\sigma^2 + \varepsilon}$, $y = \gamma \hat{x} + \beta$.

**Bloc pre-norm** : $X_1 = X + \text{MHA}(\text{LN}_1 X)$ ; $X_2 = X_1 + \text{MLP}(\text{LN}_2 X_1)$ ; MLP $d \to 4d \to d$.

**Modèle** : embeddings → $L$ blocs → $\text{LN}_f$ → tête $(d, |V|)$ → logits `(T, |V|)`. Cibles = entrée décalée d'un cran.

**Tests** : perte initiale $\approx \ln|V|$ ; causalité exacte ; $N = L(12d^2 + 9d) + |V|d + T_\text{max}d + 2d + d|V| + |V|$.

**Pièges** : concaténer en `axis=1` ; LayerNorm sur `axis=1` avec `keepdims` ; garder le `X +`.

**Phrase à retenir** : « l'attention fait parler les positions, le MLP fait réfléchir chacune ».

---

## 9. Questions possibles du jury

1. **Pourquoi plusieurs têtes ?** *Piste : chaque tête calcule sa propre matrice $A$, donc sa propre façon de regarder la séquence. Avec $d_k = d/h$, le nombre de paramètres ($4d^2$) et le coût restent ceux d'une grosse tête.*
2. **Pre-norm ou post-norm ?** *Piste : pre-norm, comme GPT-2. Le chemin résiduel est une somme pure, le gradient le traverse sans LayerNorm, et l'entraînement est plus stable. Il faut alors une LayerNorm finale.*
3. **À quoi servent les connexions résiduelles ?** *Piste : chaque bloc ajoute une correction ; au départ le réseau est proche de l'identité, et le gradient a un chemin direct ($I + f'$).*
4. **Comment savez-vous que votre modèle est bien causal ?** *Piste : test automatique : changer le token $t$ ne change **exactement** aucune sortie de position $< t$.*
5. **Combien de paramètres, et où ?** *Piste : 31 570 pour $|V| = 82$ ; les MLP en font la moitié (2/3 des blocs). Formule exacte, comparée à l'approximation $12Ld^2 + |V|d$ du plan.*

---

## 10. Plan B (si ça bloque)

- **S5 n'est pas finie** : `Attention` et ses tests d'abord (`S5/GUIDE.md`, tâches 2 et 3), puis S6 jusqu'à la tâche 3 avec une seule tête.
- **La perte initiale vaut environ 5,4 au lieu de 4,4** : la tête est initialisée avec He (oubli de `ecart_type=0.02`).
- **La perte vaut `nan`** : une ligne entière masquée (voir S5), ou une LayerNorm qui divise par 0 (oubli de $\varepsilon$).
- **Le test de causalité échoue** : vérifier que chaque tête est créée avec `causal=True`, puis la LayerNorm (`axis=1`).
- **Le nombre de paramètres ne correspond pas** : afficher `{k: v.shape for k, v in modele.parametres().items()}` et comparer bloc par bloc à la partie 3.5. Souvent, un tableau oublié dans un `parametres()`.

---

## 11. Préparer S7

- **S7 (mardi 19 janvier 2027) : rétropropagation du Transformer. C'est la séance la plus risquée du projet, et elle est bloquante.** On écrit le backward du softmax, de l'attention, de LayerNorm, puis du bloc et du modèle entier, et on vérifie **tous** les gradients par différences finies.
- **À revoir absolument la veille** : les trois formules du backward de `Lineaire` (S3), le backward de l'embedding (S5), et le menu « Pourquoi fusionner le softmax et la perte » de S4 (la jacobienne du softmax revient).
- **Problématique** : la MCOT s'ouvre sur SCEI le 14 janvier. Chacun doit avoir ses **3 pistes écrites** avant S8 (26 janvier).
- **Relire la veille (10 min)** : la fiche n°6 et la ligne *Première action* du journal de S6.
