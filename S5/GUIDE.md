# S5 : Embeddings et self-attention

**Mardi 5 janvier 2027, 2 h. Pilote : Jean. Copilote : Martin.**

**Objectif** : écrire et tester les deux premières briques du Transformer. D'abord l'**embedding**, qui transforme chaque caractère en vecteur. Ensuite l'**attention à une tête avec masque causal**, qui permet à chaque position de regarder les positions précédentes. On les teste sur de vraies séquences, tokenisées par `src/data.py`. On mesure enfin le temps de calcul de l'attention en fonction de la longueur $T$ de la séquence, en écrivant **avant** la pente qu'on attend.

**Livrables** : `src/embedding.py` et `src/attention.py` testés (tests vraiment écrits), `figures/s5_attention.png` (heatmap), `experiences/s5_chrono.csv` et `figures/s5_chrono.png` (graphe log-log), `journal.md` rempli avec la **prédiction de pente écrite avant la mesure**, commit « S5 » poussé.

Comme dans les séances précédentes, ce guide ne donne pas le code. Il donne l'ordre, les dimensions, les questions à se poser et des **valeurs de contrôle**. Toutes ont été obtenues avec une solution de référence.

**Ce qui change par rapport à la phase 1.** Jusqu'ici, une ligne de `X` était un **exemple** (une image), et les exemples ne se parlaient jamais : chaque ligne traversait le réseau seule. Dans un Transformer, une ligne de `X` est une **position dans la phrase** (un caractère), et l'attention mélange les lignes entre elles. C'est la seule brique qui fait ça. Toutes les autres (embedding, couches linéaires, ReLU, LayerNorm) traitent encore chaque ligne séparément.

<details>
<summary>Pourquoi ce guide insiste-t-il sur les formes des matrices ?</summary>

Dans le MLP, il n'y avait qu'une sorte de matrice : `(n, d)`, des exemples en lignes et des caractéristiques en colonnes. Avec l'attention, une deuxième sorte apparaît : la matrice d'attention `A`, de forme `(T, T)`, qui met en relation **deux positions**. Confondre `(T, d)` et `(T, T)` est l'erreur la plus fréquente. Elle est d'autant plus sournoise que, si par hasard $d_k = T$, un produit faux ne lève aucune erreur. D'où la règle de la séance : **on écrit la forme à côté de chaque ligne de code**, et le copilote la vérifie.

</details>

---

## Sommaire

0. [Avant la séance : récupérer les fichiers, faire le point sur S4](#0-avant-la-séance)
1. [Rappel actif (10 min)](#1-rappel-actif-010010-seul-sans-notes)
2. [Relance (5 min)](#2-relance-010015)
3. [Théorie (25 min)](#3-théorie-015040-au-tableau)
4. [Code (65 min)](#4-code-040145)
5. [Bonus](#5-bonus-seulement-si-tout-le-reste-est-vert)
6. [Explication croisée (10 min)](#6-explication-croisée-145155)
7. [Clôture (5 min)](#7-clôture-155200)
8. [Fiche-équation n°5](#8-fiche-équation-n5-à-recopier-sur-une-feuille-a5)
9. [Questions possibles du jury](#9-questions-possibles-du-jury)
10. [Plan B](#10-plan-b-si-ça-bloque)
11. [Préparer S6](#11-préparer-s6)

## Déroulé minuté

| Créneau | Contenu | Qui |
| --- | --- | --- |
| 0:00–0:10 | Rappel actif sur S4 (partie 1) | Chacun seul, sans notes |
| 0:10–0:15 | Relance : `pytest` dans `S4/` puis `S5/` (partie 2) | Jean |
| 0:15–0:40 | Théorie au tableau (partie 3) | Les deux |
| 0:40–1:45 | Code, tâches 0 à 5 (partie 4) | Jean au clavier, Martin vérifie les dimensions |
| 1:45–1:55 | Explication croisée (partie 6) | Martin |
| 1:55–2:00 | Journal, commit, push (partie 7) | Jean |

Si S4 n'est pas fini (partie 0.2), **S4 passe d'abord** : c'est une séance bloquante. On coupe alors dans cet ordre : le bonus, puis le chronométrage (tâche 5, à finir à la maison), puis la heatmap (tâche 4). Les tests de l'attention (tâche 3) passent avant tout.

---

## 0. Avant la séance

### 0.1 Récupérer les fichiers

```
cd "U:\TIPE TRANSFORMER"
git pull
```

On obtient :

```
S5/
├── GUIDE.md                      ← ce guide
├── journal.md                    ← à remplir à la clôture
├── pytest.ini                    ← rend src/ visible pour pytest
├── src/
│   ├── embedding.py              ← la classe Embedding (forward et backward)
│   └── attention.py              ← masque_causal, attention_produit_scalaire, Attention
├── tests/
│   ├── test_embedding.py
│   └── test_attention.py
├── experiences/
│   ├── s5_heatmap.py             ← la matrice d'attention sur « bonjour le monde »
│   ├── s5_chrono.py              ← temps de l'attention selon T, CSV, log-log
│   └── s5_racine_dk.py           ← bonus : à quoi sert la division par √dk ?
└── figures/
```

`couches.py`, `verif_gradient.py` et `data.py` ne sont pas fournis : on les recopie (tâche 0). Le softmax de S4 resservira **tel quel**.

### 0.2 Faire le point : S4 est-elle finie ?

S4 est **bloquante**. Avant mardi, on vérifie :

- `S4/modeles/mlp_ref.npz` existe, et la précision de test est notée dans `S4/journal.md` ;
- `softmax` et `SoftmaxEntropieCroisee` sont écrits **et** testés dans `S4/src/couches.py` ;
- aucun test vide ne reste dans `S4/` :

```
cd "U:\TIPE TRANSFORMER"
Select-String -Path S4\src\*.py, S4\tests\*.py -Pattern "^\s+pass$"
```

Ce qui manque passe **en premier** mardi (plan B, partie 10). La fonction `softmax` est la seule pièce de S4 indispensable aujourd'hui.

### 0.3 Relire `src/data.py` (5 min, la veille)

La tokenisation est déjà faite : `tokeniser(texte)` renvoie `(tokens, vocabulaire, stoi, itos)`. Sur « bonjour le monde » :

- `vocabulaire` = `[' ', 'b', 'd', 'e', 'j', 'l', 'm', 'n', 'o', 'r', 'u']`, donc $|V| = 11$ ;
- `tokens` = `[1, 8, 7, 4, 8, 10, 9, 0, 5, 3, 0, 6, 8, 7, 2, 3]`, donc $T = 16$.

<details>
<summary>Que veulent dire stoi et itos ?</summary>

`stoi` (*string to integer*) est le dictionnaire caractère → numéro : `stoi['o'] = 8`. `itos` (*integer to string*) est l'inverse : `itos[8] = 'o'`. Le vocabulaire est trié, donc l'espace (code ASCII 32) vient en premier, avec le numéro 0. Un **token** est simplement le numéro d'un caractère. Le réseau ne voit jamais de lettres, seulement ces entiers.

</details>

---

## 1. Rappel actif (0:00–0:10, seul, sans notes)

Chacun écrit sur une feuille, de tête. Puis on compare entre nous, puis avec la fiche n°4 et le journal de S4.

1. Le softmax stable d'une ligne $z$, et pourquoi on peut retirer $\max_j z_j$ sans changer le résultat.
2. $\partial L/\partial Z$ pour softmax suivi de l'entropie croisée, sur un lot de $n$ exemples. Quelle est sa forme ?
3. Pourquoi trois ensembles (entraînement, validation, test) ? Lequel ne sert qu'une fois ?
4. Que donne `Z.max(axis=1)` sur `Z` de forme `(n, k)` ? Et avec `keepdims=True` ?

<details>
<summary>Réponses (à ouvrir seulement après avoir écrit)</summary>

1. $p_j = \dfrac{e^{z_j - m}}{\sum_i e^{z_i - m}}$ avec $m = \max_j z_j$. On multiplie le numérateur et le dénominateur par le même $e^{-m}$ : le quotient ne change pas. Le plus grand exposant vaut alors 0, donc plus de débordement.
2. $\dfrac{\partial L}{\partial Z} = \dfrac{P - Y}{n}$, de forme `(n, k)`, comme $Z$.
3. Entraînement pour ajuster les poids, validation pour régler les hyperparamètres, test pour une mesure honnête. Le test ne sert **qu'une fois**, à la fin.
4. `(n,)` sans `keepdims`, ce qui ne se soustrait pas ligne par ligne. `(n, 1)` avec, ce qui se soustrait à chaque ligne par broadcasting.

</details>

Si la question 1 ne revient pas : la refaire au tableau (2 min). Le softmax est **la** brique qu'on réutilise aujourd'hui.

---

## 2. Relance (0:10–0:15)

```
cd "U:\TIPE TRANSFORMER\S4"
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m pytest -v
cd "U:\TIPE TRANSFORMER\S5"
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m pytest -v
```

Dans `S4/`, tout doit être vert **et** écrit. Dans `S5/`, tout est « vert » au départ parce que tout est vide.

---

## 3. Théorie (0:15–0:40, au tableau)

### 3.1 L'embedding : une couche linéaire déguisée (5 min)

Le réseau reçoit des entiers (les tokens), mais il ne sait calculer qu'avec des vecteurs. L'embedding associe à chaque symbole du vocabulaire un vecteur de dimension $d_\text{modèle}$, rangé dans une matrice :

$$E \in \mathbb{R}^{|V| \times d_\text{modèle}} \qquad \text{la ligne } i \text{ de } E \text{ est le vecteur du symbole } i$$

Pour une séquence de $T$ tokens, on lit $T$ lignes de $E$ : `X = E[tokens]`, de forme `(T, d)`.

**Le lien avec S3.** Écrivons le token $i$ en one-hot : $y = (0, \dots, 1, \dots, 0)$, un 1 en position $i$. Alors $yE$ est exactement la ligne $i$ de $E$. Donc

$$X = Y_\text{one-hot}\, E \qquad (T, |V|) \times (|V|, d) = (T, d)$$

L'embedding est une **couche linéaire sans biais**, dont l'entrée est un one-hot. On ne fait pas le produit (il multiplierait par des zéros presque partout) : on lit directement la ligne.

**Le backward s'en déduit.** Pour `Lineaire`, $\partial L/\partial W = X^\top G$. Ici l'entrée est $Y_\text{one-hot}$, donc :

$$\frac{\partial L}{\partial E} = Y_\text{one-hot}^\top\, G \qquad (|V|, T) \times (T, d) = (|V|, d)$$

La ligne $i$ de ce produit est la **somme des lignes de $G$ aux positions où le token vaut $i$**. Un symbole qui apparaît 3 fois reçoit 3 contributions.

<details>
<summary>Exemple chiffré : pourquoi « o » reçoit-il 3 contributions ?</summary>

Dans « bonjour le monde », le « o » (token 8) apparaît aux positions 1, 4 et 12. Le vecteur `E[8]` a donc servi trois fois dans le forward. Si on change `E[8]`, on change les trois lignes `X[1]`, `X[4]` et `X[12]`. Par la règle de la chaîne, le gradient de `E[8]` est la somme des trois gradients : `G[1] + G[4] + G[12]`.

Avec `G` rempli de 1, la première colonne de `dE` vaut donc le **nombre d'apparitions** de chaque symbole : `[2, 1, 1, 2, 1, 1, 1, 2, 3, 1, 1]` (2 espaces, 1 « b », 1 « d », 2 « e », ...).

</details>

<details>
<summary>Pourquoi np.add.at et pas dE[tokens] += G ?</summary>

`dE[tokens] += G` s'écrit comme une boucle, mais NumPy l'exécute en une fois : il lit `dE[tokens]`, ajoute `G`, puis **écrit** le résultat. Quand un indice apparaît plusieurs fois dans `tokens`, les écritures s'écrasent : seule la dernière compte. Le « o » recevrait 1 contribution au lieu de 3, et `dE[:, 0]` vaudrait 1 partout.

`np.add.at(dE, tokens, G)` fait vraiment l'addition pour chaque occurrence. C'est le même piège que la matrice de confusion de S4 (`M[y_vrai, y_predit] += 1`).

Une boucle `for t in range(T): dE[tokens[t]] += G[t]` est juste aussi. Elle est plus lente, mais parfaite pour comprendre. On peut l'écrire d'abord, puis comparer.

</details>

### 3.2 La self-attention : chaque position interroge les autres (8 min, la partie la plus importante)

On part de $X$ `(T, d)`, une ligne par position. Trois projections linéaires, sans biais :

$$Q = XW_q, \quad K = XW_k, \quad V = XW_v \qquad W_q, W_k, W_v \in \mathbb{R}^{d \times d_k}, \quad Q, K, V \in \mathbb{R}^{T \times d_k}$$

- $Q$ (*query*, requête) : ce que la position **cherche** ;
- $K$ (*key*, clé) : ce que la position **offre** comme étiquette ;
- $V$ (*value*, valeur) : ce que la position **transmet** si on la choisit.

Puis :

$$S = \frac{QK^\top}{\sqrt{d_k}} \quad (T, T), \qquad A = \text{softmax}(S) \text{ ligne par ligne} \quad (T, T), \qquad Y = AV \quad (T, d_k)$$

- $S_{ij} = q_i \cdot k_j / \sqrt{d_k}$ mesure à quel point la position $i$ s'intéresse à la position $j$ ;
- chaque **ligne** de $A$ est une distribution de probabilité sur les positions : $A_{ij} \geq 0$ et $\sum_j A_{ij} = 1$ ;
- $y_i = \sum_j A_{ij}\, v_j$ est une **moyenne pondérée** des valeurs.

<details>
<summary>Une analogie : la bibliothèque</summary>

Chaque position $i$ arrive avec une question $q_i$. Chaque position $j$ a mis une étiquette $k_j$ sur son étagère et un contenu $v_j$ dedans. On compare la question à toutes les étiquettes ($q_i \cdot k_j$), on transforme ces scores en proportions (softmax), et on repart avec un mélange des contenus, dosé selon ces proportions. Si une seule étiquette correspond très bien, $A_{ij} \approx 1$ pour ce $j$, et $y_i \approx v_j$ : on a « copié » l'information de la position $j$.

Les trois matrices $W_q$, $W_k$ et $W_v$ sont apprises : c'est l'entraînement (S8) qui décide quelles questions poser et quelles étiquettes mettre. Aujourd'hui, elles sont tirées au hasard. On observe la **mécanique**, pas encore le sens.

</details>

<details>
<summary>Exemple à la main (2 positions, à faire au tableau)</summary>

$Q = K = I_2$ (la matrice identité), $V = \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}$, $d_k = 2$.

1. $QK^\top = I_2$, donc $S = I_2 / \sqrt{2} = \begin{pmatrix} 0{,}7071 & 0 \\ 0 & 0{,}7071 \end{pmatrix}$.
2. Ligne 0 : $\text{softmax}(0{,}7071 ;\ 0) = (\sigma(0{,}7071) ;\ 1 - \sigma(0{,}7071)) = (0{,}6698 ;\ 0{,}3302)$. On retrouve le lien softmax et sigmoïde de S4.
3. $A = \begin{pmatrix} 0{,}6698 & 0{,}3302 \\ 0{,}3302 & 0{,}6698 \end{pmatrix}$.
4. $y_0 = 0{,}6698 \times (1, 2) + 0{,}3302 \times (3, 4) = (1{,}6605 ;\ 2{,}6605)$.

C'est la valeur de contrôle de `test_attention_exemple_a_la_main`.

</details>

| Objet | Forme | Remarque |
| --- | --- | --- |
| $X$ | `(T, d)` | une ligne par position |
| $W_q$, $W_k$, $W_v$ | `(d, d_k)` | pas de biais |
| $Q$, $K$, $V$ | `(T, d_k)` | |
| $K^\top$ | `(d_k, T)` | `K.T` |
| $S$, $A$ | `(T, T)` | **piège** : carrée, indexée par deux positions |
| $Y$ | `(T, d_k)` | |

### 3.3 Pourquoi diviser par √dk (5 min)

Supposons que les coordonnées de $q$ et $k$ soient indépendantes, de moyenne 0 et de variance 1. Alors

$$q \cdot k = \sum_{m=1}^{d_k} q_m k_m, \qquad \mathbb{E}[q \cdot k] = 0, \qquad \text{Var}(q \cdot k) = \sum_{m=1}^{d_k} \text{Var}(q_m k_m) = d_k$$

L'écart-type des scores grandit donc comme $\sqrt{d_k}$. Avec $d_k = 256$, les scores valent typiquement $\pm 16$ : le softmax donne presque 1 à la plus grande valeur et presque 0 aux autres. Il **sature**. Diviser par $\sqrt{d_k}$ ramène la variance à 1, quel que soit $d_k$.

<details>
<summary>Pourquoi Var(q_m k_m) = 1 ?</summary>

$q_m$ et $k_m$ sont indépendantes, de moyenne 0 et de variance 1. Donc $\mathbb{E}[q_m k_m] = \mathbb{E}[q_m]\,\mathbb{E}[k_m] = 0$, et

$$\text{Var}(q_m k_m) = \mathbb{E}[q_m^2 k_m^2] - 0 = \mathbb{E}[q_m^2]\,\mathbb{E}[k_m^2] = 1 \times 1 = 1$$

Les $d_k$ produits $q_m k_m$ sont indépendants entre eux, donc leurs variances s'additionnent : $d_k \times 1 = d_k$. C'est le même calcul que celui qui justifie l'init de He en S3 (une somme de $d$ termes a une variance proportionnelle à $d$).

Mesure de la solution de référence (10 000 tirages) : variance de $q \cdot k$ ≈ 4,0 pour $d_k = 4$, 16,3 pour 16, 65,3 pour 64, 254 pour 256. Après division par $\sqrt{d_k}$ : environ 1 à chaque fois.

</details>

<details>
<summary>Pourquoi un softmax saturé empêche-t-il d'apprendre ?</summary>

Quand une probabilité vaut presque 1 et les autres presque 0, changer un peu les scores ne change presque plus les probabilités : le softmax est « plat » dans cette zone. La dérivée du softmax, qu'on écrira en S7, vaut $p_j(\delta_{ij} - p_i)$. Si $p \approx (1, 0, \dots, 0)$, tous ces termes sont proches de 0 : $1 \times (1 - 1)$, $0 \times (\dots)$. Les gradients s'annulent, et $W_q$, $W_k$ n'apprennent plus.

C'est le même phénomène que la sigmoïde saturée de S2 : $\sigma'(z) = \sigma(z)(1 - \sigma(z))$ tend vers 0 quand $|z|$ est grand.

Le bonus de la séance mesure cette saturation. C'est aussi une piste de problématique du README : « le rôle de $\sqrt{d_k}$ dans la stabilité de l'entraînement ».

</details>

### 3.4 Le masque causal (4 min)

Le mini-GPT apprendra à **prédire le caractère suivant**. Pour prédire le caractère $t + 1$, la position $t$ ne doit voir que les positions $0, \dots, t$. Sinon elle tricherait en lisant la réponse.

On met $-\infty$ dans $S$ partout où $j > i$ (le triangle strictement supérieur), **avant** le softmax :

$$S_{ij} \leftarrow -\infty \text{ si } j > i, \qquad e^{-\infty} = 0 \quad\Rightarrow\quad A_{ij} = 0 \text{ si } j > i$$

$A$ devient triangulaire inférieure, et chaque ligne somme toujours à 1.

```
masque_causal(4)          A (causal)
[[F, T, T, T],            [[1.00, 0,    0,    0   ],
 [F, F, T, T],             [0.40, 0.60, 0,    0   ],
 [F, F, F, T],             [0.08, 0.15, 0.77, 0   ],
 [F, F, F, F]]             [0.65, 0.23, 0.06, 0.05]]
```

<details>
<summary>Pourquoi pas mettre des zéros dans A après le softmax ?</summary>

Si on calcule le softmax sur toute la ligne puis qu'on annule le triangle supérieur, la ligne ne somme plus à 1 : on a jeté une partie de la masse. Il faudrait renormaliser. Mettre $-\infty$ **avant** le softmax fait les deux d'un coup : les cases masquées valent exactement 0, et le softmax renormalise sur les cases restantes.

Pourquoi $-\infty$ et pas un grand nombre négatif comme $-10^9$ ? Les deux marchent ici. Avec `-np.inf`, `exp` donne exactement 0, et le softmax stable de S4 ne pose pas de problème : le maximum de chaque ligne est fini, car la diagonale n'est jamais masquée. La position 0 se voit toujours elle-même : sa ligne vaut $(1, 0, \dots, 0)$.

</details>

<details>
<summary>Pourquoi la première ligne de A vaut-elle toujours (1, 0, ..., 0) ?</summary>

La position 0 n'a le droit de voir qu'elle-même. Sa ligne de $S$ vaut $(s_{00}, -\infty, \dots, -\infty)$, donc après softmax $(1, 0, \dots, 0)$. Conséquence : $y_0 = v_0$. C'est un bon test, et c'est aussi le cas « un seul token » du plan : avec $T = 1$, $Y = V$.

</details>

### 3.5 Le coût en T², et l'invariance par permutation (3 min)

**Coût.** $QK^\top$ demande $T \times T$ produits scalaires de longueur $d_k$, soit environ $T^2 d_k$ multiplications. $AV$ en demande autant. La matrice $A$ occupe $T^2$ cases en mémoire.

$$\text{temps} \approx c \cdot T^2 d_k \quad\Longrightarrow\quad \ln(\text{temps}) \approx 2 \ln T + \text{constante}$$

En échelle log-log, on attend une **droite de pente 2**. C'est la prédiction à écrire dans le journal **avant** de mesurer (tâche 5).

<details>
<summary>Pourquoi une droite de pente 2 en log-log ?</summary>

Si $t = c\,T^2$, alors $\ln t = \ln c + 2 \ln T$. En prenant $x = \ln T$ et $y = \ln t$, c'est l'équation d'une droite $y = 2x + \ln c$. La pente se mesure avec `np.polyfit(np.log(T), np.log(t), 1)[0]`.

Doubler $T$ multiplie donc le temps par $2^2 = 4$. Les projections $XW_q$ coûtent $T d\, d_k$, seulement linéaires en $T$ : pour les petits $T$, elles et le « coût fixe » de Python dominent, et la pente mesurée est plus faible. La pente 2 n'apparaît que pour $T$ assez grand.

</details>

**Invariance par permutation.** Sans masque et sans information de position, permuter les lignes de $X$ permute les lignes de $Y$ de la même façon : $\text{Attention}(PX) = P\,\text{Attention}(X)$ pour toute matrice de permutation $P$. L'attention ne sait donc pas **dans quel ordre** sont les caractères : « chien mord homme » et « homme mord chien » donneraient les mêmes vecteurs, dans un autre ordre. C'est pour ça qu'on ajoutera en S6 un **encodage de position**.

<details>
<summary>Démonstration en une ligne</summary>

Avec $X' = PX$ : $Q' = PQ$, $K' = PK$, $V' = PV$. Donc $Q'K'^\top = P\,QK^\top P^\top$ : on permute les lignes **et** les colonnes de $S$ de la même façon. Le softmax ligne par ligne commute avec cette double permutation (il ne fait que réordonner chaque ligne et l'ordre des lignes), donc $A' = PAP^\top$. Enfin $Y' = A'V' = PAP^\top P V = PAV = PY$, car $P^\top P = I$.

Avec le masque causal, la propriété est **fausse** : le masque dépend de l'ordre (« la position 3 voit 0, 1, 2 »). Le test de permutation se fait donc avec `causal=False`.

</details>

---

## 4. Code (0:40–1:45)

Les tests se lancent depuis `S5/` :

```
cd "U:\TIPE TRANSFORMER\S5"
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m pytest -v
```

### Vue d'ensemble des tâches

| Ordre | Fichier | Contenu | Tests associés | Durée |
| --- | --- | --- | --- | --- |
| 0 | `src/couches.py`, `src/verif_gradient.py`, `src/data.py` | recopier S4 et la tokenisation | les tests recopiés | 5 min |
| 1 | `src/embedding.py` | `Embedding` : forward et backward | `tests/test_embedding.py` | 10 min |
| 2 | `src/attention.py` | `masque_causal`, `attention_produit_scalaire` | 5 premiers tests de `test_attention.py` | 15 min |
| 3 | `src/attention.py` | la classe `Attention` | `test_classe_attention_*`, `test_permutation` | 10 min |
| 4 | `experiences/s5_heatmap.py` | heatmap de $A$ sur « bonjour le monde » | la figure | 10 min |
| 5 | `experiences/s5_chrono.py` | temps selon $T$, CSV, log-log | le CSV et la figure | 15 min |

**Minimum vital** si tout va mal : les tâches 0 à 3. Les figures peuvent se finir à la maison.

### Tâche 0 : recopier S4 et la tokenisation (5 min)

1. Depuis la racine du dépôt :
   ```
   Copy-Item S4\src\couches.py, S4\src\verif_gradient.py S5\src\
   Copy-Item S4\tests\test_couches.py, S4\tests\test_verif_gradient.py S5\tests\
   Copy-Item src\data.py S5\src\
   ```
2. Lancer `pytest` dans `S5/` : les tests recopiés doivent passer **avant** d'écrire une ligne nouvelle.

**Contrôle** : dans IDLE (ou un script lancé depuis `S5/src`), `from data import tokeniser` puis `tokeniser("bonjour le monde")[0]` donne `[1, 8, 7, 4, 8, 10, 9, 0, 5, 3, 0, 6, 8, 7, 2, 3]`.

### Tâche 1 : `Embedding` (10 min)

1. `__init__` : `self.E = rng.normal(0.0, 1.0, size=(n_symboles, d_modele))`.
2. `avant(tokens)` : garder `tokens` en cache, renvoyer `self.E[tokens]`.
3. `arriere(G)` : `self.dE = np.zeros_like(self.E)`, puis `np.add.at(self.dE, self.tokens, G)`. Ne renvoie rien.
4. Les 4 tests de `tests/test_embedding.py`.

**Valeurs de contrôle :**
- `Embedding(11, 8, np.random.default_rng(0)).E[0, :4]` ≈ `[0.1257, -0.1321, 0.6404, 0.1049]` (les mêmes nombres que `Lineaire(2, 4, ...)` en S3 : même graine, même écart-type 1) ;
- avec les tokens de « bonjour le monde » : `X.shape == (16, 8)` et `X[0, :4]` ≈ `[-0.7037, -1.2654, -0.6233, 0.0413]` (c'est `E[1]`, le « b ») ;
- `one_hot(tokens, 11) @ E` est égal à `E[tokens]` ;
- avec `G` rempli de 1 : `dE[:, 0]` = `[2, 1, 1, 2, 1, 1, 1, 2, 3, 1, 1]` ;
- test de gradient : erreur relative ≈ 1e-11.

**Pièges :**
- `dE[tokens] += G` donne `[1, 1, ..., 1]` dans la colonne 0 : les répétitions sont perdues (partie 3.1).
- `arriere` ne renvoie rien : il n'y a pas de gradient par rapport à des entiers. L'embedding est toujours la **première** couche.

<details>
<summary>Comment écrire le test de gradient de l'embedding ?</summary>

Comme pour `Lineaire` en S3, on invente une perte : $L = \sum C \odot X$, où $C$ est une matrice fixe tirée au hasard, de forme `(T, d)`. Son gradient par rapport à $X$ vaut $C$. Donc on appelle `emb.arriere(C)`.

Pour le gradient numérique, `gradient_numerique(f, E0)` attend une fonction de la matrice. On écrit :

```
E0 = emb.E.copy()
def f(E_essai):
    emb.E[...] = E_essai        # on remplace le contenu, pas l'objet
    return float(np.sum(C * emb.avant(tokens)))
g_num = gradient_numerique(f, E0)
emb.E[...] = E0                 # on remet les vrais poids
```

`emb.E[...] = E_essai` copie les valeurs **dans** le tableau existant. C'est l'outil qu'on utilisera en S7 pour vérifier d'un coup tous les paramètres du Transformer.

</details>

### Tâche 2 : le masque et l'attention en fonction (15 min)

1. `masque_causal(T)` : `np.triu(np.ones((T, T), dtype=bool), k=1)`. Tester d'abord dans IDLE avec `T = 4`.
2. `attention_produit_scalaire(Q, K, V, causal=False)` : renvoie le couple `(Y, A)`.
   - `S = Q @ K.T / np.sqrt(d_k)`, avec `d_k = Q.shape[1]` ;
   - si `causal` : `S = np.where(masque_causal(T), -np.inf, S)` ;
   - `A = softmax(S)` (celui de S4, importé de `couches`) ;
   - `Y = A @ V`.
3. Les tests `test_masque_causal`, `test_attention_exemple_a_la_main`, `test_lignes_de_A_somment_a_1`, `test_masque_rend_A_triangulaire` et `test_un_seul_token`.

**Valeurs de contrôle :**
- `masque_causal(3)` = `[[F, T, T], [F, F, T], [F, F, F]]` ;
- $Q = K = I_2$, $V = [[1, 2], [3, 4]]$ : $A$ ≈ `[[0.6698, 0.3302], [0.3302, 0.6698]]` et $Y$ ≈ `[[1.6605, 2.6605], [2.3395, 3.3395]]` ;
- même chose avec `causal=True` : $A$ ≈ `[[1, 0], [0.3302, 0.6698]]` et $Y$ ≈ `[[1, 2], [2.3395, 3.3395]]` ;
- avec un seul token : $A$ = `[[1.]]` et $Y = V$.

**Pièges :**
- `Q @ K` au lieu de `Q @ K.T` : erreur de forme en général. **Mais** si $d_k = T$, aucune erreur et un résultat faux. Les tests utilisent exprès $T \neq d_k$.
- Le masque appliqué **après** le softmax : les lignes ne somment plus à 1, et le test le voit.
- `np.sqrt(T)` au lieu de `np.sqrt(d_k)` : on divise par la mauvaise dimension. Rien ne casse, mais la variance des scores n'est plus 1 (partie 3.3).

### Tâche 3 : la classe `Attention` (10 min)

1. `__init__(d_modele, d_k, rng, causal=True)` : trois matrices tirées avec `rng.normal(0.0, np.sqrt(1.0 / d_modele), size=(d_modele, d_k))`, **dans l'ordre** `Wq`, `Wk`, `Wv`.
2. `avant(X)` : garder `X` en cache, calculer `Q`, `K`, `V`, appeler `attention_produit_scalaire`, garder `self.A` (pour la heatmap et pour S7), renvoyer `Y`.
3. Les tests `test_classe_attention_formes` et `test_permutation`.

**Valeurs de contrôle :**
- `Attention(16, 16, np.random.default_rng(0)).Wq[0, :4]` ≈ `[0.0314, -0.0330, 0.1601, 0.0262]` (les nombres de l'embedding divisés par 4, car $\sqrt{1/16} = 1/4$) ;
- avec $X$ `(5, 16)` : $Y$ est `(5, 16)` et `att.A` est `(5, 5)` ;
- sans masque, permuter les lignes de $X$ permute celles de $Y$ ; avec masque, non.

<details>
<summary>Pourquoi l'écart-type √(1/d) et pas l'init de He √(2/d) ?</summary>

He compense la ReLU, qui annule la moitié des valeurs (d'où le facteur 2). Ici, il n'y a pas de ReLU après $W_q$, $W_k$ et $W_v$. Avec un écart-type $\sqrt{1/d}$ et des lignes de $X$ de variance 1 (l'embedding est tiré avec un écart-type 1), chaque coordonnée de $q$ et de $k$ a une variance d'environ $d \times \frac{1}{d} \times 1 = 1$. C'est exactement l'hypothèse de la partie 3.3 : avec la division par $\sqrt{d_k}$, les scores ont une variance d'environ 1.

</details>

<details>
<summary>Comment écrire le test de permutation ?</summary>

```
att = Attention(16, 8, np.random.default_rng(0), causal=False)
X = np.random.default_rng(2).normal(size=(5, 16))
perm = np.array([3, 0, 4, 1, 2])
assert np.allclose(att.avant(X[perm]), att.avant(X)[perm])
```

`X[perm]` réordonne les lignes de `X` : la ligne 0 de `X[perm]` est la ligne 3 de `X`. On vérifie que la sortie est réordonnée de la même façon. Ajouter la contre-épreuve : avec `causal=True`, `np.allclose` doit donner `False`.

</details>

### Tâche 4 : la heatmap sur « bonjour le monde » (10 min)

1. Compléter `figure_heatmap` dans `experiences/s5_heatmap.py`, puis lancer le script depuis `S5/`.
2. Un **seul** `rng = np.random.default_rng(0)`, utilisé d'abord par `Embedding(11, 16, rng)`, puis par `Attention(16, 16, rng)`.
3. Les caractères en abscisse et en ordonnée (`ax.set_xticks(range(T), list(texte))`).

**Valeurs de contrôle :** $A$ est triangulaire inférieure ; `A[1, :2]` ≈ `[0.4642, 0.5358]` ; la dernière ligne (le « e » final) met son plus grand poids, environ 0,60, sur la position 3 (le « j »).

**À observer, et à écrire dans le journal :** les poids sont tirés au hasard, donc la figure ne montre **aucun sens linguistique**. Elle montre la mécanique : le triangle, des lignes qui somment à 1, la première ligne à $(1, 0, \dots)$. Après l'entraînement de S8, on refera cette figure.

### Tâche 5 : chronométrer l'attention (15 min)

1. **Avant de lancer quoi que ce soit**, chacun écrit dans le journal la pente attendue en log-log, avec une phrase de justification (partie 3.5).
2. Compléter `chronometrer` puis `figure_chrono` dans `experiences/s5_chrono.py` : $T \in \{16, 32, 64, 128, 256, 512, 1024\}$, $d = d_k = 64$, médiane de 7 répétitions avec `time.perf_counter`, un appel « d'échauffement » avant.
3. Écrire le CSV `experiences/s5_chrono.csv` (colonnes `T,temps_ms`), puis la figure en log-log, avec la pente mesurée par `np.polyfit` sur les points $T \geq 256$.

**Valeurs de référence** (poste de développement, à titre indicatif) : 0,05 ms pour $T = 16$ ; 1,1 ms pour 128 ; 2,8 ms pour 256 ; 11 ms pour 512 ; 43 ms pour 1024. Pente sur $T \geq 256$ : **environ 1,97**. Pente sur tous les points : environ 1,77.

<details>
<summary>Pourquoi la pente est-elle plus faible pour les petits T ?</summary>

Pour $T = 16$, la matrice $A$ n'a que 256 cases : le calcul lui-même prend quelques microsecondes. Ce qui domine, c'est le coût fixe de chaque appel NumPy (vérifier les formes, allouer les tableaux, appeler la bibliothèque de calcul). Ce coût ne dépend presque pas de $T$, donc la courbe est plate au début.

Il y a aussi les projections $XW_q$, en $T \times d \times d_k$, donc linéaires en $T$. Le terme en $T^2 d_k$ ne domine que pour $T$ grand devant $d$. C'est pour ça qu'on mesure la pente sur les grands $T$.

On peut aussi voir un saut entre 64 et 128 : la bibliothèque de calcul passe à plusieurs cœurs au-delà d'une certaine taille. C'est un bon exemple de ce que le jury appelle « la confrontation entre le modèle théorique et la mesure ». On note l'écart, on l'explique, on ne le cache pas.

</details>

<details>
<summary>Pourquoi la médiane et pas la moyenne ?</summary>

Une mesure de temps peut être perturbée par un autre programme, le ramasse-miettes de Python, ou une mise à jour de Windows. Ces perturbations ne font qu'**allonger** certaines mesures. La moyenne est tirée vers le haut par une seule mesure aberrante. La médiane ne l'est pas. L'appel d'échauffement, lui, évite de compter le premier appel, souvent plus lent (allocation de la mémoire, chargement en cache).

On reprendra tout ça proprement en S11 avec `banc.py` (graines, répétitions, barres d'erreur).

</details>

---

## 5. Bonus (seulement si tout le reste est vert)

### B1. À quoi sert la division par √dk ? (15 min)

`experiences/s5_racine_dk.py` : pour $d_k \in \{4, 16, 64, 256\}$, on tire $Q$ et $K$ de forme `(32, d_k)` (coordonnées $\mathcal{N}(0, 1)$), puis on calcule la probabilité maximale moyenne des lignes de $A$, avec et sans division par $\sqrt{d_k}$.

**Prédiction à écrire avant** : sans la division, que devient la probabilité maximale moyenne quand $d_k$ grandit ? Et avec ?

<details>
<summary>Ce qu'a donné la solution de référence (à ouvrir après votre mesure)</summary>

$T = 32$, graine 0. L'entropie d'une ligne mesure à quel point l'attention est étalée : $\ln 32 \approx 3{,}47$ si elle est uniforme, 0 si elle est concentrée sur une seule position.

| $d_k$ | max moyen, sans $\sqrt{d_k}$ | entropie, sans | max moyen, avec $\sqrt{d_k}$ | entropie, avec |
| --- | --- | --- | --- | --- |
| 4 | 0,372 | 2,17 | 0,168 | 3,00 |
| 16 | 0,615 | 1,25 | 0,157 | 3,04 |
| 64 | 0,784 | 0,57 | 0,163 | 2,99 |
| 256 | 0,950 | 0,14 | 0,155 | 3,06 |

**Sans la division, le softmax sature de plus en plus** : avec $d_k = 256$, chaque ligne met 95 % de son poids sur une seule position. **Avec la division, le comportement ne dépend plus de $d_k$.** C'est la prédiction de la partie 3.3, vérifiée.

Pour le journal : c'est une mesure à l'initialisation. L'effet sur l'**entraînement** (est-ce que ça apprend moins bien ?) se mesurera après S8. C'est une piste de problématique.

</details>

---

## 6. Explication croisée (1:45–1:55)

Martin explique à voix haute, comme devant le jury, sans regarder le code :

1. Le trajet de « bonjour le monde » : texte, tokens, `E[tokens]`, puis $Q$, $K$, $V$, $S$, le masque, $A$, $Y$. **Chaque forme est donnée.**
2. Pourquoi l'embedding est une couche linéaire, et pourquoi son backward a besoin de `np.add.at`.
3. Pourquoi $\sqrt{d_k}$, en une phrase et un calcul de variance.

Jean pose ensuite deux questions de la partie 9. Ce qui coince va dans la ligne *Bloqué*.

---

## 7. Clôture (1:55–2:00)

1. Remplir `S5/journal.md`. La ligne **Prédiction de pente** doit avoir été remplie **avant** la tâche 5 : on le précise honnêtement si ce n'est pas le cas.
2. Si une tâche est inachevée : laisser un test qui **échoue**, nommé d'après ce qui reste à faire.
3. Commit et push :

```
cd "U:\TIPE TRANSFORMER"
git add S5
git commit -m "S5 : embedding, attention causale, heatmap et chronométrage"
git push origin main
```

---

## 8. Fiche-équation n°5 (à recopier sur une feuille A5)

**Embedding** : $X = E[\text{tokens}] = Y_\text{one-hot}\,E$, $E$ `(|V|, d)`, $X$ `(T, d)`. Backward : $\partial L/\partial E = Y_\text{one-hot}^\top G$, avec `np.add.at`.

**Attention** : $Q = XW_q$, $K = XW_k$, $V = XW_v$ `(T, d_k)` ; $A = \text{softmax}\!\left(\dfrac{QK^\top}{\sqrt{d_k}}\right)$ `(T, T)` ; $Y = AV$ `(T, d_k)`.

**√dk** : $\text{Var}(q \cdot k) = d_k$ ; sans division, le softmax sature.

**Masque causal** : $-\infty$ sur le triangle strictement supérieur, **avant** le softmax. Ligne 0 = $(1, 0, \dots, 0)$.

**Coût** : $O(T^2 d_k)$ en calcul, $T^2$ en mémoire. Pente 2 en log-log.

**Sans position** : $\text{Attention}(PX) = P\,\text{Attention}(X)$.

**Pièges** : `K.T` ; masque avant le softmax ; `np.add.at` ; $\sqrt{d_k}$ et pas $\sqrt{T}$.

**Phrase à retenir** : « chaque position fait une moyenne pondérée des valeurs des positions qu'elle a le droit de voir ».

---

## 9. Questions possibles du jury

1. **Pourquoi diviser par $\sqrt{d_k}$ ?** *Piste : si les coordonnées de $q$ et $k$ sont indépendantes de variance 1, $\text{Var}(q \cdot k) = d_k$. Sans normalisation, le softmax sature et ses gradients s'annulent. Mesure à l'appui (bonus B1).*
2. **Pourquoi le masque causal ?** *Piste : le modèle prédit le caractère suivant ; sans masque, la position $t$ lirait la réponse $t + 1$. On met $-\infty$ avant le softmax pour que les lignes somment encore à 1.*
3. **Quel est le coût de l'attention ?** *Piste : $O(T^2 d_k)$, mesuré avec une pente d'environ 2 en log-log pour $T \geq 256$. Pour les petits $T$, le coût fixe de NumPy domine.*
4. **L'attention connaît-elle l'ordre des mots ?** *Piste : non. Sans masque, elle est équivariante par permutation (démonstration avec $P^\top P = I$). D'où l'encodage de position de S6.*
5. **Qu'est-ce qu'un embedding ?** *Piste : une couche linéaire sans biais appliquée à un one-hot ; on lit la ligne au lieu de faire le produit. Le gradient d'une ligne est la somme des gradients des positions où ce symbole apparaît.*

---

## 10. Plan B (si ça bloque)

- **S4 n'est pas finie** : `softmax` d'abord (5 min, `S4/GUIDE.md`, tâche 1), puis S5 jusqu'à la tâche 3. Le modèle de référence de S4 se finit pendant la semaine : il ne sert qu'en S9, mais **S4 reste bloquante**, on le note dans les alertes du journal.
- **Le softmax donne des `nan` avec le masque** : une ligne entière est masquée. Vérifier `k=1` dans `np.triu` (avec `k=0`, la diagonale est masquée aussi, et la ligne 0 n'a plus aucune case).
- **Les lignes de $A$ ne somment pas à 1** : le masque est appliqué après le softmax, ou le softmax normalise les colonnes (`axis=0`).
- **Le test de permutation échoue** : vérifier qu'il est fait avec `causal=False`.
- **Le chronométrage est trop long** : s'arrêter à $T = 512$, ou réduire à 5 répétitions.
- **Python ne trouve pas un module** : lancer `pytest` et les scripts depuis `S5/`, là où se trouve `pytest.ini`.

---

## 11. Préparer S6

- **S6 (mardi 12 janvier 2027) : multi-head, bloc et modèle complet (forward).** On assemble toutes les briques en un mini-GPT dont la sortie est une distribution sur le vocabulaire. L'attention d'aujourd'hui devient **une tête** parmi $h$.
- **Prédiction à préparer** : quelle doit être la perte d'un modèle **non entraîné** sur un vocabulaire de $|V|$ symboles ? (Indice : le réseau de S4 non entraîné donnait environ $\ln 10$.)
- **Problématique** : chacun commence à noter **3 pistes** hors séance. Elles seront mises en commun en S8 (26 janvier). La MCOT est à saisir sur SCEI **du 14 janvier au 4 février 2027**.
- **Relire la veille (10 min)** : la fiche n°5, la ligne *Première action* du journal de S5, et la partie 3.2 de ce guide.
