# S7 : Rétropropagation du Transformer

**Mardi 19 janvier 2027, 2 h. Pilote : Jean. Copilote : Martin.**

**Objectif** : écrire le backward de chaque nouvelle brique du Transformer (softmax seul, attention, LayerNorm, multi-tête, bloc, modèle) et **vérifier chaque gradient par différences finies**, brique par brique, dans un ordre strict. À la fin, un seul test vérifie **tous** les paramètres d'un micro-modèle.

**S7 est la séance la plus risquée du projet, et elle est bloquante.** Le jalon de la phase 2 commence par « 100 % des gradients vérifiés ». Sans ce jalon, l'entraînement de S8 n'a aucun sens : un gradient faux peut quand même faire baisser la perte un peu, et on ne s'en apercevrait jamais. **En cas de retard, rattrapage obligatoire avant S8** (le week-end du 23 janvier).

**Livrables** : les méthodes `arriere` et `gradients` de toutes les briques, `tests/test_backward_briques.py` et **`tests/test_gradients_transformer.py`** verts (tests vraiment écrits), `journal.md` rempli, commit « S7 » poussé.

Comme dans les séances précédentes, ce guide ne donne pas le code. Il donne l'ordre, les dimensions, les dérivations et des **valeurs de contrôle**, toutes obtenues avec une solution de référence.

**La règle de la séance : une brique n'est commencée que si la précédente est validée.** Si le test de gradient du softmax ne passe pas, on n'écrit pas une ligne de l'attention. C'est la seule façon de savoir où est l'erreur.

<details>
<summary>Pourquoi le backward du Transformer est-il plus difficile que celui du MLP ?</summary>

Dans le MLP, chaque brique avait **une** entrée et **une** sortie, et le gradient remontait en ligne droite. Ici, trois choses changent :

1. **Le softmax n'est plus suivi de l'entropie croisée.** En S4, on avait fusionné les deux pour obtenir $(P - Y)/n$. Dans l'attention, le softmax est au milieu du calcul : il faut sa vraie dérivée, la jacobienne.
2. **Une entrée sert plusieurs fois.** $X$ sert à calculer $Q$, $K$ **et** $V$. Le gradient de $X$ est donc une **somme** de trois contributions. Pareil pour les connexions résiduelles.
3. **LayerNorm** : chaque sortie dépend de **toute** la ligne d'entrée (par la moyenne et la variance). Sa dérivée a trois termes.

Le reste, c'est la règle de S3, appliquée sans relâche : « le gradient d'un produit, c'est l'autre facteur transposé, placé pour que les dimensions collent ».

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
8. [Fiche-équation n°7](#8-fiche-équation-n7-à-recopier-sur-une-feuille-a5)
9. [Questions possibles du jury](#9-questions-possibles-du-jury)
10. [Plan B](#10-plan-b-si-ça-bloque)
11. [Préparer S8](#11-préparer-s8)

## Déroulé minuté

| Créneau | Contenu | Qui |
| --- | --- | --- |
| 0:00–0:10 | Rappel actif sur S6 : redessiner le bloc de mémoire (partie 1) | Chacun seul, sans notes |
| 0:10–0:15 | Relance : `pytest` dans `S6/` puis `S7/` (partie 2) | Jean |
| 0:15–0:40 | Théorie au tableau : les 4 backward (partie 3) | Les deux |
| 0:40–1:45 | Code, tâches 0 à 4, **dans l'ordre strict** (partie 4) | Jean au clavier, Martin vérifie les dimensions |
| 1:45–1:55 | Explication croisée (partie 6) | Martin |
| 1:55–2:00 | Journal, commit, push (partie 7) | Jean |

Si S6 n'est pas finie : le forward (`MultiTete`, `LayerNorm`, `Bloc`, `MiniGPT`) passe d'abord, sans lui rien ne peut être vérifié. Ici, on ne coupe **rien** du minimum : on repousse le bonus, puis on prévoit le rattrapage.

---

## 0. Avant la séance

### 0.1 Récupérer les fichiers

```
cd "U:\TIPE TRANSFORMER"
git pull
```

On obtient :

```
S7/
├── GUIDE.md                       ← ce guide
├── journal.md
├── pytest.ini
├── src/
│   ├── verif_gradient_ajouts.py   ← gradient_numerique_en_place, à coller dans verif_gradient.py
│   ├── couches_ajouts.py          ← softmax_arriere, LayerNorm.arriere, gradients()
│   ├── attention_ajouts.py        ← Attention.arriere, MultiTete.arriere
│   └── transformer_ajouts.py      ← Bloc.arriere, MiniGPT.arriere
├── tests/
│   ├── test_backward_briques.py   ← une brique, un test de gradient
│   └── test_gradients_transformer.py  ← TOUS les paramètres du micro-modèle
└── experiences/
    └── s7_tableau_gradients.py    ← bonus : le tableau des erreurs relatives
```

Comme en S6, les `*_ajouts.py` contiennent seulement les nouveautés. On les intègre aux fichiers recopiés de S6 (tâche 0). Cette fois, ce sont surtout des **méthodes** à ajouter dans des classes existantes : on les colle à l'intérieur de la bonne classe, avec la bonne indentation.

### 0.2 Faire le point sur S6

Les 4 tests du modèle de S6 doivent être verts **et** écrits : formes, perte initiale, causalité, nombre de paramètres.

```
cd "U:\TIPE TRANSFORMER"
Select-String -Path S6\src\*.py, S6\tests\*.py -Pattern "^\s+pass$"
```

### 0.3 Revoir trois formules (la veille, 10 min)

1. Le backward de `Lineaire` (S3) : $dW = X^\top G$, $db = \sum_\text{lignes} G$, $dX = GW^\top$.
2. Le backward de l'embedding (S5) : `np.add.at`.
3. La jacobienne du softmax, vue dans le menu « Pourquoi fusionner » de S4 : $\partial p_j / \partial z_i = p_j(\delta_{ij} - p_i)$.

---

## 1. Rappel actif (0:00–0:10, seul, sans notes)

Chacun **redessine de mémoire le bloc pre-norm** (le plan le demande), avec la forme de chaque flèche, puis répond :

1. Les deux lignes du bloc pre-norm. Où sont les connexions résiduelles ?
2. La formule de LayerNorm sur une ligne. Que valent $\gamma$ et $\beta$ au départ ?
3. Pourquoi la perte initiale vaut-elle environ $\ln|V|$ ? Quel détail d'initialisation y contribue ?
4. Comment vérifie-t-on que le modèle est causal ?

<details>
<summary>Réponses (à ouvrir seulement après avoir écrit)</summary>

1. $X_1 = X + \text{MHA}(\text{LN}_1(X))$ et $X_2 = X_1 + \text{MLP}(\text{LN}_2(X_1))$. Les « $X +$ » et « $X_1 +$ » sont les connexions résiduelles.
2. $\hat{x} = (x - \mu)/\sqrt{\sigma^2 + \varepsilon}$, puis $y = \gamma \hat{x} + \beta$. Au départ $\gamma = 1$, $\beta = 0$.
3. Un modèle qui ne sait rien répond $1/|V|$ partout, et $-\ln(1/|V|) = \ln|V|$. La tête de sortie est initialisée avec un écart-type de 0,02 : les logits sont presque nuls, le softmax presque uniforme.
4. On change le token $t$ : les sorties des positions $< t$ ne changent **exactement** pas.

</details>

---

## 2. Relance (0:10–0:15)

```
cd "U:\TIPE TRANSFORMER\S6"
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m pytest -v
cd "U:\TIPE TRANSFORMER\S7"
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m pytest -v
```

---

## 3. Théorie (0:15–0:40, au tableau)

On note toujours $G$ le gradient qui **arrive** d'en haut (le gradient de la perte par rapport à la sortie de la brique). Chaque `arriere(G)` renvoie le gradient par rapport à l'entrée, et range les gradients des poids dans des attributs `d...`.

### 3.1 Le backward du softmax seul (7 min)

Pour **une ligne** : $s = \text{softmax}(z)$, et $g = \partial L / \partial s$ arrive d'en haut. On cherche $\partial L / \partial z$.

**La jacobienne** (déjà vue en S4) : $\dfrac{\partial s_j}{\partial z_i} = s_j(\delta_{ij} - s_i)$.

**La règle de la chaîne** : $z_i$ influence **toutes** les sorties $s_j$, donc on somme sur $j$ :

$$\frac{\partial L}{\partial z_i} = \sum_j g_j \frac{\partial s_j}{\partial z_i} = \sum_j g_j\, s_j (\delta_{ij} - s_i) = s_i g_i - s_i \sum_j g_j s_j = s_i \Big(g_i - \sum_j g_j s_j\Big)$$

Sur une matrice, ligne par ligne :

$$\boxed{dZ = S \odot \Big(G - \textstyle\sum_\text{ligne}(G \odot S)\Big)}$$

En NumPy : `S * (G - np.sum(G * S, axis=1, keepdims=True))`. Toutes les formes valent `(T, T)`, sauf la somme, `(T, 1)`.

<details>
<summary>D'où vient la jacobienne s_j(δ_ij − s_i) ? (rappel de S4)</summary>

On part de $\ln s_j = z_j - \ln \sum_m e^{z_m}$. En dérivant par rapport à $z_i$ :

$$\frac{1}{s_j}\frac{\partial s_j}{\partial z_i} = \delta_{ij} - \frac{e^{z_i}}{\sum_m e^{z_m}} = \delta_{ij} - s_i \qquad\Longrightarrow\qquad \frac{\partial s_j}{\partial z_i} = s_j(\delta_{ij} - s_i)$$

C'est la même astuce du logarithme qu'en S4. La différence : en S4, on multipliait ensuite par le gradient très particulier de l'entropie croisée ($g_j = -y_j/s_j$), et tout se simplifiait en $s - y$. Ici, $g$ est quelconque.

</details>

<details>
<summary>Vérification : on retrouve (P − Y) de S4</summary>

Avec l'entropie croisée, $L = -\sum_j y_j \ln s_j$, donc $g_j = -y_j / s_j$. Alors $\sum_j g_j s_j = -\sum_j y_j = -1$, et

$$s_i\Big(g_i - \sum_j g_j s_j\Big) = s_i\Big(-\frac{y_i}{s_i} + 1\Big) = s_i - y_i$$

On retrouve $p - y$. La formule générale contient bien le cas particulier de S4.

</details>

<details>
<summary>Exemple à la main, et deux propriétés à tester</summary>

$s = (0{,}5 ;\ 0{,}5)$, $g = (1 ;\ 0)$. $\sum_j g_j s_j = 0{,}5$. Donc $dz = (0{,}5 \times (1 - 0{,}5) ;\ 0{,}5 \times (0 - 0{,}5)) = (0{,}25 ;\ -0{,}25)$.

Deux propriétés :

1. **Chaque ligne de $dZ$ somme à 0.** En effet $\sum_i s_i g_i - \sum_i s_i \sum_j g_j s_j = \sum_i s_i g_i - 1 \times \sum_j g_j s_j = 0$. C'est logique : ajouter une constante à toute une ligne de $z$ ne change pas le softmax, donc la perte ne bouge pas dans cette direction.
2. **Si $g$ est constant sur une ligne, $dZ = 0$** sur cette ligne (même raison).

</details>

**Les positions masquées.** Elles ont $S_{ij} = 0$ exactement, donc $dZ_{ij} = 0 \times (\dots) = 0$. **Aucun traitement spécial** n'est nécessaire dans le backward : le masque se propage tout seul.

### 3.2 Le backward de l'attention (8 min)

Le forward, rappelé avec les formes ($X$ `(T, d)`, $W$ `(d, d_k)`) :

$$Q = XW_q,\ K = XW_k,\ V = XW_v \quad (T, d_k); \qquad S = \frac{QK^\top}{\sqrt{d_k}} \quad (T,T); \qquad A = \text{softmax}(S); \qquad Y = AV \quad (T, d_k)$$

On remonte à partir de $dY$ `(T, d_k)`. **Chaque produit se dérive comme `Lineaire` en S3.**

| Étape | Formule | Forme | D'où ça vient |
| --- | --- | --- | --- |
| 1 | $dA = dY\, V^\top$ | `(T, T)` | $Y = AV$, gradient par rapport au facteur de gauche |
| 2 | $dV = A^\top dY$ | `(T, d_k)` | $Y = AV$, gradient par rapport au facteur de droite |
| 3 | $dS = \text{softmax\_arriere}(A, dA)$ | `(T, T)` | partie 3.1 |
| 4 | $dQ = dS\, K / \sqrt{d_k}$ | `(T, d_k)` | $S = QK^\top / \sqrt{d_k}$ |
| 5 | $dK = dS^\top Q / \sqrt{d_k}$ | `(T, d_k)` | idem, pour le facteur $K^\top$ |
| 6 | $dW_q = X^\top dQ$, $dW_k = X^\top dK$, $dW_v = X^\top dV$ | `(d, d_k)` | trois `Lineaire` sans biais |
| 7 | $dX = dQ\, W_q^\top + dK\, W_k^\top + dV\, W_v^\top$ | `(T, d)` | $X$ sert **trois fois** : on additionne |

<details>
<summary>Comment retrouver dA = dY Vᵀ et dV = Aᵀ dY sans les apprendre ?</summary>

C'est exactement la couche linéaire de S3, $Z = XW$, avec $dW = X^\top G$ et $dX = GW^\top$. Ici, $Y = AV$ :

- $A$ joue le rôle de $X$ (facteur de gauche) : $dA = dY\,V^\top$, comme $dX = GW^\top$ ;
- $V$ joue le rôle de $W$ (facteur de droite) : $dV = A^\top dY$, comme $dW = X^\top G$.

Et on vérifie **toujours** par les formes : $dA$ doit avoir la forme de $A$, `(T, T)`. Le seul produit qui donne `(T, T)` à partir de $dY$ `(T, d_k)` et $V$ `(T, d_k)` est $dY\,V^\top$ : `(T, d_k) × (d_k, T)`.

</details>

<details>
<summary>D'où vient le transposé dans dK = dSᵀ Q / √dk ?</summary>

Écrivons $S = Q\,K^\top / \sqrt{d_k}$, et posons $B = K^\top$, de forme `(d_k, T)`. Par la règle de S3, le gradient par rapport au facteur de droite est $dB = Q^\top dS / \sqrt{d_k}$, de forme `(d_k, T)`. Or $K = B^\top$, donc $dK = dB^\top = dS^\top Q / \sqrt{d_k}$, de forme `(T, d_k)`.

Avec les indices : $S_{ij} = \sum_m Q_{im} K_{jm} / \sqrt{d_k}$. $K_{jm}$ apparaît dans toute la **colonne** $j$ de $S$ : $\partial L / \partial K_{jm} = \sum_i dS_{ij}\, Q_{im} / \sqrt{d_k} = (dS^\top Q)_{jm} / \sqrt{d_k}$. La somme porte sur $i$, l'indice de **ligne** de $dS$ : d'où le transposé.

Piège : $dK = dS\,Q/\sqrt{d_k}$ (sans transposé) a la bonne forme, `(T, d_k)`. Rien ne casse. Seul le test de gradient le voit (erreur relative ≈ 0,57 dans le test de référence).

</details>

<details>
<summary>Pourquoi additionne-t-on trois termes pour dX ?</summary>

$X$ est utilisé trois fois : pour $Q$, pour $K$ et pour $V$. Si on modifie un peu $X$, les trois changent, et la perte change par les trois chemins à la fois. La règle de la chaîne dit alors : **le gradient est la somme des gradients des trois chemins**. C'est la même règle que pour l'embedding (un symbole utilisé à plusieurs positions) et que pour les connexions résiduelles (partie 3.4).

Oublier un des trois termes donne une erreur relative de l'ordre de 0,5 sur $dX$.

</details>

<details>
<summary>Où est le √dk dans le backward, et que se passe-t-il si on l'oublie ?</summary>

Dans le forward, $S = QK^\top / \sqrt{d_k}$ : c'est un produit **multiplié par une constante**. Dans le backward, la constante reste : $dQ = dS\,K / \sqrt{d_k}$ et $dK = dS^\top Q / \sqrt{d_k}$.

Si on l'oublie, le gradient est $\sqrt{d_k}$ fois trop grand. Avec $d_k = 4$ (le test de référence), il est 2 fois trop grand, et l'erreur relative vaut $\dfrac{|2 - 1|}{2 + 1} = \dfrac{1}{3}$ **exactement**. Même raisonnement que le 0,6 de S4 (oubli de diviser par $n = 4$).

</details>

### 3.3 Le backward de LayerNorm (7 min, la dérivation la plus délicate)

Sur une ligne $x$ de dimension $d$ : $\hat{x} = (x - \mu)/\sigma$ avec $\sigma = \sqrt{\text{Var}(x) + \varepsilon}$, puis $y = \gamma \odot \hat{x} + \beta$.

**Les paramètres (facile)** : $\gamma$ et $\beta$ servent à **toutes** les lignes, donc on somme sur les lignes, comme le biais de `Lineaire` :

$$d\gamma = \sum_\text{lignes} G \odot \hat{X} \quad (d,), \qquad d\beta = \sum_\text{lignes} G \quad (d,)$$

**L'entrée (délicat)** : on note $d\hat{x} = g \odot \gamma$ (le gradient qui arrive sur $\hat{x}$). Alors, pour chaque ligne :

$$\boxed{dx = \frac{1}{\sigma}\Big(d\hat{x} - \text{moy}(d\hat{x}) - \hat{x}\ \text{moy}(d\hat{x} \odot \hat{x})\Big)}$$

où « moy » est la moyenne sur la ligne (forme `(T, 1)` avec `keepdims=True`).

<details>
<summary>La dérivation complète, étape par étape (à faire au tableau si le temps le permet)</summary>

On travaille sur une ligne, et on note $\langle u \rangle = \frac{1}{d}\sum_j u_j$ la moyenne.

**Étape 1 : les dérivées de $\mu$ et $\sigma$.** $\mu = \langle x \rangle$, donc $\partial \mu / \partial x_i = 1/d$. Et $\sigma^2 = \langle (x - \mu)^2 \rangle + \varepsilon$. En dérivant :

$$\frac{\partial \sigma^2}{\partial x_i} = \frac{2}{d}\sum_j (x_j - \mu)\Big(\delta_{ij} - \frac{1}{d}\Big) = \frac{2}{d}(x_i - \mu) - \frac{2}{d^2}\underbrace{\sum_j (x_j - \mu)}_{= 0} = \frac{2}{d}(x_i - \mu)$$

donc $\dfrac{\partial \sigma}{\partial x_i} = \dfrac{1}{2\sigma}\dfrac{\partial \sigma^2}{\partial x_i} = \dfrac{x_i - \mu}{d\,\sigma} = \dfrac{\hat{x}_i}{d}$.

**Étape 2 : la dérivée de $\hat{x}_j = (x_j - \mu)/\sigma$.** Par la formule du quotient :

$$\frac{\partial \hat{x}_j}{\partial x_i} = \frac{1}{\sigma}\Big(\delta_{ij} - \frac{1}{d}\Big) - \frac{x_j - \mu}{\sigma^2}\cdot\frac{\hat{x}_i}{d} = \frac{1}{\sigma}\Big(\delta_{ij} - \frac{1}{d} - \frac{\hat{x}_j \hat{x}_i}{d}\Big)$$

**Étape 3 : la règle de la chaîne.** $x_i$ influence tous les $\hat{x}_j$ de sa ligne :

$$\frac{\partial L}{\partial x_i} = \sum_j d\hat{x}_j \frac{\partial \hat{x}_j}{\partial x_i} = \frac{1}{\sigma}\Big(d\hat{x}_i - \frac{1}{d}\sum_j d\hat{x}_j - \hat{x}_i \cdot \frac{1}{d}\sum_j d\hat{x}_j\,\hat{x}_j\Big)$$

C'est la formule encadrée : les trois termes viennent du $\delta_{ij}$, du $-1/d$ (la moyenne) et du $-\hat{x}_j\hat{x}_i/d$ (la variance).

</details>

<details>
<summary>Comment s'en souvenir : à quoi correspond chaque terme ?</summary>

- $d\hat{x}$ : si $\mu$ et $\sigma$ étaient des constantes, on aurait juste $dx = d\hat{x}/\sigma$. C'est le gradient « naïf ».
- $-\text{moy}(d\hat{x})$ : changer toute la ligne d'une même quantité ne change pas $\hat{x}$ (la moyenne la retire). Le gradient ne doit donc pas avoir de composante « constante » : on retire sa moyenne.
- $-\hat{x}\,\text{moy}(d\hat{x} \odot \hat{x})$ : multiplier la ligne centrée par un facteur ne change pas $\hat{x}$ (la division par $\sigma$ le retire). On retire donc la composante du gradient dans la direction de $\hat{x}$.

Conséquence testable : **chaque ligne de $dx$ somme à 0** (à $10^{-15}$ près).

Le gradient naïf $G \odot \gamma / \sigma$ donne une erreur relative d'environ 0,46 dans le test de référence. Oublier seulement le terme en $\hat{x}$ : 0,45. Oublier seulement la moyenne : 0,15. Oublier $\gamma$ : 0,72.

</details>

| Objet | Forme |
| --- | --- |
| $G$, $\hat{X}$, $d\hat{X}$, $dX$ | `(T, d)` |
| $\sigma$, les moyennes sur la ligne | `(T, 1)` |
| $d\gamma$, $d\beta$ | `(d,)` : somme sur les lignes, `axis=0` |

### 3.4 Les additions : résiduels, multi-tête, embeddings (3 min)

**Règle unique : quand une variable sert plusieurs fois, son gradient est la somme des gradients de chaque usage.** Et à une addition $Z = A + B$, le gradient $G$ est **recopié** vers $A$ et vers $B$.

- **Connexion résiduelle** : $X_2 = X_1 + f(X_1)$, donc $dX_1 = G + f\text{.arriere}(G)$. Le premier terme est le chemin direct.
- **Bloc complet**, dans l'ordre inverse du forward :
  1. $dX_1 = G + \text{LN}_2\text{.arriere}(\text{lin}_1\text{.arriere}(\text{relu.arriere}(\text{lin}_2\text{.arriere}(G))))$
  2. $dX = dX_1 + \text{LN}_1\text{.arriere}(\text{MHA.arriere}(dX_1))$
- **Multi-tête** : $dW_o = Y_c^\top G$, $dY_c = G\,W_o^\top$, puis on **découpe** $dY_c$ en $h$ blocs de $d_k$ colonnes, chacun va à sa tête, et $dX = \sum_i \text{tête}_i\text{.arriere}(dY_c[:, \text{bloc } i])$ ($X$ sert à toutes les têtes).
- **Embeddings** : $X = E[\text{tokens}] + P[0..T-1]$, donc le même $G$ va à `emb_tok.arriere` **et** à `emb_pos.arriere` (qui font chacun leur `np.add.at`).

<details>
<summary>Pourquoi la concaténation devient-elle un découpage ?</summary>

Dans le forward, $Y_c = [Y_0 \,|\, Y_1 \,|\, \dots]$ : les colonnes $0$ à $d_k - 1$ viennent de la tête 0, les colonnes $d_k$ à $2d_k - 1$ de la tête 1, etc. Chaque colonne de $Y_c$ ne dépend que d'**une** tête. Le gradient de la colonne $c$ de $Y_c$ va donc **uniquement** à la tête qui l'a produite : on découpe $dY_c$ avec `dYc[:, i * d_k:(i + 1) * d_k]`.

L'opération inverse de « concaténer » est « découper », comme l'inverse de « recopier dans deux branches » est « additionner ».

</details>

<details>
<summary>Le chemin complet du gradient dans le modèle</summary>

```
perte ──(P − Y)/T──► tête ──► LN_f ──► bloc L ──► ... ──► bloc 1 ──┬──► emb_tok (np.add.at)
                                                                    └──► emb_pos (np.add.at)
```

`MiniGPT.arriere()` ne reçoit rien : comme en S4, il part de `fonction_perte.arriere()`, qui renvoie $(P - Y)/T$ de forme `(T, |V|)`. Il ne renvoie rien non plus : la première couche est un embedding.

</details>

---

## 4. Code (0:40–1:45)

**Ordre strict.** Chaque tâche se termine par un test de gradient vert. Sinon, on ne passe pas à la suivante.

### Vue d'ensemble des tâches

| Ordre | Fichier | Contenu | Test qui la valide | Durée |
| --- | --- | --- | --- | --- |
| 0 | `src/` | recopier S6, intégrer les `*_ajouts.py` | les tests de S6 | 5 min |
| 1 | `src/couches.py` | `softmax_arriere` | `test_softmax_arriere_*` | 10 min |
| 2 | `src/attention.py` | `Attention.arriere`, `gradients` | `test_gradient_attention` | 20 min |
| 3 | `src/couches.py` | `LayerNorm.arriere`, `gradients` | `test_gradient_layernorm` | 15 min |
| 4 | `attention.py`, `transformer.py` | `MultiTete`, `Bloc`, `MiniGPT` | `test_gradients_transformer.py` | 15 min |

### Tâche 0 : recopier S6 (5 min)

1. Depuis la racine du dépôt :
   ```
   Copy-Item S6\src\*.py S7\src\ -Exclude *_ajouts.py
   Copy-Item S6\tests\*.py S7\tests\
   ```
   Attention : `S7/tests/` contient déjà deux fichiers. La commande ci-dessus ne les écrase pas, car leurs noms n'existent pas dans `S6/tests/`.
2. Intégrer `verif_gradient_ajouts.py` dans `verif_gradient.py` (une fonction à coller à la fin), et les méthodes des trois autres `*_ajouts.py` **à l'intérieur** des classes concernées. Supprimer les `*_ajouts.py`.
3. `pytest` : tous les tests de S6 passent.
4. Écrire `gradient_numerique_en_place` (5 lignes, docstring fourni) et son test.

<details>
<summary>Pourquoi une nouvelle fonction gradient_numerique_en_place ?</summary>

`gradient_numerique(f, w)` de S3 attend une fonction **de la matrice** : elle crée des copies `w_plus`, `w_moins` et appelle `f(w_plus)`. Mais `modele.perte(tokens, cibles)` ne prend pas les poids en argument : elle lit les tableaux **rangés dans le modèle**.

`gradient_numerique_en_place(f, p)` fait le pont : elle écrit chaque valeur d'essai **dans** le tableau `p` (`p[...] = valeur`), appelle `f()` sans argument, puis remet les vraies valeurs. C'est exactement ce qu'on faisait à la main pour l'embedding en S5. Avec elle, une seule boucle vérifiera les 21 tableaux du micro-modèle.

</details>

### Tâche 1 : `softmax_arriere` (10 min)

1. Une ligne de code : la formule encadrée de la partie 3.1.
2. Les tests `test_softmax_arriere_exemple`, `test_softmax_arriere_lignes_somment_a_0` et `test_gradient_softmax`.

**Valeurs de contrôle :**
- $S = [[0{,}5 ;\ 0{,}5]]$, $G = [[1 ;\ 0]]$ → `[[0.25, -0.25]]` ;
- `rng = np.random.default_rng(0)`, `Z = rng.normal(size=(3, 4))`, `C = rng.normal(size=(3, 4))`, `S = softmax(Z)` : `softmax_arriere(S, C)[0]` ≈ `[-0.2550, 0.1708, -0.0186, 0.1028]` ; lignes de somme 0 ;
- test de gradient de $L = \sum C \odot \text{softmax}(Z)$ : erreur relative ≈ 3e-11 ;
- avec un masque (des zéros dans $S$), les cases masquées de $dZ$ valent exactement 0.

**Pièges :**
- `axis=0` dans la somme.
- `np.sum(G * S)` sans `axis` : une seule somme pour toute la matrice.
- `G @ S` au lieu de `G * S` : produit matriciel au lieu du produit terme à terme. Avec des matrices carrées `(T, T)`, aucune erreur de forme.

### Tâche 2 : le backward de l'attention (20 min)

1. Martin lit à voix haute les 7 lignes du tableau de la partie 3.2 ; Jean les écrit **une par une** dans `Attention.arriere`, avec la forme en commentaire.
2. `gradients()` : `{"Wq": self.dWq, "Wk": self.dWk, "Wv": self.dWv}`.
3. `test_gradient_attention` : $L = \sum C \odot \text{att.avant}(X)$, gradient de $W_q$, $W_k$, $W_v$ **et** de $X$, avec et sans masque.

**Valeurs de contrôle** (`rng = np.random.default_rng(0)`, `att = Attention(6, 4, rng)`, `X = rng.normal(size=(5, 6))`, `C = rng.normal(size=(5, 4))`, dans cet ordre) :
- `att.dWv[0, :3]` ≈ `[-1.2725, 0.1447, -2.1219]` ; `att.dWq[0, :3]` ≈ `[0.2041, 0.0666, -0.1087]` ;
- `dX[0, :3]` ≈ `[-0.0639, 0.3070, 0.2197]` ;
- erreurs relatives : environ 4e-11 pour chaque matrice et pour $X$.

**Diagnostic d'après l'erreur relative** (sur ce test) :

| Erreur | Cause probable |
| --- | --- |
| 1/3 exactement, sur $W_q$ et $W_k$ | $\sqrt{d_k}$ oublié dans $dQ$ et $dK$ (partie 3.2) |
| ≈ 0,57 sur $W_k$ | $dK = dS\,Q$ sans transposé |
| ≈ 0,90 sur $W_q$ | `softmax_arriere` oublié ($dS = dA$) |
| ≈ 0,48 sur $X$ | un des trois termes de $dX$ oublié |
| juste sur $W_v$, faux sur $W_q$ et $W_k$ | l'erreur est entre $dA$ et $dQ$ : regarder $dS$ |

### Tâche 3 : le backward de LayerNorm (15 min)

1. `dgamma`, `dbeta` (somme sur `axis=0`), puis `dXc = G * self.gamma`, puis la formule encadrée de la partie 3.3. Toutes les moyennes sur `axis=1` avec `keepdims=True`.
2. `gradients()` : `{"gamma": self.dgamma, "beta": self.dbeta}`.
3. `test_gradient_layernorm` : $X$, $\gamma$ et $\beta$. Avec des $\gamma$ et $\beta$ **aléatoires** (sinon, avec $\gamma = 1$, on ne verrait pas l'oubli de $\gamma$).

**Valeurs de contrôle** (`rng = np.random.default_rng(0)`, `ln = LayerNorm(5)`, `ln.gamma[...] = rng.normal(size=5)`, `ln.beta[...] = rng.normal(size=5)`, `X = rng.normal(size=(4, 5))`, `C = rng.normal(size=(4, 5))`) :
- `dX[0, :3]` ≈ `[-0.1071, 0.0270, 0.0470]` ; `dgamma[:3]` ≈ `[-0.1331, 1.1511, -4.0311]` ; `dbeta[:3]` ≈ `[-2.2272, 2.1089, 3.0173]` ;
- chaque ligne de `dX` somme à 0 ;
- erreurs relatives ≈ 4e-11 ($X$), 4e-12 ($\gamma$), 7e-12 ($\beta$).

**Diagnostic :** 0,46 = gradient naïf ; 0,45 = terme en $\hat{x}$ oublié ; 0,15 = moyenne oubliée ; 0,72 = $\gamma$ oublié (menu de la partie 3.3).

### Tâche 4 : multi-tête, bloc, modèle, et TOUS les gradients (15 min)

1. `MultiTete.arriere(G)` et `gradients()` (partie 3.4 : $dW_o$, découpage, somme des $dX$).
2. `Bloc.arriere(G)` : les deux lignes de la partie 3.4. `gradients()` sur le modèle de `parametres()` de S6.
3. `MiniGPT.arriere()` : le chemin du menu « chemin complet ». Ajouter `gradients()` à `Embedding` (`{"E": self.dE}`) et à `Lineaire` (`{"W": self.dW, "b": self.db}`).
4. **`test_gradients_transformer.py`** : le micro-modèle du plan, tous les paramètres.

**Valeurs de contrôle :**
- `MultiTete(8, 2, rng)` (même protocole que la tâche 2, $X$ `(4, 8)`, $C$ `(4, 8)`) : `dX[0, :3]` ≈ `[-1.6580, -0.6568, 0.5173]`, `dWo[0, :3]` ≈ `[-0.1101, -0.0794, 0.9085]`, erreurs ≈ 2e-11 ;
- `Bloc(8, 2, rng)` (même protocole) : `dX[0, :3]` ≈ `[-0.4735, -0.7139, -0.8942]` ; plus grande erreur sur ses 15 tableaux ≈ 1e-10 ; **0,39** si on oublie le `G +` de la deuxième connexion résiduelle ;
- **micro-modèle** `MiniGPT(5, d_modele=8, h=2, L=1, T_max=4, graine=0)`, `r = np.random.default_rng(1)`, `tok = r.integers(0, 5, size=4)` → `[2, 2, 3, 4]`, `cib = r.integers(0, 5, size=4)` → `[0, 0, 4, 4]` :
  - perte ≈ 1,6155 ; 973 paramètres en 21 tableaux ;
  - `gradients()["tete.W"][0, :3]` ≈ `[0.2479, -0.1037, -0.1099]` ;
  - `gradients()["emb_tok.E"][:, 0]` ≈ `[0, 0, 0.0062, 0.0036, 0.0041]` (les symboles 0 et 1 n'apparaissent pas dans l'entrée : gradient nul) ;
  - **plus grande erreur relative sur les 21 tableaux ≈ 2e-9**, très en dessous du seuil de 1e-5 ;
  - la vérification complète prend environ 0,3 s.

<details>
<summary>Pourquoi les erreurs du modèle complet (1e-9) sont-elles plus grandes que celles des briques (1e-11) ?</summary>

Deux raisons, aucune n'est inquiétante.

1. La tête est initialisée avec un écart-type de 0,02 : les gradients qui remontent dans le réseau sont **petits**. Or l'erreur des différences finies (arrondis en $10^{-16}/\varepsilon$, voir le visuel « Différences finies » de S2) est à peu près fixe : rapportée à un petit gradient, elle pèse plus.
2. Le calcul traverse beaucoup plus d'opérations, et les arrondis s'accumulent.

Le seuil du plan est $10^{-5}$. Une vraie erreur de backward donne au moins $10^{-2}$, en général entre 0,1 et 1. Il y a 4 ordres de grandeur de marge.

</details>

<details>
<summary>Pourquoi un micro-modèle et du float64 ?</summary>

La vérification par différences finies appelle la perte 2 fois **par coefficient**. Le modèle de S8 a 31 570 coefficients : 63 000 forwards, plusieurs minutes. Le micro-modèle en a 973 : 0,3 s. Et une erreur de backward ne dépend pas de la taille : si la formule est fausse pour $d = 8$, elle l'est pour $d = 32$.

Le float64 (le type par défaut de NumPy) a 16 chiffres significatifs. En float32 (7 chiffres), l'erreur d'arrondi des différences finies serait de l'ordre de $10^{-7}/10^{-5} = 10^{-2}$, aussi grande qu'une vraie erreur : le test ne voudrait plus rien dire.

</details>

<details>
<summary>Un test échoue sur un seul tableau : comment chercher ?</summary>

Le test affiche le nom du tableau fautif. Le nom dit où chercher :

- `emb_tok.E` ou `emb_pos.E` seuls faux : le `G` passé aux embeddings (oubli d'un des deux, ou `+=` au lieu de `np.add.at`) ;
- tous les `bloc0.*` faux, `ln_f` et `tete` justes : le problème est à l'entrée du bloc, donc dans `ln_f.arriere` ;
- `bloc0.ln1.*` et `bloc0.mha.*` faux, mais `bloc0.ln2.*`, `lin1`, `lin2` justes : la première connexion résiduelle (le `dX1` passé à la MHA) ;
- une seule tête fausse : le découpage de $dY_c$.

On reprend alors le test **de la brique** concernée dans `test_backward_briques.py`.

</details>

---

## 5. Bonus (seulement si tout le reste est vert)

### B1. Le tableau des erreurs (5 min)

`experiences/s7_tableau_gradients.py` : afficher, pour chacun des 21 tableaux du micro-modèle, sa forme et son erreur relative. Ce tableau ira dans les annexes de l'oral : c'est la **preuve** que le backward est juste.

### B2. Le gradient passe-t-il mieux avec les résiduels ? (15 min)

Sur un modèle de $L = 4$ blocs (`MiniGPT(82, L=4)`), après un `arriere`, afficher la norme du gradient qui **entre** dans chaque bloc (le `G` reçu par `Bloc.arriere`). Puis recommencer en retirant les deux « `G +` » (et les deux « `X +` » du forward). **Prédiction d'abord** : avec ou sans résiduels, comment évolue la norme d'un bloc à l'autre ?

<details>
<summary>À quoi s'attendre</summary>

Avec les résiduels, la norme varie peu d'un bloc à l'autre : le chemin direct transmet $G$ tel quel. Sans eux, le gradient est multiplié à chaque bloc par les jacobiennes de la MHA et du MLP, et sa norme change d'un facteur à chaque bloc (souvent elle diminue). C'est l'argument du menu « Pourquoi les connexions résiduelles aident-elles ? » de S6, vérifié par une mesure. Une phrase dans la ligne *Étonnement*.

</details>

---

## 6. Explication croisée (1:45–1:55)

Martin explique au tableau, comme devant le jury :

1. Le backward du softmax : la jacobienne, puis la formule $S \odot (G - \sum(G \odot S))$.
2. Le backward de l'attention, les 7 lignes, **en justifiant chaque transposée par les formes**.
3. Pourquoi les positions masquées n'ont besoin d'aucun traitement.

Jean demande ensuite : « Dérivez le backward de LayerNorm. » Au moins les deux premiers termes et leur sens.

---

## 7. Clôture (1:55–2:00)

1. Remplir `S7/journal.md`, avec la **plus grande erreur relative** du micro-modèle. Si le jalon n'est pas atteint, écrire exactement quel test échoue : c'est le point de départ du rattrapage.
2. Si une brique est inachevée : laisser un test qui **échoue**, nommé d'après elle.
3. Commit et push :

```
cd "U:\TIPE TRANSFORMER"
git add S7
git commit -m "S7 : backward du Transformer, tous les gradients vérifiés"
git push origin main
```

---

## 8. Fiche-équation n°7 (à recopier sur une feuille A5)

**Softmax** : $dZ = S \odot (G - \sum_\text{ligne} G \odot S)$. Lignes de somme 0. Positions masquées : $S = 0$, donc $dZ = 0$.

**Attention** : $dA = dY\,V^\top$ ; $dV = A^\top dY$ ; $dS = \text{softmax\_arriere}(A, dA)$ ; $dQ = dS\,K/\sqrt{d_k}$ ; $dK = dS^\top Q/\sqrt{d_k}$ ; $dW = X^\top d(\cdot)$ ; $dX$ = somme des 3 chemins.

**LayerNorm** : $d\gamma = \sum G \odot \hat{X}$, $d\beta = \sum G$ ; $dx = \frac{1}{\sigma}(d\hat{x} - \text{moy}(d\hat{x}) - \hat{x}\,\text{moy}(d\hat{x} \odot \hat{x}))$ avec $d\hat{x} = g \odot \gamma$.

**Additions** : résiduel $dX = G + f'(G)$ ; multi-tête : découper $dY_c$, sommer les $dX$ ; embeddings : `np.add.at`.

**Validation** : micro-modèle $d = 8$, $h = 2$, $T = 4$, $L = 1$, float64, erreur < $10^{-5}$ (obtenu : $2 \cdot 10^{-9}$).

**Moyen mnémotechnique** : « le gradient d'un produit, c'est l'autre facteur transposé, placé pour que les dimensions collent ».

---

## 9. Questions possibles du jury

1. **Dérivez le backward du softmax.** *Piste : jacobienne $s_j(\delta_{ij} - s_i)$ par le log du softmax, puis règle de la chaîne : $s_i(g_i - \sum_j g_j s_j)$. Avec l'entropie croisée, on retrouve $s - y$.*
2. **Comment savez-vous que votre backward est juste ?** *Piste : chaque brique, puis le modèle entier, est comparé aux différences finies centrées : 21 tableaux, 973 coefficients, erreur relative maximale $2 \cdot 10^{-9}$ en float64.*
3. **Que devient le masque causal dans le backward ?** *Piste : rien de spécial. Les poids masqués valent exactement 0, donc leur gradient $S \odot (\dots)$ aussi.*
4. **Pourquoi la dérivée de LayerNorm a-t-elle trois termes ?** *Piste : chaque sortie dépend de toute la ligne par $\mu$ et $\sigma$. Le gradient naïf, plus deux corrections : retirer la composante constante (moyenne) et la composante selon $\hat{x}$ (échelle).*
5. **Pourquoi additionne-t-on les gradients aux connexions résiduelles ?** *Piste : une variable utilisée deux fois reçoit la somme des gradients des deux chemins. Le chemin direct transmet $G$ sans le multiplier : c'est ce qui permet d'empiler des blocs.*

---

## 10. Plan B (si ça bloque)

- **S6 n'est pas finie** : le forward d'abord, sans lui on ne peut rien vérifier. Puis S7 dans l'ordre. **Rattrapage obligatoire** avant S8.
- **Un test de gradient échoue** : lire l'erreur relative et comparer aux tableaux de diagnostic des tâches 2 et 3. Puis afficher côte à côte `g_main[:2]` et `g_num[:2]` : un facteur constant (2, $\sqrt{d_k}$, $1/n$) ou un signe se voit tout de suite.
- **L'erreur est d'environ 1e-4 à 1e-6, ni bonne ni franchement mauvaise** : souvent une ReLU dont une entrée est très proche de 0 (la dérivée saute). Changer la graine des données du test. Si l'erreur redescend à 1e-10, ce n'était pas un bug.
- **Les gradients sont justes brique par brique, mais pas dans le modèle** : menu « Un test échoue sur un seul tableau » de la tâche 4.
- **On n'a pas fini à 1:45** : on garde le dernier test qui échoue (il dit où reprendre), on remplit le journal, et on fixe tout de suite une date de rattrapage avant le 26 janvier.

---

## 11. Préparer S8

- **S8 (mardi 26 janvier 2027) : entraînement du mini-GPT et problématique v1.** On écrit Adam, la boucle d'entraînement, la génération de texte, et on lance l'entraînement long. Puis **20 minutes de problématique** : c'est la base de la MCOT.
- **À faire hors séance avant S8 (obligatoire)** : chacun écrit **3 pistes de problématique** (une question, une hypothèse, une grandeur mesurable). Les étonnements des journaux de S1 à S7 sont la matière première. Exemples dans `docs/PLAN_DE_TRAVAIL.md`, S8.
- **Échéance** : la MCOT est à saisir sur SCEI **avant le 4 février 2027**, soit 9 jours après S8.
- **Relire la veille (10 min)** : la fiche n°7, et la partie 3.5 du guide de S6 (entrée et cibles décalées).
