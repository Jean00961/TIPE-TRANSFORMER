# Journal S2 : Apprendre par descente de gradient

- **Fait** : `regression_logistique.py` (`sigmoide`, `derivee_sigmoide`, `probabilites`, `cout`, `gradient`, `entrainer`), `verif_gradient.py` (`gradient_numerique`, `erreur_relative`), `experiences/s2_couts_eta.py` + `figures/s2_couts_eta.png` générée, et 13/13 tests `pytest` verts.
- **Compris** : Stabilisation numérique de la sigmoïde avec `exp(-|z|)` pour éviter l'overflow ; vectorisation NumPy avec `np.mean` sans boucle `for` ; différence entre le gradient exact (`X.T @ (p - y) / n`) et son approximation par différences finies centrées (`erreur_relative < 1e-6`).
- **Bloqué** :
  - `sigmoide` : overflow avec `return` naïf, puis `np.where` utilisé dans un `if` (qui évalue les deux branches avant de choisir).
  - `cout` : double division par `n` (`np.mean(...)` suivi de `/ n`, qui donnait `ln(2)/2`).
  - `gradient` : oubli du `- y` dans `grad_b = np.mean(p)`, et `X.shape` au lieu de `X.shape[0]`.
  - `gradient_numerique` : `g.shape[1]` sur un vecteur 1D, `/2*eps` sans parenthèses, et oubli de `[i]` sur `w_plus += eps` / `w_moins -= eps` (ce qui décalait tout le vecteur au lieu d'une seule coordonnée).
  - Petites erreurs de syntaxe/typos : `s(1-s)` sans `*`, `maj_d` au lieu de `maj_b` dans `entrainer`.
- **Étonnement** : `np.where(cond, a, b)` calcule les deux branches sur tout le tableau avant de filtrer, donc l'overflow se produit quand même sans `exp(-|z|)`. Sur `s2_couts_eta.png`, toutes les courbes partent de `ln(2) ≈ 0.693`, `eta = 0.01` descend trop lentement (`0.36` à l'itération 200), `eta = 1` converge vite vers un plateau autour de `0.226` (jamais `0` car les deux nuages se chevauchent), et `eta = 10` fait un léger rebond au tout début (contrairement au perceptron de S1 où `eta` ne changeait rien).
- **Première action de la prochaine séance** : Relire la fiche A5 n°2 (`∂L/∂z = p − y` et tableau des dimensions), puis attaquer `S3/` (MLP et rétropropagation).
