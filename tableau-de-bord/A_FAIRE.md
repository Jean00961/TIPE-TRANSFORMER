# Site : modifications à faire prochainement

Liste tenue à jour au fil des demandes. On coche ou on retire une ligne une fois faite.

## Rendu et animations

- [ ] Vérifier sur un vrai PC (pas en capture) la densité et la taille des particules du fond, en clair et en sombre ; ajuster `uTaille` et `uOpacite` dans `src/composants/FondAnime.tsx`.
- [ ] L'en-tête de la vue d'ensemble a perdu son visuel à droite (le réseau 2D puis 3D a été retiré) : y mettre un élément ciblé (petit visuel de la séance, ou animation propre à la phase).
- [ ] Bulles floues du fond (« bokeh ») peu visibles : les rendre perceptibles ou les retirer.

## Visuels du labo

- [ ] Vérifier en sombre les autres visuels qui utilisent la palette du plan (neurone, perceptron) après le passage à la palette divergente `--champ-*`.
- [ ] Courbe de coût du réseau qui apprend : axe vide au démarrage, ajouter une graduation ou un texte « en attente ».
- [ ] Prévoir des visuels pour les séances Transformer (S5 à S8) : embeddings, multi-head, masque causal pas à pas ; les déclarer dans `src/visuels/catalogue.json`.

## Ergonomie

- [ ] Tester la recherche rapide (Ctrl + K) et les flèches ← → sur téléphone et tablette.
- [ ] Taille du paquet principal (≈ 700 Ko, 227 Ko compressé) : charger `motion` ou KaTeX à part si le premier affichage devient lent.
