# Projet 2 : pistes d'amélioration

**Où on en est :** 84,3 % en validation, 82,7 % sur le leaderboard public (23e/26).
L'écart est normal : la validation prédit bien le test, donc on peut tester nos idées
en local avant de soumettre.

## Règles pour tout le monde

- **Une idée = une mesure.** On compare la précision de validation avec et sans le
  changement. Avec 90 labyrinthes de validation, ±0,5–1 % c'est du hasard : un gain
  de 0,3 % ne prouve rien.
- **On se fie à la validation, pas au leaderboard public.** La note finale utilise la
  moitié *privée* du test. Soumettre en boucle et garder ce qui marche en public, c'est
  s'adapter à la mauvaise moitié.
- **D'abord, regarder les erreurs.** Sur quels états le réseau se trompe-t-il ? Fantôme
  proche, nourriture loin, couloir où deux coups se valent ? Une matrice de confusion
  (vrai coup vs coup prédit) dit quelle piste essayer en premier. C'est aussi un bon
  argument à l'oral.

## Abdu : features (`data.py`)

Le réseau ne peut imiter l'expert que s'il voit ce sur quoi l'expert décide.

1. **Direction actuelle de Pacman.** L'expert continue souvent dans la même direction,
   et l'état la contient. Peu coûteux, potentiellement le plus gros gain : à mesurer.
2. **Cul-de-sac par direction.** Entrer dans une impasse avec un fantôme derrière est
   mortel ; la distance au fantôme seule ne le dit pas.
3. **Fantômes effrayés (après une capsule).** Le bon comportement s'inverse : chasser
   au lieu de fuir. Sans cette info, le réseau voit des décisions contradictoires.
4. **Quantité de nourriture par direction**, pas seulement la plus proche : l'expert va
   probablement là où il y a le plus à manger.

## Martin : architecture (`architecture.py`)

1. **Grille centrée sur Pacman.** Aujourd'hui Pacman est n'importe où dans la grille 20×10
   et le pooling floute les positions. Si on recentre la grille sur Pacman, il est
   toujours au milieu : « mur juste au-dessus de moi » s'apprend une seule fois au lieu
   d'une fois par position. Bon argument d'originalité pour la note d'architecture.
2. **Moins de pooling** (ou pas), pour garder les positions exactes près de Pacman.
3. Ajuster la taille (filtres, neurones, dropout) **seulement après** les points 1–2,
   en regardant la validation.

## Alex : entraînement et soumission (`train.py`, `write_submission.py`)

1. **Augmentation par symétrie** (miroirs gauche/droite et haut/bas, jusqu'à 4× plus
   d'exemples). Les labyrinthes du test sont nouveaux, donc plus de variété aide.
   **Attention :** si l'expert départage les égalités dans un ordre fixe (ex. « North
   d'abord »), le miroir lui apprend le mauvais départage et peut faire *baisser* la
   précision. À tester avec et sans.
2. **Early stopping + learning rate qui diminue** (`ReduceLROnPlateau`) : on arrête quand
   la validation ne progresse plus, et des pas plus petits à la fin affinent le modèle.
   Petit gain, mais compte pour la note « stratégie d'entraînement ».
3. **Ensemble** : entraîner 3–5 réseaux avec des départs aléatoires différents et faire
   la moyenne de leurs scores. Chacun fait des erreurs différentes : en général +1–2 %.
4. **Réentraînement final sur tout** : une fois les bons réglages trouvés (ex. « ~10
   époques »), réentraîner sur les 450 labyrinthes, validation comprise. 25 % de données
   en plus pour le modèle final.

## Ordre conseillé

1. Analyse des erreurs (n'importe qui, 1 fois).
2. En parallèle : direction de Pacman (Abdu), symétries avec/sans (Alex), grille centrée
   (Martin).
3. À la fin : ensemble et réentraînement sur tout (Alex), puis nouvelle soumission.
