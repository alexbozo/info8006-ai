# Projet 2 : répartition du travail

## Ensemble, pour commencer

1. Se mettre d'accord sur l'ordre des actions : `ACTIONS = ["North", "South", "East", "West"]`.
2. Se mettre d'accord sur ce que renvoie `state_to_tensor` (forme du tenseur).

## Personne A : Données (`data.py`)

1. Écrire `state_to_tensor` : grille 20×10 avec un canal par élément (murs, nourriture, capsules, Pacman, fantômes).
2. Compléter `PacmanDataset` : convertir chaque action en indice.
3. Ajouter des features par direction : distance au fantôme le plus proche et à la nourriture la plus proche (BFS), actions légales.
4. Ajouter l'augmentation par symétrie (miroir gauche/droite : East ↔ West, miroir haut/bas : North ↔ South).
5. Relire le code de C.

## Personne B : Modèle et agent (`architecture.py`, `pacmanagent.py`, `run.py`)

1. Écrire un premier `PacmanNetwork` simple (MLP).
2. Compléter `PacmanAgent.get_action` : choisir l'action la plus probable parmi les actions légales.
3. Vérifier que `run.py` fonctionne avec `pacman_model.pth`.
4. Remplacer le MLP par un CNN sur la grille, combiné aux features de A.
5. Relire le code de A.

## Personne C : Entraînement et soumission (`train.py`, `write_submission.py`)

1. Séparer train et validation **par labyrinthe** (les labyrinthes du test sont tous différents de ceux du train).
2. Écrire la boucle d'entraînement et sauvegarder le meilleur modèle dans `pacman_model.pth`.
3. Compléter `write_submission.py` (en ignorant les actions illégales, comme l'agent) et soumettre sur Gradescope.
4. Améliorer l'entraînement : early stopping, réglage du learning rate.
5. Vérifier que tout le code respecte PEP-8.
6. Relire le code de B.

## Tout le monde

Chacun doit pouvoir expliquer tout le projet à l'oral, pas seulement sa partie.
