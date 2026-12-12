import pickle

import torch
from torch.utils.data import Dataset

# Shared conventions: every file must import these instead of redefining them.
# The expert never plays "Stop", so the network only predicts these 4 actions.
ACTIONS = ["North", "South", "East", "West"]
ACTION_TO_INDEX = {action: i for i, action in enumerate(ACTIONS)}

# Every layout (train and test) is 20 wide and 10 high.
GRID_WIDTH = 20
GRID_HEIGHT = 10

# Grid channels, in this order: walls, food, capsules, Pacman, ghosts.
NUM_CHANNELS = 5

# Features per direction (one row per action, in ACTIONS order):
# legal, distance to nearest food, distance to nearest ghost.
NUM_DIR_FEATURES = 3

# Déplacement (dx, dy) produit par chaque action.
# Dans Pacman, y = 0 est la ligne du BAS : aller au Nord, c'est faire y + 1.
# Exemple : MOVES["East"] donne (1, 0), soit une case vers la droite.
MOVES = {"North": (0, 1), "South": (0, -1), "East": (1, 0), "West": (-1, 0)}


def bfs_distance(walls, start, targets):
    """
    Nombre de pas pour aller de `start` à la case de `targets`
    la plus proche, en contournant les murs. None si impossible.
    """
    # BFS (parcours en largeur), comme au projet 0, mais ici l'état est
    # juste une case (x, y) et chaque pas coûte 1.
    #
    # La file contient des couples (case, nombre de pas pour y arriver).
    # On part de `start`, à 0 pas.
    file = [(start, 0)]
    # Cases déjà ajoutées à la file. Sans cet ensemble, on ferait des
    # allers-retours entre deux cases voisines et la boucle ne finirait
    # jamais quand aucune cible n'est atteignable.
    seen = {start}

    while file:
        # pop(0) retire le PREMIER arrivé (file FIFO) : c'est ce qui fait
        # un BFS. Avec pop() (le dernier arrivé), ce serait un DFS, qui ne
        # donne pas forcément la distance la plus courte.
        case, distance = file.pop(0)

        # Le BFS explore par couches (toutes les cases à 1 pas, puis à 2
        # pas, ...). La première cible rencontrée est donc forcément la
        # plus proche : on peut s'arrêter tout de suite.
        if case in targets:
            return distance

        x, y = case
        # On regarde les 4 cases voisines (Nord, Sud, Est, Ouest).
        for dx, dy in MOVES.values():
            neighbour = (x + dx, y + dy)
            # walls est une carte du jeu (liste de listes) : on lit une
            # case avec walls[x][y], qui vaut True s'il y a un mur.
            # Pas besoin de tester si on sort de la grille : tous les
            # bords du labyrinthe sont des murs.
            is_wall = walls[neighbour[0]][neighbour[1]]
            if not is_wall and neighbour not in seen:
                # On marque la case comme vue dès qu'on l'ajoute, pour
                # qu'elle n'entre qu'une seule fois dans la file.
                seen.add(neighbour)
                # Ajout À LA FIN de la file, un pas plus loin. On ajoute
                # UN seul objet : le couple (voisine, distance + 1).
                file.append((neighbour, distance + 1))

    # La file est vide et aucune cible n'a été trouvée : elle est
    # inaccessible (ou la liste des cibles est vide).
    return None


def state_to_tensor(state):
    """
    Build the input of the network.

    Returns:
        A tuple (grid, features) of float tensors:
        - grid: shape (NUM_CHANNELS, GRID_WIDTH, GRID_HEIGHT), indexed
          [channel, x, y] like GameState grids (state.getWalls()[x][y]).
          y = 0 is the bottom row, so "North" means y + 1.
          Values are 0 or 1.
        - features: shape (len(ACTIONS), NUM_DIR_FEATURES). Row i describes
          the move ACTIONS[i]: [legal (0/1), food distance, ghost distance].
          Distances are BFS distances after the move, divided by
          GRID_WIDTH * GRID_HEIGHT so they lie in [0, 1]. An illegal move
          gets distance 1.

    Arguments:
        state: a GameState object
    """
    # ------------------------------------------------------------------
    # PARTIE 1 : la grille, 5 cartes de 0/1 empilées -> forme (5, 20, 10)
    # ------------------------------------------------------------------
    # Une carte par type d'objet plutôt qu'une seule grille codée
    # (mur = 1, nourriture = 2, ...) :
    # - un code numérique ferait croire au réseau qu'un objet « vaut »
    #   plus qu'un autre, alors que ce ne sont que des étiquettes ;
    # - deux objets peuvent être sur la même case (fantôme sur une
    #   nourriture) : avec des cartes séparées, on garde les deux infos.
    # On empile les cartes comme les canaux rouge/vert/bleu d'une image :
    # c'est le format qu'attend un CNN, qui lit une petite fenêtre de la
    # grille en regardant les 5 cartes à la fois.
    # Indexation : grid[carte, x, y], comme les grilles du jeu.
    #
    # On part d'une grille remplie de 0, puis on met des 1 là où il y a
    # quelque chose.
    grid = torch.zeros(NUM_CHANNELS, GRID_WIDTH, GRID_HEIGHT)

    # Carte 0 : les murs. On récupère la carte du jeu UNE fois, avant
    # les boucles (elle ne change pas d'une case à l'autre), puis on
    # parcourt chaque case (i = colonne, j = ligne).
    wall = state.getWalls()
    for i in range(GRID_WIDTH):
        for j in range(GRID_HEIGHT):
            if wall[i][j]:
                grid[0, i, j] = 1

    # Carte 1 : la nourriture, même principe que les murs.
    food = state.getFood()
    for i in range(GRID_WIDTH):
        for j in range(GRID_HEIGHT):
            if food[i][j]:
                grid[1, i, j] = 1

    # Carte 2 : les capsules. getCapsules() donne directement une liste
    # de positions, donc pas besoin de parcourir toute la grille.
    # (Il n'y a aucune capsule dans le dataset : cette carte reste à 0,
    # mais on la garde, c'est la convention du groupe.)
    capsules = state.getCapsules()
    for i, j in capsules:
        grid[2, i, j] = 1

    # Carte 4 : les fantômes. Il y en a 1 ou 2 selon la partie, d'où la
    # boucle sur la liste. int() par sécurité : dans le jeu, un fantôme
    # peut être entre deux cases (position à virgule), or un indice de
    # tenseur doit être un entier.
    ghosts = state.getGhostPositions()
    for i, j in ghosts:
        grid[4, int(i), int(j)] = 1

    # Carte 3 : Pacman. Une seule position, donc pas de boucle.
    # On garde x, y : ils servent aussi pour les features plus bas.
    x, y = state.getPacmanPosition()
    grid[3, x, y] = 1

    # ------------------------------------------------------------------
    # PARTIE 2 : les features par direction -> forme (4, 3)
    # ------------------------------------------------------------------
    # Une ligne par action (dans l'ordre de ACTIONS, le même que les 4
    # sorties du réseau) et 3 colonnes :
    #   colonne 0 : l'action est-elle légale ? (1 = oui, 0 = non)
    #   colonne 1 : distance à la nourriture la plus proche APRÈS le coup
    #   colonne 2 : distance au fantôme le plus proche APRÈS le coup
    #
    # Pourquoi ces features alors que le réseau voit déjà la grille ?
    # Un CNN regarde la grille par petites fenêtres (ex. 3 x 3) : il voit
    # bien « mur juste à côté », mais pas « combien de pas jusqu'à la
    # nourriture en contournant les murs », qui demande de regarder tout
    # le labyrinthe. Un BFS calcule ça parfaitement, donc on le fait
    # nous-mêmes et on donne la réponse au réseau.
    #
    # On remplit tout avec 1 au départ : 1 est la « pire » valeur
    # (légal = 1 est corrigé à 0 pour les coups illégaux, et une distance
    # de 1 = le maximum). Pour un coup illégal, les distances restent à 1
    # pour que ce coup n'ait jamais l'air intéressant.
    features = torch.ones(len(ACTIONS), NUM_DIR_FEATURES)

    # On prépare tout ce qui ne dépend pas de l'action AVANT la boucle,
    # pour ne le calculer qu'une fois.
    # Actions permises dans cet état (Stop y est toujours, mais on ne
    # s'en sert pas : l'expert ne le joue jamais).
    legal_actions = state.getLegalPacmanActions()
    # Les cibles du BFS : la liste des cases avec de la nourriture...
    food_list = state.getFood().asList()
    # ... et la liste des cases des fantômes, converties en entiers pour
    # pouvoir les comparer aux cases (x, y) du BFS.
    ghosts_list = []
    for i, j in ghosts:
        ghosts_list.append((int(i), int(j)))

    # enumerate donne le numéro de ligne k (0 à 3) ET le nom de l'action.
    for k, action in enumerate(ACTIONS):
        # Coup illégal (mur dans cette direction) : légal = 0, distances
        # laissées à 1. `continue` passe directement à l'action suivante,
        # pour ne pas calculer une case d'arrivée qui serait dans un mur.
        if action not in legal_actions:
            features[k, 0] = 0
            continue
        # Case où Pacman arrive s'il joue cette action.
        dx, dy = MOVES[action]
        next_x = dx + x
        next_y = dy + y

        # On mesure les distances depuis la case d'ARRIVÉE (et pas depuis
        # Pacman) : sinon les 4 lignes auraient les mêmes valeurs et on ne
        # pourrait pas comparer les actions entre elles.
        food_near = bfs_distance(wall, (next_x, next_y), food_list)
        ghosts_near = bfs_distance(wall, (next_x, next_y), ghosts_list)

        # Normalisation : on divise par 200 (nombre de cases, donc aucune
        # distance ne peut le dépasser) pour ramener les valeurs entre 0
        # et 1, comme la grille. Des entrées d'échelles très différentes
        # (0/1 d'un côté, 40 de l'autre) déséquilibrent l'apprentissage.
        # Si la cible est inaccessible (None), on n'écrit rien : la valeur
        # reste à 1, la pire.
        if food_near is not None:
            features[k, 1] = food_near / (GRID_HEIGHT * GRID_WIDTH)

        if ghosts_near is not None:
            features[k, 2] = ghosts_near / (GRID_HEIGHT * GRID_WIDTH)

    # On renvoie les DEUX entrées du réseau (convention du groupe).
    return grid, features


class PacmanDataset(Dataset):
    def __init__(self, path):
        """
        Load and transform the pickled dataset into a format suitable
        for training your architecture.

        Arguments:
            path: The file path to the pickled dataset.
        """
        with open(path, "rb") as f:
            data = pickle.load(f)

        self.inputs = []
        self.actions = []

        for s, a in data:
            x = state_to_tensor(s)
            self.inputs.append(x)
            # La fonction de perte (cross-entropy) attend le NUMÉRO de la
            # classe, pas son nom : "North" -> 0, "South" -> 1,
            # "East" -> 2, "West" -> 3.
            self.actions.append(ACTION_TO_INDEX[a])

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], self.actions[idx]
