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
# legal, distance to nearest food, distance to nearest ghost,
# fraction of the food that this move brings closer, ghost at <= 1 step
# after the move, move chosen by the expert's rule.
NUM_DIR_FEATURES = 6

# The expert avoids the moves that end this close to a ghost (in steps).
GHOST_DANGER = 1

# Displacement (dx, dy) of each action.
# In Pacman, y = 0 is the BOTTOM row: going North means y + 1.
# Example: MOVES["East"] is (1, 0), one cell to the right.
MOVES = {"North": (0, 1), "South": (0, -1), "East": (1, 0), "West": (-1, 0)}


def bfs_distance(walls, start, targets):
    """
    Number of steps from `start` to the nearest cell of `targets`,
    going around the walls.

    Arguments:
        walls: the walls grid of the GameState (walls[x][y] is True
            for a wall).
        start: the starting cell (x, y).
        targets: the list of target cells (x, y).

    Returns:
        The number of steps, or None if no target can be reached.
    """
    # Breadth-first search, as in project 0, but here a state is just a
    # cell (x, y) and every step costs 1.
    #
    # The queue holds pairs (cell, number of steps to reach it).
    # We start from `start`, at 0 steps.
    queue = [(start, 0)]
    # Cells already added to the queue. Without this set, the search
    # would go back and forth between two neighbouring cells and never
    # end when no target can be reached.
    seen = {start}

    while queue:
        # pop(0) removes the FIRST cell added (FIFO queue): this is what
        # makes it a BFS. With pop() (the last one added), it would be a
        # DFS, which does not always give the shortest distance.
        cell, distance = queue.pop(0)

        # BFS explores layer by layer (all the cells at 1 step, then at
        # 2 steps, ...). The first target met is therefore the nearest
        # one: we can stop right away.
        if cell in targets:
            return distance

        x, y = cell
        # Look at the 4 neighbouring cells (North, South, East, West).
        for dx, dy in MOVES.values():
            neighbour = (x + dx, y + dy)
            # walls is a grid of the game (list of lists): a cell is read
            # with walls[x][y], which is True for a wall.
            # No need to check whether we leave the grid: the border of
            # every maze is made of walls.
            is_wall = walls[neighbour[0]][neighbour[1]]
            if not is_wall and neighbour not in seen:
                # Mark the cell as seen as soon as it is added, so that
                # it enters the queue only once.
                seen.add(neighbour)
                # Add it at the END of the queue, one step further. We
                # add ONE object: the pair (neighbour, distance + 1).
                queue.append((neighbour, distance + 1))

    # The queue is empty and no target was found: the targets cannot be
    # reached (or the list of targets is empty).
    return None


def bfs_all_distances(walls, start):
    """
    Distance (in steps, going around the walls) from `start` to EVERY
    reachable cell.

    Arguments:
        walls: the walls grid of the GameState.
        start: the starting cell (x, y).

    Returns:
        A dictionary {cell: distance}.
    """
    # Same BFS as bfs_distance, but without stopping at the first
    # target: we explore the whole maze and record the distance of every
    # cell. A single search thus gives the distance to all the food at
    # once.
    distances = {start: 0}
    queue = [start]
    while queue:
        cell = queue.pop(0)
        x, y = cell
        for dx, dy in MOVES.values():
            neighbour = (x + dx, y + dy)
            is_wall = walls[neighbour[0]][neighbour[1]]
            # A cell already in `distances` has already been seen (like
            # `seen` in bfs_distance).
            if not is_wall and neighbour not in distances:
                distances[neighbour] = distances[cell] + 1
                queue.append(neighbour)
    return distances


def state_to_tensor(state):
    """
    Build the input of the network.

    Arguments:
        state: a GameState object

    Returns:
        A tuple (grid, features) of float tensors:
        - grid: shape (NUM_CHANNELS, GRID_WIDTH, GRID_HEIGHT), indexed
          [channel, x, y] like GameState grids (state.getWalls()[x][y]).
          y = 0 is the bottom row, so "North" means y + 1.
          Values are 0 or 1.
        - features: shape (len(ACTIONS), NUM_DIR_FEATURES). Row i describes
          the move ACTIONS[i]: [legal (0/1), food distance, ghost distance,
          food fraction, ghost close (0/1), rule choice (0/1)].
          Distances are BFS distances after the move, divided by
          GRID_WIDTH * GRID_HEIGHT so they lie in [0, 1]. An illegal move
          gets distance 1. "Food fraction" is the fraction of all the
          food that gets closer (in BFS steps) if Pacman plays the move;
          0 for an illegal move. "Ghost close" is 1 if a ghost is at
          most GHOST_DANGER steps away after the move. "Rule choice" is
          1 for the single move picked by the rule found in the data:
          drop the moves with a ghost close, go to the nearest food,
          break ties in ACTIONS order.
    """
    # ------------------------------------------------------------------
    # PART 1: the grid, 5 stacked maps of 0/1 -> shape (5, 20, 10)
    # ------------------------------------------------------------------
    # One map per type of object rather than a single coded grid
    # (wall = 1, food = 2, ...):
    # - a numeric code would make the network believe that an object is
    #   "worth" more than another, while they are only labels;
    # - two objects can be on the same cell (ghost on a food): with
    #   separate maps, both pieces of information are kept.
    # The maps are stacked like the red/green/blue channels of an image:
    # this is the format a CNN expects, which reads a small window of
    # the grid while looking at the 5 maps at once.
    # Indexing: grid[map, x, y], like the grids of the game.
    #
    # We start from a grid full of 0 and put a 1 wherever there is
    # something.
    grid = torch.zeros(NUM_CHANNELS, GRID_WIDTH, GRID_HEIGHT)

    # Map 0: the walls. The walls grid of the game is fetched ONCE,
    # before the loops (it does not change from one cell to another),
    # then every cell is visited (i = column, j = row).
    wall = state.getWalls()
    for i in range(GRID_WIDTH):
        for j in range(GRID_HEIGHT):
            if wall[i][j]:
                grid[0, i, j] = 1

    # Map 1: the food, same principle as the walls.
    food = state.getFood()
    for i in range(GRID_WIDTH):
        for j in range(GRID_HEIGHT):
            if food[i][j]:
                grid[1, i, j] = 1

    # Map 2: the capsules. getCapsules() directly gives a list of
    # positions, so there is no need to visit the whole grid.
    # (There is no capsule in the dataset: this map stays at 0, but it
    # is kept as a convention of the group.)
    capsules = state.getCapsules()
    for i, j in capsules:
        grid[2, i, j] = 1

    # Map 4: the ghosts. There are 1 or 2 of them depending on the game,
    # hence the loop over the list. int() for safety: in the game, a
    # ghost can be between two cells (float position), while a tensor
    # index must be an integer.
    ghosts = state.getGhostPositions()
    for i, j in ghosts:
        grid[4, int(i), int(j)] = 1

    # Map 3: Pacman. A single position, so no loop.
    # x, y are kept: they are also used for the features below.
    x, y = state.getPacmanPosition()
    grid[3, x, y] = 1

    # ------------------------------------------------------------------
    # PART 2: the features per direction -> shape (4, 6)
    # ------------------------------------------------------------------
    # One row per action (in ACTIONS order, the same as the 4 outputs of
    # the network) and 6 columns:
    #   column 0: is the action legal? (1 = yes, 0 = no)
    #   column 1: distance to the nearest food AFTER the move
    #   column 2: distance to the nearest ghost AFTER the move
    #   column 3: fraction of the food that this move brings closer
    #   column 4: is a ghost at <= 1 step AFTER the move? (1/0)
    #   column 5: is it the move chosen by the expert's rule? (1/0)
    #
    # Why these features, when the network already sees the grid?
    # A CNN reads the grid through small windows (e.g. 3 x 3): it sees
    # "wall right next to me" well, but not "how many steps to the food
    # going around the walls", which requires looking at the whole maze.
    # A BFS computes this exactly, so we do it ourselves and give the
    # answer to the network.
    #
    # Everything starts at 1: 1 is the "worst" value (legal = 1 is set
    # back to 0 for illegal moves, and a distance of 1 is the maximum).
    # For an illegal move, the distances stay at 1 so that this move
    # never looks interesting.
    features = torch.ones(len(ACTIONS), NUM_DIR_FEATURES)

    # Everything that does not depend on the action is prepared BEFORE
    # the loop, so that it is computed only once.
    # Legal actions in this state ("Stop" is always there, but it is not
    # used: the expert never plays it).
    legal_actions = state.getLegalPacmanActions()
    # The targets of the BFS: the list of the cells with food...
    food_list = state.getFood().asList()
    # ... and the list of the cells of the ghosts, converted to integers
    # so that they can be compared with the cells (x, y) of the BFS.
    ghosts_list = []
    for i, j in ghosts:
        ghosts_list.append((int(i), int(j)))
    # Distances from Pacman's current cell to every cell, to know below
    # which food each move brings closer.
    here = bfs_all_distances(wall, (x, y))

    # For the expert's rule (column 5): raw distances, in steps, of the
    # legal moves. None = target cannot be reached.
    food_steps = {}
    ghost_steps = {}

    # enumerate gives the row number k (0 to 3) AND the name of the action.
    for k, action in enumerate(ACTIONS):
        # Illegal move (wall in this direction): legal = 0, distances
        # left at 1. `continue` goes straight to the next action, so that
        # we never compute an arrival cell inside a wall.
        if action not in legal_actions:
            features[k, 0] = 0
            features[k, 3] = 0  # an illegal move brings nothing closer
            features[k, 4] = 0  # nor any ghost
            continue
        # Cell where Pacman arrives if he plays this action.
        dx, dy = MOVES[action]
        next_x = dx + x
        next_y = dy + y

        # The distances are measured from the ARRIVAL cell (not from
        # Pacman): otherwise the 4 rows would have the same values and
        # the actions could not be compared with each other.
        food_near = bfs_distance(wall, (next_x, next_y), food_list)
        ghosts_near = bfs_distance(wall, (next_x, next_y), ghosts_list)
        food_steps[action] = food_near
        ghost_steps[action] = ghosts_near

        # Normalisation: divide by 200 (the number of cells, so no
        # distance can exceed it) to bring the values between 0 and 1,
        # like the grid. Inputs of very different scales (0/1 on one
        # side, 40 on the other) unbalance the learning.
        # If the target cannot be reached (None), nothing is written: the
        # value stays at 1, the worst.
        if food_near is not None:
            features[k, 1] = food_near / (GRID_HEIGHT * GRID_WIDTH)

        if ghosts_near is not None:
            features[k, 2] = ghosts_near / (GRID_HEIGHT * GRID_WIDTH)

        # Column 3: the nearest food does not tell everything.
        # The error analysis shows that the expert often does NOT go to
        # the nearest food, or hesitates between two tied moves. So we
        # count ALL the food that this move brings closer (distance after
        # the move < current distance), divided by the total amount of
        # food to stay between 0 and 1.
        if food_list:
            after = bfs_all_distances(wall, (next_x, next_y))
            closer = 0
            for f in food_list:
                if f in here and after[f] < here[f]:
                    closer += 1
            features[k, 3] = closer / len(food_list)
        else:
            features[k, 3] = 0

        # Column 4: immediate danger. Divided by 200, the distance to the
        # ghost hardly separates 1 step (0.005) from 2 steps (0.010),
        # while this is exactly the limit that changes the expert's choice
        # (error analysis). So it is given as 0/1.
        close = ghosts_near is not None and ghosts_near <= GHOST_DANGER
        features[k, 4] = 1 if close else 0

    # Column 5: the move the rule found in the data would choose (it
    # imitates the expert in about 88% of the states):
    # 1. drop the moves that end <= 1 step from a ghost (if none is left,
    #    keep them all);
    # 2. among the others, go to the nearest food;
    # 3. in case of a tie, take the first one in ACTIONS order
    #    (North, South, East, West): the expert always breaks ties so.
    # The network keeps all the other inputs to learn the cases where
    # the expert departs from the rule.
    features[:, 5] = 0
    moves = list(food_steps)  # legal moves, in ACTIONS order
    safe = []
    for action in moves:
        g = ghost_steps[action]
        if g is None or g > GHOST_DANGER:
            safe.append(action)
    if not safe:
        safe = moves
    if safe:
        best = safe[0]
        best_food = float("inf")
        for action in safe:
            f = food_steps[action]
            f = float("inf") if f is None else f
            # Strict `<`: in case of a tie, the first one met is kept.
            if f < best_food:
                best, best_food = action, f
        features[ACTION_TO_INDEX[best], 5] = 1

    # Return BOTH inputs of the network (convention of the group).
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
            # The loss function (cross-entropy) expects the NUMBER of the
            # class, not its name: "North" -> 0, "South" -> 1,
            # "East" -> 2, "West" -> 3.
            self.actions.append(ACTION_TO_INDEX[a])

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], self.actions[idx]
