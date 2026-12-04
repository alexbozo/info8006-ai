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
    # Your code here
    return  # ...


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
            self.actions.append(a)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], self.actions[idx]
