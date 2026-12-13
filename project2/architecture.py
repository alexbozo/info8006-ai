import torch
import torch.nn as nn
import torch.nn.functional as F

from data import (ACTIONS, GRID_HEIGHT, GRID_WIDTH, NUM_CHANNELS,
                  NUM_DIR_FEATURES)

# Channels of the grid (see state_to_tensor in data.py)
WALL_CHANNEL = 0
PACMAN_CHANNEL = 3

# Size of the grid centered on Pacman: big enough to still contain the
# whole maze, whatever Pacman's position (Pacman in a corner sees the
# whole maze on one side of him).
CENTERED_WIDTH = 2 * GRID_WIDTH - 1  # 39
CENTERED_HEIGHT = 2 * GRID_HEIGHT - 1  # 19


class PacmanNetworkMLP(nn.Module):
    """
    Multi-layer perceptron: the grid and the per-direction features are
    flattened, concatenated, and mapped to one score per action.
    """

    def __init__(self, hidden_size=(256, 128), dropout=0.2):
        """
        Arguments:
            hidden_size: number of neurons of each hidden layer.
            dropout: probability of zeroing a neuron during training.
        """
        super().__init__()

        grid_size = NUM_CHANNELS * GRID_WIDTH * GRID_HEIGHT  # 1000
        feature_size = len(ACTIONS) * NUM_DIR_FEATURES  # 24
        layers = []
        in_size = grid_size + feature_size  # 1024

        for h in hidden_size:
            # Add linear layers with ReLU and dropout
            layers += [nn.Linear(in_size, h), nn.ReLU(), nn.Dropout(dropout)]
            # Update the input size for the next layer
            in_size = h

        # Add the final linear layer to output the action scores
        layers.append(nn.Linear(in_size, len(ACTIONS)))  # 4

        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        """
        Arguments:
            x: tuple (grid, features) of shapes (B, 5, 20, 10) and (B, 4, 6).

        Returns:
            Logits of shape (B, 4), in ACTIONS order.
        """
        # Unpack the input tuple
        grid, features = x

        # Flatten the grid and features for the MLP
        grid = grid.flatten(start_dim=1)  # (B, 1000)
        features = features.flatten(start_dim=1)  # (B, 24)

        # Concatenate grid and features side by side: (B, 1024) -> (B, 4)
        return self.mlp(torch.cat([grid, features], dim=1))


class PacmanNetworkCNN(nn.Module):
    """
    Convolutional network: convolutions read the grid in 2D, then the result
    is flattened, concatenated with the per-direction features, and mapped
    to one score per action.
    """

    def __init__(self, channels=(32, 64), hidden_size=128, dropout=0.2):
        """
        Arguments:
            channels: number of filters of each convolution layer.
            hidden_size: number of neurons of the hidden linear layer.
            dropout: probability of zeroing a neuron during training.
        """
        super().__init__()
        c1, c2 = channels

        # Convolution part: looks at each cell and its neighbours
        self.conv = nn.Sequential(
            nn.Conv2d(NUM_CHANNELS, c1, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        # Size after the pooling: c2 channels of (20 / 2) x (10 / 2)
        conv_size = c2 * (GRID_WIDTH // 2) * (GRID_HEIGHT // 2)  # 3200
        feature_size = len(ACTIONS) * NUM_DIR_FEATURES  # 24

        # Decision part: same idea as the MLP
        self.head = nn.Sequential(
            nn.Linear(conv_size + feature_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, len(ACTIONS)),
        )

    def forward(self, x):
        """
        Arguments:
            x: tuple (grid, features) of shapes (B, 5, 20, 10) and (B, 4, 6).

        Returns:
            Logits of shape (B, 4), in ACTIONS order.
        """
        grid, features = x
        grid = self.conv(grid).flatten(start_dim=1)  # (B, 3200)
        features = features.flatten(start_dim=1)  # (B, 24)
        return self.head(torch.cat([grid, features], dim=1))  # (B, 4)


def center_on_pacman(grid):
    """
    Shift every grid so that Pacman is in the middle.

    Without this, "ghost just above Pacman" is a different input for every
    position of Pacman in the maze, and the network must learn the same rule
    again for each position. Once centered, a given cell always means the
    same thing, e.g. "the cell just above me".

    Arguments:
        grid: tensor of shape (B, 5, 20, 10).

    Returns:
        Tensor of shape (B, 5, 39, 19), with Pacman at [19, 9]. The cells
        outside the maze are walls (and nothing else).
    """
    pad_x = GRID_WIDTH - 1  # 19
    pad_y = GRID_HEIGHT - 1  # 9
    # F.pad lists the last dimension first: (y before, y after,
    # x before, x after).
    padding = (pad_y, pad_y, pad_x, pad_x)

    # Add a border of 0 around every channel (B, 5, 58, 28)...
    padded = F.pad(grid, padding, value=0)
    # ...except the walls channel, whose border is made of walls.
    padded[:, WALL_CHANNEL] = F.pad(grid[:, WALL_CHANNEL], padding, value=1)

    # Position of Pacman in each grid: the index of the single 1 in the
    # Pacman channel. Flattening [x, y] gives index = x * GRID_HEIGHT + y.
    index = grid[:, PACMAN_CHANNEL].flatten(start_dim=1).argmax(dim=1)
    px = index // GRID_HEIGHT
    py = index % GRID_HEIGHT

    # In the padded grid, Pacman is at (px + 19, py + 9). Cutting a
    # 39 x 19 window starting at (px, py) puts him at (19, 9): the middle.
    windows = []
    for b in range(grid.shape[0]):
        x, y = px[b], py[b]
        windows.append(
            padded[b, :, x:x + CENTERED_WIDTH, y:y + CENTERED_HEIGHT]
        )
    return torch.stack(windows)


class PacmanNetworkCentered(nn.Module):
    """
    Same CNN as PacmanNetworkCNN, but the grid is first centered on Pacman,
    so the network sees the maze from Pacman's point of view.
    """

    def __init__(self, channels=(32, 64), hidden_size=128, dropout=0.2):
        """
        Arguments:
            channels: number of filters of each convolution layer.
            hidden_size: number of neurons of the hidden linear layer.
            dropout: probability of zeroing a neuron during training.
        """
        super().__init__()
        c1, c2 = channels

        # Convolution part: looks at each cell and its neighbours
        self.conv = nn.Sequential(
            nn.Conv2d(NUM_CHANNELS, c1, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        # Size after the pooling: c2 channels of (39 // 2) x (19 // 2)
        conv_size = c2 * (CENTERED_WIDTH // 2) * (CENTERED_HEIGHT // 2)
        feature_size = len(ACTIONS) * NUM_DIR_FEATURES  # 24

        # Decision part: same idea as the MLP
        self.head = nn.Sequential(
            nn.Linear(conv_size + feature_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, len(ACTIONS)),
        )

    def forward(self, x):
        """
        Arguments:
            x: tuple (grid, features) of shapes (B, 5, 20, 10) and (B, 4, 6).

        Returns:
            Logits of shape (B, 4), in ACTIONS order.
        """
        grid, features = x
        grid = center_on_pacman(grid)  # (B, 5, 39, 19)
        grid = self.conv(grid).flatten(start_dim=1)  # (B, 64 * 19 * 9)
        features = features.flatten(start_dim=1)  # (B, 24)
        return self.head(torch.cat([grid, features], dim=1))  # (B, 4)


# Network used by train.py, run.py and write_submission.py
PacmanNetwork = PacmanNetworkCentered


class PacmanEnsemble(nn.Module):
    """
    Several PacmanNetworks trained from different random starts.
    The prediction is the average of their probabilities.

    Each network starts from different random weights, so they do not all
    make the same mistakes: averaging them removes the dependence on the
    luck of a single random start.
    """

    def __init__(self, n_models=3):
        """
        Arguments:
            n_models: number of networks in the ensemble.
        """
        super().__init__()
        # nn.ModuleList (not a plain list) so that PyTorch sees the
        # networks: their weights are then saved in one .pth file.
        self.models = nn.ModuleList([PacmanNetwork() for _ in range(n_models)])

    def forward(self, x):
        """
        Arguments:
            x: tuple (grid, features), as for PacmanNetwork.

        Returns:
            Average probabilities of shape (B, 4), in ACTIONS order.
        """
        probs = []
        for m in self.models:
            scores = m(x)  # (B, 4) raw scores of this network
            # Softmax: scores -> probabilities (each row sums to 1), so
            # that every network speaks on the same scale.
            probs.append(torch.softmax(scores, dim=1))
        # (n_models, B, 4) -> mean over the networks -> (B, 4)
        return torch.stack(probs).mean(dim=0)
