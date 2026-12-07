import torch
import torch.nn as nn

from data import (ACTIONS, GRID_HEIGHT, GRID_WIDTH, NUM_CHANNELS,
                  NUM_DIR_FEATURES)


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

        # Initialize the arguments
        grid_size = NUM_CHANNELS * GRID_WIDTH * GRID_HEIGHT  # default 1000
        feature_size = len(ACTIONS) * NUM_DIR_FEATURES  # default 12
        layers = []
        in_size = grid_size + feature_size  # default 1012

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
            x: tuple (grid, features) of shapes (B, 5, 20, 10) and (B, 4, 3).

        Returns:
            Logits of shape (B, 4), in ACTIONS order.
        """
        # Unpack the input tuple
        grid, features = x

        # Flatten the grid and features for the MLP
        grid = grid.flatten(start_dim=1)  # default (B, 1000)
        features = features.flatten(start_dim=1)  # default (B, 12)

        # Concatenate grid and features side by side: (B, 1012) -> (B, 4)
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
        feature_size = len(ACTIONS) * NUM_DIR_FEATURES  # 12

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
            x: tuple (grid, features) of shapes (B, 5, 20, 10) and (B, 4, 3).

        Returns:
            Logits of shape (B, 4), in ACTIONS order.
        """
        grid, features = x
        grid = self.conv(grid).flatten(start_dim=1)  # (B, 3200)
        features = features.flatten(start_dim=1)  # (B, 12)
        return self.head(torch.cat([grid, features], dim=1))  # (B, 4)


# Network used by train.py, run.py and write_submission.py
PacmanNetwork = PacmanNetworkCNN
