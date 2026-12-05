import torch
import torch.nn as nn

from data import ACTIONS, GRID_HEIGHT, GRID_WIDTH, NUM_CHANNELS, NUM_DIR_FEATURES

class PacmanNetwork(nn.Module):
    """
    Multi-layer perceptron: the grid and the per-direction features are
    flattened, concatenated, and mapped to one score per action.
    """
    def __init__(self, hidden_size=(256, 128), dropout=0.2):
        """
        Arguments:
            hidden_sizes: number of neurons of each hidden layer.
            dropout: probability of zeroing a neuron during training.
        """
        super().__init__()
        # Initialize the arguments
        grid_size = NUM_CHANNELS * GRID_WIDTH * GRID_HEIGHT # default 1000
        feature_size = len(ACTIONS) * NUM_DIR_FEATURES # default 12
        layers = []
        in_size = grid_size + feature_size # default 1012

        for h in hidden_size:
            # Add linear layers with ReLU and dropout
            layers += [nn.Linear(in_size, h), nn.ReLU(), nn.Dropout(dropout)]
            # Update the input size for the next layer
            in_size = h

        # Add the final linear layer to output the action scores
        layers.append(nn.Linear(in_size, len(ACTIONS))) # 4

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
        grid = grid.flatten(start_dim=1) # default (B, 1000)
        features = features.flatten(start_dim=1) # default (B, 12)

        # Concatenate the flattened grid and features along the last dimension
        return self.mlp(torch.cat([grid, features], dim=1)) # default (B, 1012) -> (B, 4)
