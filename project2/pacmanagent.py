import torch
from pacman_module.game import Agent

from data import ACTIONS, state_to_tensor


class PacmanAgent(Agent):
    def __init__(self, model):
        """
        Initialize the neural network Pacman agent.

        Arguments:
            model: The trained neural network model.
        """
        super().__init__()

        self.model = model.eval()

    def get_action(self, state):
        """
        Return the action chosen by the neural network given the
        current state: the legal action with the highest score.

        Arguments:
            state: a GameState object
        """
        grid, features = state_to_tensor(state)

        # Add a batch dimension of 1 to the grid and features tensors
        x = (grid.unsqueeze(0), features.unsqueeze(0))

        # No gradient computation is needed for inference
        with torch.no_grad():
            logits = self.model(x)[0]  

        # Mask out illegal actions by setting their logits to negative infinity
        legal = state.getLegalPacmanActions()
        for i, action in enumerate(ACTIONS):
            if action not in legal:
                logits[i] = float("-inf") 

        # Pacman trapped case
        if torch.isinf(logits).all():
            return "Stop"

        return ACTIONS[int(logits.argmax())]
