"""
Error analysis of the trained model (pacman_model.pth) on the validation
mazes: which moves are confused, and in which situations the network is
wrong. It tells which improvement of AMELIORATIONS.md to try first.

The validation split is the same as in train.py (seed 0), so the model is
evaluated only on mazes it never saw during training.

Usage:
    python analyze_errors.py
"""
import pickle
import random
from collections import defaultdict

import torch

from architecture import PacmanNetwork
from data import ACTIONS, ACTION_TO_INDEX, GRID_HEIGHT, GRID_WIDTH
from data import state_to_tensor

DATASET_PATH = "datasets/pacman_dataset.pkl"
MODEL_PATH = "pacman_model.pth"
NUM_CELLS = GRID_WIDTH * GRID_HEIGHT

OPPOSITE = {"North": "South", "South": "North",
            "East": "West", "West": "East"}


def validation_states(path):
    """
    Return the (state, action) pairs of the validation mazes, with the
    same split as train.py.
    """
    with open(path, "rb") as f:
        data = pickle.load(f)
    maze_of = [str(state.getWalls()) for state, _ in data]
    mazes = sorted(set(maze_of))
    random.Random(0).shuffle(mazes)
    val_mazes = set(mazes[:len(mazes) // 5])
    return [pair for pair, m in zip(data, maze_of) if m in val_mazes]


def predict(model, state):
    """Return (predicted action, features), illegal moves masked."""
    grid, features = state_to_tensor(state)
    with torch.no_grad():
        logits = model((grid.unsqueeze(0), features.unsqueeze(0)))[0]
    logits[features[:, 0] == 0] = float("-inf")
    return ACTIONS[int(logits.argmax())], features


def situations(state, expert, features):
    """
    Describe the state with a few situations. Each one is a pair
    (question, answer), used to group the states.
    """
    legal = [a for a in ACTIONS if features[ACTION_TO_INDEX[a], 0] == 1]

    # Pacman's current direction, compared to the expert's move
    direction = state.getPacmanState().getDirection()
    if direction not in ACTIONS:
        turn = "no direction (Stop)"
    elif expert == direction:
        turn = "continues straight"
    elif expert == OPPOSITE[direction]:
        turn = "turns back"
    else:
        turn = "turns left/right"

    # Number of possible moves: corridor, junction...
    n_legal = f"{len(legal)} legal moves"

    # Distance of the nearest ghost (best legal move, in steps)
    ghost = min(features[ACTION_TO_INDEX[a], 2].item() for a in legal)
    ghost_steps = round(ghost * NUM_CELLS)
    if ghost_steps <= 2:
        danger = "ghost at <= 2 steps"
    elif ghost_steps <= 5:
        danger = "ghost at 3-5 steps"
    else:
        danger = "ghost at > 5 steps"

    # Does the expert go towards the nearest food? Is there a tie?
    food = {a: features[ACTION_TO_INDEX[a], 1].item() for a in legal}
    best_food = min(food.values())
    closest = [a for a in legal if food[a] == best_food]
    if expert not in closest:
        greedy = "expert does NOT go to nearest food"
    elif len(closest) > 1:
        greedy = "nearest food: tie between moves"
    else:
        greedy = "expert goes to nearest food (unique)"

    # Scared ghosts (after a capsule)
    scared = any(g.scaredTimer > 0 for g in state.getGhostStates())
    scared = "ghost scared" if scared else "ghost not scared"

    return [("Direction", turn), ("Legal moves", n_legal),
            ("Danger", danger), ("Food", greedy), ("Scared", scared)]


def main():
    model = PacmanNetwork()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()

    pairs = validation_states(DATASET_PATH)
    confusion = [[0] * len(ACTIONS) for _ in ACTIONS]
    # groups[question][answer] = [number of states, number of errors]
    groups = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    # Kind of error: does the network go to the nearest food instead?
    errors_greedy = 0
    errors_continue = 0
    n_errors = 0

    for state, expert in pairs:
        guess, features = predict(model, state)
        confusion[ACTION_TO_INDEX[expert]][ACTION_TO_INDEX[guess]] += 1
        wrong = guess != expert

        for question, answer in situations(state, expert, features):
            groups[question][answer][0] += 1
            groups[question][answer][1] += wrong

        if wrong:
            n_errors += 1
            food = features[:, 1]
            if food[ACTION_TO_INDEX[guess]] == food.min():
                errors_greedy += 1
            if guess == state.getPacmanState().getDirection():
                errors_continue += 1

    n = len(pairs)
    print(f"Validation: {n} states, {n_errors} errors, "
          f"accuracy {1 - n_errors / n:.1%}\n")

    print("Confusion matrix (rows = expert, columns = network):")
    print(" " * 8 + "".join(f"{a:>8}" for a in ACTIONS))
    for a, row in zip(ACTIONS, confusion):
        print(f"{a:>8}" + "".join(f"{c:>8}" for c in row))

    for question, answers in groups.items():
        print(f"\n{question}:")
        for answer, (count, wrong) in sorted(answers.items()):
            print(f"  {answer:<40} {count:>5} states ({count / n:5.1%}), "
                  f"error rate {wrong / count:5.1%}, "
                  f"{wrong / n_errors:5.1%} of all errors")

    print("\nWhen the network is wrong, its move:")
    print(f"  goes to the nearest food:    {errors_greedy / n_errors:.1%}")
    print(f"  continues in Pacman's direction: "
          f"{errors_continue / n_errors:.1%}")


if __name__ == "__main__":
    main()
