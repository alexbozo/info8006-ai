import pickle
import random

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from architecture import PacmanNetwork
from data import PacmanDataset


class Pipeline(nn.Module):
    def __init__(self, path):
        """
        Initialize your training pipeline.

        Arguments:
            path: The file path to the pickled dataset.
        """
        super().__init__()

        self.path = path
        self.dataset = PacmanDataset(self.path)

        # Hide 20% of the MAZES for validation, because the test mazes are
        # all new. The walls are different for every maze, so they give
        # each state the name of its maze.
        with open(self.path, "rb") as f:
            data = pickle.load(f)
        maze_of = [str(state.getWalls()) for state, _ in data]

        mazes = sorted(set(maze_of))  # sorted: same order at every run
        random.Random(0).shuffle(mazes)  # seed 0: same split at every run
        val_mazes = set(mazes[:len(mazes) // 5])

        train_idx = [i for i, m in enumerate(maze_of) if m not in val_mazes]
        val_idx = [i for i, m in enumerate(maze_of) if m in val_mazes]
        self.train_set = Subset(self.dataset, train_idx)
        self.val_set = Subset(self.dataset, val_idx)
        print(f"Train: {len(train_idx)} states, "
              f"validation: {len(val_idx)} states")

        self.model = PacmanNetwork()

        # 4 classes (North, South, East, West) -> cross-entropy.
        # (The MNIST example uses BCELoss because each pixel has only
        # 2 classes, black or white.)
        self.criterion = nn.CrossEntropyLoss()

        # The optimizer gets the knobs (parameters) it is allowed to turn.
        # lr = learning rate = size of each step.
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)

    def train(self):
        print("Beginning of the training of your network...")

        batch_size = 64  # flashcards per step
        epochs = 20  # maximum number of full passes over the dataset
        patience = 4  # stop after this many epochs without improvement

        loader_train = DataLoader(
            self.train_set, batch_size=batch_size, shuffle=True
        )
        loader_val = DataLoader(self.val_set, batch_size=batch_size)

        best_acc = 0.0
        epochs_without_improvement = 0

        for epoch in range(epochs):
            self.model.train()  # training mode (turns dropout on)
            losses = []
            for x, label in loader_train:
                # 1. the network guesses: 4 scores per state
                pred = self.model(x)

                # 2. how wrong it is
                loss = self.criterion(pred, label)

                # 3. compute which way to turn each knob
                self.optimizer.zero_grad()
                loss.backward()

                # 4. turn the knobs a little
                self.optimizer.step()

                losses.append(loss.item())

            mean_loss = sum(losses) / len(losses)

            # Quiz on the hidden mazes: what fraction of moves is right?
            self.model.eval()  # evaluation mode (turns dropout off)
            correct = 0
            with torch.no_grad():  # no knob turning during the quiz
                for x, label in loader_val:
                    pred = self.model(x)
                    guess = pred.argmax(dim=1)  # highest score = the guess
                    correct += (guess == label).sum().item()
            val_acc = correct / len(self.val_set)

            print(f"Epoch {epoch + 1}/{epochs}: loss = {mean_loss:.3f}, "
                  f"validation accuracy = {val_acc:.1%}")

            # Keep only the best model seen so far.
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(self.model.state_dict(), "pacman_model.pth")
                print("  -> best so far, model saved !")
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            # Early stopping: validation stopped improving, so the network
            # is only memorizing the training mazes now. Stop here.
            if epochs_without_improvement == patience:
                print(f"No improvement for {patience} epochs: stopping.")
                break

        print(f"Best validation accuracy: {best_acc:.1%}")


if __name__ == "__main__":
    pipeline = Pipeline(path="datasets/pacman_dataset.pkl")
    pipeline.train()
