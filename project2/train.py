import pickle
import random

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from architecture import PacmanNetwork, PacmanEnsemble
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

        # 4 classes (North, South, East, West) -> cross-entropy loss
        # (BCELoss would only fit a problem with 2 classes).
        self.criterion = nn.CrossEntropyLoss()

    def train(self, seed):
        """
        Train one new network on the training mazes, with early stopping
        on the validation mazes.

        Arguments:
            seed: random seed of the initial weights. A different seed
                gives a different network (useful for the ensemble).

        Returns:
            The network at its best validation epoch.
        """
        print("Training a new network...")

        # Fresh network, optimizer and scheduler at every call, so each
        # network of the ensemble starts from scratch.
        torch.manual_seed(seed)
        self.model = PacmanNetwork()

        # AdamW updates the weights of the network.
        # lr = learning rate = size of each update step.
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)

        # When the validation accuracy stops improving for 2 epochs, halve
        # the learning rate: smaller steps to fine-tune the network.
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="max", factor=0.5, patience=2
        )

        batch_size = 64  # states per update step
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
                # 1. forward pass: 4 scores per state
                pred = self.model(x)

                # 2. loss: how far the scores are from the expert's move
                loss = self.criterion(pred, label)

                # 3. backward pass: gradient of the loss for each weight
                self.optimizer.zero_grad()
                loss.backward()

                # 4. update the weights a little
                self.optimizer.step()

                losses.append(loss.item())

            mean_loss = sum(losses) / len(losses)

            # Validation: fraction of the moves predicted like the expert.
            self.model.eval()  # evaluation mode (turns dropout off)
            correct = 0
            with torch.no_grad():  # no gradient needed to evaluate
                for x, label in loader_val:
                    pred = self.model(x)
                    guess = pred.argmax(dim=1)  # highest score = prediction
                    correct += (guess == label).sum().item()
            val_acc = correct / len(self.val_set)
            self.scheduler.step(val_acc)  # may reduce the learning rate

            lr = self.optimizer.param_groups[0]["lr"]
            print(f"Epoch {epoch + 1}/{epochs}: loss = {mean_loss:.3f}, "
                  f"validation accuracy = {val_acc:.1%}, lr = {lr}")

            # Keep only the best model seen so far.
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(self.model.state_dict(), "pacman_model.pth")
                print("  -> best so far, model saved")
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            # Early stopping: validation stopped improving, so the network
            # is only memorizing the training mazes now. Stop here.
            if epochs_without_improvement == patience:
                print(f"No improvement for {patience} epochs: stopping.")
                break

        print(f"Best validation accuracy: {best_acc:.1%}")

        # Give back the BEST network, not the last one (which already
        # started to memorize the training mazes).
        self.model.load_state_dict(torch.load("pacman_model.pth"))
        return self.model

    def evaluate(self, model):
        """
        Measure a model on the validation mazes.

        Arguments:
            model: a network or an ensemble.

        Returns:
            The fraction of the validation moves predicted like the expert.
        """
        loader_val = DataLoader(self.val_set, batch_size=64)
        model.eval()
        correct = 0
        with torch.no_grad():
            for x, label in loader_val:
                guess = model(x).argmax(dim=1)
                correct += (guess == label).sum().item()
        return correct / len(self.val_set)

    def train_final(self, seed, epochs=5):
        """
        Train one new network on ALL the mazes (validation included) for
        a fixed number of epochs, chosen thanks to the validation runs
        (the best epochs were 3, 5 and 8). 25% more mazes to learn from,
        but no validation left to measure it.

        Arguments:
            seed: random seed of the initial weights.
            epochs: number of full passes over the dataset.

        Returns:
            The trained network.
        """
        print(f"Final training on all the mazes (seed {seed})...")
        torch.manual_seed(seed)
        model = PacmanNetwork()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        loader = DataLoader(self.dataset, batch_size=64, shuffle=True)

        for epoch in range(epochs):
            model.train()
            losses = []
            for x, label in loader:
                loss = self.criterion(model(x), label)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            print(f"Epoch {epoch + 1}/{epochs}: "
                  f"loss = {sum(losses) / len(losses):.3f}")
        return model


if __name__ == "__main__":
    pipeline = Pipeline(path="datasets/pacman_dataset.pkl")

    # Train 3 networks from different random starts.
    members = []
    for seed in range(3):
        print(f"\n=== Network {seed + 1}/3 (seed {seed}) ===")
        model = pipeline.train(seed)
        print(f"Network {seed + 1}: {pipeline.evaluate(model):.1%}")
        members.append(model)

    # Put them together in one ensemble.
    ensemble = PacmanEnsemble(n_models=3)
    ensemble.models = nn.ModuleList(members)

    # Measure the ensemble (validation mazes were never trained on).
    print(f"\nEnsemble: {pipeline.evaluate(ensemble):.1%}")

    # Final model: same recipe, but trained on ALL the mazes.
    final = PacmanEnsemble(n_models=3)
    final.models = nn.ModuleList(
        [pipeline.train_final(seed) for seed in range(3)]
    )
    torch.save(final.state_dict(), "pacman_model.pth")
    print("Final ensemble (all mazes) saved in pacman_model.pth")
