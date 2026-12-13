"""MNIST digit recognition with a fully connected network (784 -> 256 -> 128 -> 10).

    python Assignment.py                      # 10 epochs, then show 10 sample predictions
    python Assignment.py --no-plot            # headless: skip the prediction figure
    python Assignment.py --save-plot preds.png

MNIST is downloaded to ./data (git-ignored) on the first run.
"""

import argparse
import random

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms


class DigitRecognizer(nn.Module):
    """A simple feedforward neural network for digit recognition."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.view(-1, 28 * 28)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def train_one_epoch(model, loader, criterion, optimizer, device):
    """One pass over `loader`; returns the mean training loss."""
    model.train()
    total_loss, n = 0.0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        n += labels.size(0)
    return total_loss / n


@torch.no_grad()
def evaluate(model, loader, device):
    """Accuracy (%) of `model` on `loader`."""
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        predicted = model(images).argmax(dim=1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    return 100 * correct / total


def visualize_predictions(model, test_set, device, num_images=10, save_path=None):
    """Show (or save) `num_images` random test digits with predicted and true labels."""
    import matplotlib.pyplot as plt

    model.eval()
    indices = random.sample(range(len(test_set)), num_images)
    plt.figure(figsize=(20, 4))

    for i, idx in enumerate(indices):
        image, true_label = test_set[idx]
        with torch.no_grad():
            pred_label = model(image.unsqueeze(0).to(device)).argmax(dim=1).item()
        plt.subplot(1, num_images, i + 1)
        plt.imshow(image.squeeze().cpu().numpy(), cmap="gray")
        plt.axis("off")
        color = "green" if pred_label == true_label else "red"
        plt.title(f"Pred: {pred_label}\nTrue: {true_label}", color=color)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        print(f"Saved predictions figure to {save_path}")
    else:
        plt.show()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train a fully connected MNIST classifier.")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=100)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--seed", type=int, default=0)
    plot = ap.add_mutually_exclusive_group()
    plot.add_argument("--no-plot", action="store_true", help="skip the sample-predictions figure")
    plot.add_argument("--save-plot", metavar="PATH", help="save the figure instead of showing it")
    args = ap.parse_args(argv)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Device configuration for training (CPU or GPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Data Loading: Download and prepare the MNIST dataset
    transform = transforms.Compose([transforms.ToTensor()])
    train_val_set = torchvision.datasets.MNIST(root=args.data_dir, train=True, download=True, transform=transform)
    test_set = torchvision.datasets.MNIST(root=args.data_dir, train=False, download=True, transform=transform)

    # Split the 60k training images into training (50k) and validation (10k) sets
    split_gen = torch.Generator().manual_seed(args.seed)
    train_set, val_set = torch.utils.data.random_split(train_val_set, [50000, 10000], generator=split_gen)

    train_loader = torch.utils.data.DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    model = DigitRecognizer().to(device)

    # Training Configuration
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    print("Training started...\n")
    for epoch in range(args.epochs):
        train_one_epoch(model, train_loader, criterion, optimizer, device)
        accuracy = evaluate(model, val_loader, device)
        print(f"Epoch [{epoch + 1}/{args.epochs}], Validation Accuracy: {accuracy:.2f}%")

    # Final Testing on unseen test data
    test_accuracy = evaluate(model, test_loader, device)
    print(f"\nFinal Test Accuracy: {test_accuracy:.2f}%")

    if not args.no_plot:
        print("\nSample predictions:")
        visualize_predictions(model, test_set, device, save_path=args.save_plot)
    return test_accuracy


if __name__ == "__main__":
    main()

# ------------------ Brief Report ------------------
# Model Architecture:
# This digit recognizer is a simple feedforward neural network with three fully connected layers.
# The input layer flattens the 28x28 pixel MNIST images. Two hidden layers with 256 and 128 neurons
# use ReLU activation to introduce non-linearity, followed by an output layer with 10 neurons for classification.
#
# Training Process:
# The model was trained using the Adam optimizer and CrossEntropyLoss for 10 epochs.
# Each epoch included both a training phase and a validation phase. Validation accuracy was printed after every epoch
# to monitor progress and prevent overfitting.
#
# Performance:
# After 10 epochs, the model achieved a test accuracy in the range of 97-98%, which is strong for a fully connected
# network on MNIST.
# The model quickly learned to classify most digits correctly, though it sometimes misclassifies ambiguous or poorly
# written digits.
#
# Experimentation and Observations:
# - Increasing the number of hidden layers and training epochs improved accuracy compared to a single-layer network.
# - Batch size of 100 provided a good balance between speed and stability.
# - Visualizing predictions helped identify which digits the model struggled with, typically those that are hard to
#   distinguish even for humans.
# - The model is efficient and easy to train, making it a good starting point for digit recognition tasks.
#
# Overall, the assignment demonstrates the effectiveness of simple neural networks for image classification and the
# importance of experimentation in deep learning.
