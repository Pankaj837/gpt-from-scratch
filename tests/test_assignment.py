import matplotlib
import torch
from torch.utils.data import DataLoader, TensorDataset

import Assignment as a

matplotlib.use("Agg")


def fake_digits(n=200, seed=0):
    """Ten easily separable 'digits': class k lights up row band k of a 28x28 image."""
    gen = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, 10, (n,), generator=gen)
    images = torch.rand(n, 1, 28, 28, generator=gen) * 0.1
    for i, k in enumerate(labels.tolist()):
        images[i, 0, 2 * k : 2 * k + 3] += 1.0
    return TensorDataset(images, labels)


def test_model_output_shape():
    assert a.DigitRecognizer()(torch.zeros(5, 1, 28, 28)).shape == (5, 10)


def test_training_and_evaluation_on_synthetic_digits():
    torch.manual_seed(0)
    ds = fake_digits()
    loader = DataLoader(ds, batch_size=20, shuffle=True)
    model = a.DigitRecognizer()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.CrossEntropyLoss()
    before = a.evaluate(model, DataLoader(ds, batch_size=50), "cpu")
    losses = [a.train_one_epoch(model, loader, criterion, opt, "cpu") for _ in range(5)]
    assert losses[-1] < losses[0]
    assert a.evaluate(model, DataLoader(ds, batch_size=50), "cpu") == 100.0 > before


def test_visualize_predictions_saves_figure(tmp_path):
    out = tmp_path / "preds.png"
    a.visualize_predictions(a.DigitRecognizer(), fake_digits(20), "cpu", num_images=4, save_path=str(out))
    assert out.stat().st_size > 0
