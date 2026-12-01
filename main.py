"""Train and evaluate a CNN on handwritten digits using PyTorch."""
import argparse
import csv
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class DigitNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(128, 10))

    def forward(self, images):
        return self.layers(images)


def load_data(args):
    if args.dataset == 'mnist':
        from torchvision import datasets, transforms
        transform = transforms.ToTensor()
        return (datasets.MNIST(args.data, train=True, download=True, transform=transform),
                datasets.MNIST(args.data, train=False, download=True, transform=transform))
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    data = load_digits()
    x = torch.tensor(data.images[:, None] / 16, dtype=torch.float32)
    y = torch.tensor(data.target, dtype=torch.long)
    train, test = train_test_split(range(len(y)), test_size=.2, random_state=args.seed,
                                   stratify=data.target)
    return TensorDataset(x[train], y[train]), TensorDataset(x[test], y[test])


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--dataset', choices=['mnist', 'digits'], default='mnist')
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--data', default='data')
    p.add_argument('--output', default='results')
    args = p.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.lr <= 0:
        p.error('epochs, batch size and learning rate must be positive')
    if args.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable; use a CUDA-enabled PyTorch environment or --device cpu for a smoke test only.')
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == 'cpu':
        torch.set_num_threads(min(4, torch.get_num_threads()))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    train, test = load_data(args)
    loaders = [DataLoader(d, batch_size=args.batch_size, shuffle=i == 0,
                          pin_memory=device.type == 'cuda', num_workers=0)
               for i, d in enumerate((train, test))]
    model = DigitNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    info = dict(vars(args), torch_version=torch.__version__, cuda_version=torch.version.cuda,
                hardware=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
                train_samples=len(train), test_samples=len(test))
    print(json.dumps(info, indent=2), flush=True)
    rows = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        sync(device)
        start = time.perf_counter()
        loss_sum = correct = count = 0
        for x, y in loaders[0]:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * y.numel()
            correct += (logits.argmax(1) == y).sum().item()
            count += y.numel()
        sync(device)
        elapsed = time.perf_counter() - start
        model.eval()
        actual, predicted = [], []
        with torch.inference_mode():
            for x, y in loaders[1]:
                predicted.extend(model(x.to(device)).argmax(1).cpu().tolist())
                actual.extend(y.tolist())
        acc = sum(a == b for a, b in zip(actual, predicted)) / len(actual)
        row = dict(epoch=epoch, train_loss=loss_sum/count, train_accuracy=correct/count,
                   test_accuracy=acc, train_seconds=elapsed, samples_per_second=count/elapsed)
        rows.append(row)
        print(json.dumps(row), flush=True)
    with (out/'metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    with (out/'predictions.csv').open('w', newline='') as f:
        writer = csv.writer(f); writer.writerow(['index','actual','predicted'])
        writer.writerows((i,a,b) for i,(a,b) in enumerate(zip(actual,predicted)))
    (out/'run_info.json').write_text(json.dumps(info, indent=2))
    torch.save(model.state_dict(), out/'model.pt')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot([r['epoch'] for r in rows], [r['train_loss'] for r in rows], 'o-'); ax[0].set(title='Training loss', xlabel='Epoch')
    ax[1].plot([r['epoch'] for r in rows], [r['test_accuracy'] for r in rows], 'o-'); ax[1].set(title='Test accuracy', xlabel='Epoch', ylim=(0,1))
    fig.tight_layout(); fig.savefig(out/'learning_curves.png'); plt.close(fig)
    fig, axes = plt.subplots(3, 4, figsize=(9, 7))
    for i, ax in enumerate(axes.flat):
        x, y = test[i]; ax.imshow(x.squeeze(), cmap='gray'); ax.set_title(f'True {actual[i]} / Pred {predicted[i]}'); ax.axis('off')
    fig.tight_layout(); fig.savefig(out/'sample_predictions.png'); plt.close(fig)
    print(f'Completed on {device}; artifacts saved to {out}', flush=True)


if __name__ == '__main__':
    main()
