"""Reproducible KMNIST denoising comparison; see README.md for commands."""

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from torch import nn
from torchvision.datasets import KMNIST


def make_model(kind):
    if kind == 'dense':
        return nn.Sequential(
            nn.Flatten(), nn.Linear(784, 256), nn.ReLU(),
            nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 256), nn.ReLU(),
            nn.Linear(256, 784), nn.Sigmoid(), nn.Unflatten(1, (1, 28, 28)),
        )
    if kind == 'conv':
        return nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(32 * 7 * 7, 64), nn.ReLU(),
            nn.Linear(64, 32 * 7 * 7), nn.ReLU(), nn.Unflatten(1, (32, 7, 7)),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 3, stride=2, padding=1, output_padding=1), nn.Sigmoid(),
        )
    raise ValueError(f'Unknown model: {kind}')


def add_noise(clean, sigma, generator=None):
    noise = torch.randn(clean.shape, dtype=clean.dtype, device=clean.device, generator=generator)
    return (clean + sigma * noise).clamp(0, 1)


def stratified_split(labels, val_per_class, seed):
    generator = torch.Generator().manual_seed(seed)
    train, val = [], []
    for label in labels.unique(sorted=True):
        indices = torch.where(labels == label)[0]
        if not 0 < val_per_class < len(indices):
            raise ValueError('Validation must leave at least one training image per class')
        indices = indices[torch.randperm(len(indices), generator=generator)]
        val.append(indices[:val_per_class])
        train.append(indices[val_per_class:])
    return torch.cat(train), torch.cat(val)


def load_splits(path, train_size, test_size):
    splits = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(splits, dict) or set(splits) != {'train', 'val', 'test'}:
        raise ValueError('Split file must contain train, val and test indices')
    for name, size in [('train', train_size), ('val', train_size), ('test', test_size)]:
        indices = splits[name]
        if (not isinstance(indices, torch.Tensor) or indices.dtype != torch.int64
                or indices.ndim != 1 or len(indices) == 0):
            raise ValueError(f'{name} indices must be a nonempty int64 vector')
        if indices.min() < 0 or indices.max() >= size or len(indices.unique()) != len(indices):
            raise ValueError(f'{name} indices are duplicated or out of range')
    combined = torch.cat([splits['train'], splits['val']]).sort().values
    if not torch.equal(combined, torch.arange(train_size)):
        raise ValueError('Train/validation must form a complete, disjoint partition')
    if not torch.equal(splits['test'].sort().values, torch.arange(test_size)):
        raise ValueError('Test indices must contain the complete official test set')
    return splits


def metrics(prediction, target):
    mse = (prediction - target).square().flatten(1).mean(1)
    # Clamp only for PSNR: exact reconstructions are reported as 120 dB, not infinity.
    psnr = -10 * torch.log10(mse.clamp_min(1e-12))
    return {'mse': mse.mean().item(), 'psnr_db': psnr.mean().item()}


@torch.no_grad()
def evaluate(model, noisy, clean, batch_size):
    model.eval()
    totals = {'mse': 0.0, 'psnr_db': 0.0}
    for start in range(0, len(clean), batch_size):
        target = clean[start:start + batch_size]
        values = metrics(model(noisy[start:start + batch_size]), target)
        for key in totals:
            totals[key] += values[key] * len(target)
    return {key: value / len(clean) for key, value in totals.items()}


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False) + '\n', encoding='utf-8')


def load_data(root, seed, smoke, split_path=None):
    # The official torchvision mirror uses HTTP; use the same files over HTTPS.
    KMNIST.mirrors = ['https://codh.rois.ac.jp/kmnist/dataset/kmnist/']
    training = KMNIST(root, train=True, download=True)
    testing = KMNIST(root, train=False, download=True)
    if len(training) != 60000 or len(testing) != 10000:
        raise ValueError('Unexpected KMNIST sizes')
    if training.data.shape[1:] != (28, 28) or testing.data.shape[1:] != (28, 28):
        raise ValueError('Unexpected KMNIST image shape')
    if training.targets.bincount(minlength=10).tolist() != [6000] * 10:
        raise ValueError('Unexpected KMNIST training class counts')
    if testing.targets.bincount(minlength=10).tolist() != [1000] * 10:
        raise ValueError('Unexpected KMNIST test class counts')
    if split_path is None:
        train_indices, val_indices = stratified_split(training.targets, 1000, seed)
        test_indices = torch.arange(len(testing))
    else:
        splits = load_splits(split_path, len(training), len(testing))
        train_indices, val_indices, test_indices = [splits[k] for k in ('train', 'val', 'test')]
        if (len(train_indices) != 50000 or len(val_indices) != 10000
                or training.targets[val_indices].bincount(minlength=10).tolist() != [1000] * 10):
            raise ValueError('Expected a stratified 50000/10000 training/validation split')
    if smoke:
        train_indices = torch.cat([train_indices[training.targets[train_indices] == c][:100] for c in range(10)])
        val_indices = torch.cat([val_indices[training.targets[val_indices] == c][:20] for c in range(10)])
        test_indices = torch.cat([test_indices[testing.targets[test_indices] == c][:20] for c in range(10)])
    clean = [
        training.data[train_indices].unsqueeze(1).float() / 255,
        training.data[val_indices].unsqueeze(1).float() / 255,
        testing.data[test_indices].unsqueeze(1).float() / 255,
    ]
    return clean, testing.targets[test_indices], {
        'train': train_indices, 'val': val_indices, 'test': test_indices,
    }


def train_model(kind, train, val_noisy, val_clean, args, output, device):
    torch.manual_seed(args.seed)
    model = make_model(kind).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    generator = torch.Generator(device=device).manual_seed(args.seed + 3)
    best, stale, best_epoch = float('inf'), 0, 0
    history = []
    if device.type == 'cuda':
        torch.cuda.synchronize()
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(train), device=device, generator=generator)
        loss_sum = torch.zeros((), device=device)
        for start in range(0, len(train), args.batch_size):
            clean = train[order[start:start + args.batch_size]]
            noisy = add_noise(clean, args.sigma, generator)
            optimizer.zero_grad(set_to_none=True)
            loss = (model(noisy) - clean).square().mean()
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * len(clean)
        train_mse = loss_sum.item() / len(train)
        val = evaluate(model, val_noisy, val_clean, args.batch_size)
        if not np.isfinite(train_mse) or not np.isfinite(val['mse']):
            raise ValueError('Non-finite training/validation loss')
        record = {'epoch': epoch, 'train_mse': train_mse, 'val_mse': val['mse'], 'val_psnr_db': val['psnr_db']}
        history.append(record)
        print(f'{kind} epoch={epoch} train_mse={train_mse:.6f} val_mse={val["mse"]:.6f}', flush=True)
        if val['mse'] < best:
            best, stale, best_epoch = val['mse'], 0, epoch
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, output / f'{kind}.pt')
        else:
            stale += 1
            if stale >= 2:
                break
    if device.type == 'cuda':
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    model.load_state_dict(torch.load(output / f'{kind}.pt', map_location=device, weights_only=True))
    save_json(output / f'{kind}_history.json', history)
    return model, {'parameters': sum(p.numel() for p in model.parameters()),
                   'best_epoch': best_epoch, 'epochs_run': len(history),
                   'best_val_mse': best, 'training_seconds': seconds}


@torch.no_grad()
def save_figures(models, clean, noisy, labels, output):
    selected = torch.tensor([torch.where(labels == c)[0][0] for c in range(6)], device=clean.device)
    originals, corrupted = clean[selected], noisy[selected]
    rows = [originals, corrupted] + [models[k](corrupted) for k in ('dense', 'conv')]
    names = ['Original', 'Noisy', 'Dense', 'Convolutional']
    fig, axes = plt.subplots(4, 6, figsize=(9, 6), constrained_layout=True)
    for row, images in enumerate(rows):
        for col, image in enumerate(images.cpu()):
            axes[row, col].imshow(image.squeeze().numpy(), cmap='gray', vmin=0, vmax=1)
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if col == 0:
                axes[row, col].set_ylabel(names[row])
            if row == 0:
                axes[row, col].set_title(KMNIST.classes[col])
    fig.savefig(output / 'reconstructions.png', dpi=200)
    fig.savefig(output / 'reconstructions.pdf')
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3), constrained_layout=True)
    for ax, kind in zip(axes, ('dense', 'conv')):
        history = json.loads((output / f'{kind}_history.json').read_text())
        epochs = [r['epoch'] for r in history]
        ax.plot(epochs, [r['train_mse'] for r in history], label='Train')
        ax.plot(epochs, [r['val_mse'] for r in history], label='Validation')
        ax.set(title=kind, xlabel='Epoch', ylabel='MSE')
        ax.legend()
    fig.savefig(output / 'learning_curves.png', dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    project = Path(__file__).resolve().parent.parent
    parser.add_argument('--data', type=Path, default=project / 'data')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--splits', type=Path, help='Load the exact saved full-dataset split indices')
    parser.add_argument('--sigma', type=float, default=0.2)
    parser.add_argument('--smoke', action='store_true', help='Small pipeline check, not paper results')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not np.isfinite(args.sigma) or args.sigma < 0:
        parser.error('epochs/batch-size must be positive and sigma finite and nonnegative')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Output directory must be new or empty; existing results are not overwritten')
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available()
                          else 'cpu' if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA requested but unavailable')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    print(f'PyTorch={torch.__version__} device={device} smoke={args.smoke}', flush=True)
    clean, labels, splits = load_data(args.data, args.seed, args.smoke, args.splits)
    # Fixed CPU noise is shared by both models and preserved across CPU/GPU runs.
    val_noisy = add_noise(clean[1], args.sigma, torch.Generator().manual_seed(args.seed + 1)).to(device)
    test_noisy = add_noise(clean[2], args.sigma, torch.Generator().manual_seed(args.seed + 2)).to(device)
    train, val_clean, test_clean = [x.to(device) for x in clean]
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(splits, args.output / 'split_indices.pt')
    configuration = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    configuration.update({
        'python': sys.version, 'platform': platform.platform(), 'torch': torch.__version__,
        'numpy': np.__version__, 'torchvision': torchvision.__version__,
        'matplotlib': matplotlib.__version__, 'cuda': torch.version.cuda, 'device_used': str(device),
        'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'train_size': len(train), 'val_size': len(val_clean), 'test_size': len(test_clean),
        'learning_rate': 1e-3, 'latent_dimensions': 64, 'early_stopping_patience': 2,
        'psnr_mse_floor': 1e-12,
        'splits_sha256': hashlib.sha256(args.splits.read_bytes()).hexdigest() if args.splits else None,
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'dataset': 'KMNIST', 'dataset_source': KMNIST.mirrors[0],
        'raw_md5': {name: hashlib.md5((args.data / 'KMNIST' / 'raw' / name).read_bytes()).hexdigest()
                    for name, _ in KMNIST.resources},
    })
    save_json(args.output / 'config.json', configuration)
    models, results = {}, {'noisy_input': evaluate(nn.Identity(), test_noisy, test_clean, args.batch_size)}
    for kind in ('dense', 'conv'):
        models[kind], info = train_model(kind, train, val_noisy, val_clean, args, args.output, device)
        results[kind] = {**info, **evaluate(models[kind], test_noisy, test_clean, args.batch_size)}
    save_json(args.output / 'metrics.json', results)
    with (args.output / 'metrics.csv').open('w', newline='', encoding='utf-8') as file:
        fields = ['model', 'mse', 'psnr_db', 'parameters', 'best_epoch', 'epochs_run', 'training_seconds']
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for name, values in results.items():
            writer.writerow({'model': name, **values})
    save_figures(models, test_clean, test_noisy, labels, args.output)
    print(json.dumps(results, indent=2), flush=True)
    print(f'Results: {args.output.resolve()}', flush=True)


if __name__ == '__main__':
    main()
