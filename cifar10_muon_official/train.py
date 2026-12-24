"""Paired CIFAR-10 optimizer experiment. See README.md."""
import argparse
import csv
import json
import math
import time
from pathlib import Path

METHODS = ("sgd", "adamw", "muon")
RATES = {"sgd": (0.01, 0.03, 0.1, 0.3),
         "adamw": (0.0003, 0.001, 0.003, 0.01),
         "muon": (0.0003, 0.001, 0.003, 0.01)}
TUNE_SEED = 121
TEST_SEEDS = (221, 222, 223)
FIELDS = ("epoch", "step", "train_loss", "val_accuracy", "elapsed_seconds")


def main(args):
    import torch
    from torch import nn
    from torch.nn.utils import parametrize
    from torch.utils.data import DataLoader, Subset

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable in the active PyTorch environment.")
    if not hasattr(torch.optim, "Muon"):
        raise SystemExit(f"torch.optim.Muon is unavailable in PyTorch {torch.__version__}.")

    class ConvWeightShape(nn.Module):
        def __init__(self, shape):
            super().__init__()
            self.shape = shape

        def forward(self, weight):
            return weight.reshape(self.shape)

        def right_inverse(self, weight):
            return weight.flatten(1)

    def flatten_conv_weight(conv):
        parametrize.register_parametrization(conv, "weight", ConvWeightShape(conv.weight.shape),
                                             unsafe=True)
        return conv.parametrizations.weight.original

    def muon_optimizer(weights, lr):
        return torch.optim.Muon(weights, lr=lr, momentum=.95, nesterov=True,
                                ns_steps=5, adjust_lr_fn="match_rms_adamw", weight_decay=0)

    if args.mode == "probe":
        conv = nn.Conv2d(3, 8, 3, padding=1, bias=False).to(device)
        weight = flatten_conv_weight(conv)
        before = weight.detach().clone()
        optimizer = muon_optimizer([weight], .003)
        conv(torch.randn(2, 3, 16, 16, device=device)).square().mean().backward()
        optimizer.step()
        if not torch.isfinite(weight).all() or torch.equal(before, weight):
            raise RuntimeError("Official Muon probe did not produce a finite nonzero update.")
        print(f"Official Muon updated a convolution on {device}, PyTorch {torch.__version__}.")
        return

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    from torchvision import datasets, transforms

    transform = transforms.Normalize((.4914, .4822, .4465), (.247, .2435, .2616))
    evaluation = transforms.Compose([transforms.ToTensor(), transform])
    augmentation = transforms.Compose([transforms.RandomCrop(32, padding=4),
                                       transforms.RandomHorizontalFlip(),
                                       transforms.ToTensor(), transform])
    source = datasets.CIFAR10(args.data, train=True, transform=augmentation,
                              download=args.download)
    valid_source = datasets.CIFAR10(args.data, train=True, transform=evaluation)
    split = torch.randperm(50_000, generator=torch.Generator().manual_seed(17)).tolist()
    train_ids = split[5000:]
    val_ids = split[:5000]
    if args.mode == "smoke":
        train_ids, val_ids = train_ids[:128], val_ids[:128]
    train, valid = Subset(source, train_ids), Subset(valid_source, val_ids)
    test = (datasets.CIFAR10(args.data, train=False, transform=evaluation)
            if args.mode == "final" else None)

    def evaluate(model, loader):
        model.eval()
        correct = torch.zeros((), device=device, dtype=torch.long)
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                correct += (model(x).argmax(1) == y).sum()
        return correct.item() / len(loader.dataset)

    def run(method, lr, seed, epochs):
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        folder = args.out / args.mode / f"{method}_{seed}_{lr:g}"
        folder.mkdir(parents=True, exist_ok=True)
        loader_options = {"batch_size": args.batch, "num_workers": args.workers,
                          "pin_memory": device.type == "cuda",
                          "persistent_workers": args.workers > 0}
        loader = DataLoader(train, shuffle=True, **loader_options,
                            generator=torch.Generator().manual_seed(seed))
        val_loader = DataLoader(valid, **loader_options)
        convs = [nn.Conv2d(a, b, 3, padding=1, bias=False)
                 for a, b in [(3, 32), (32, 64), (64, 128)]]
        layers = [layer for conv in convs for layer in
                  (conv, nn.BatchNorm2d(conv.out_channels), nn.ReLU(), nn.MaxPool2d(2))]
        model = nn.Sequential(*layers, nn.Flatten(), nn.Linear(128 * 4 * 4, 10)).to(device)
        conv_weights = [flatten_conv_weight(conv) for conv in convs]
        muon = muon_optimizer(conv_weights, lr) if method == "muon" else None
        if method == "sgd":
            optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=.9)
            group_rates = [lr]
        else:
            conv_ids = {id(w) for w in conv_weights}
            rest = [p for p in model.parameters() if id(p) not in conv_ids]
            groups = [{"params": rest}]
            group_rates = [args.aux_lr]
            if method == "adamw":
                groups.append({"params": conv_weights})
                group_rates.append(lr)
            optimizer = torch.optim.AdamW(groups, lr=args.aux_lr, weight_decay=0)
        criterion = nn.CrossEntropyLoss()
        step = 0
        best = -1.0
        started = time.perf_counter()
        with (folder / "history.csv").open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(FIELDS)
            for epoch in range(epochs):
                model.train()
                factor = .5 * (1 + math.cos(math.pi * epoch / epochs))
                for group, group_lr in zip(optimizer.param_groups, group_rates):
                    group["lr"] = group_lr * factor
                if muon is not None:
                    muon.param_groups[0]["lr"] = lr * factor
                loss_sum = torch.zeros((), device=device)
                for x, y in loader:
                    x, y = x.to(device), y.to(device)
                    model.zero_grad(set_to_none=True)
                    loss = criterion(model(x), y)
                    loss.backward()
                    optimizer.step()
                    if muon is not None:
                        muon.step()
                    loss_sum += loss.detach() * len(y)
                    step += 1
                accuracy = evaluate(model, val_loader)
                elapsed = time.perf_counter() - started
                row = (epoch + 1, step, loss_sum.item() / len(train), accuracy, elapsed)
                writer.writerow(row)
                out.flush()
                print(method, lr, seed, row, flush=True)
                best = max(best, accuracy)
        result = {"method": method, "lr": lr, "seed": seed, "epochs": epochs,
                  "best_val_accuracy": best, "final_val_accuracy": accuracy,
                  "device": str(device), "torch": torch.__version__,
                  "optimizer": "torch.optim.Muon + AdamW" if muon is not None else type(optimizer).__name__,
                  "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                  "batch": args.batch, "workers": args.workers}
        if test is not None:
            result["test_accuracy"] = evaluate(model, DataLoader(test, **loader_options))
            torch.save(model.state_dict(), folder / "final.pt")
        (folder / "metrics.json").write_text(json.dumps(result, indent=2))
        return accuracy

    if args.mode == "tune":
        selected = {}
        for method in ("adamw", "sgd", "muon"):
            selected[method] = max(RATES[method],
                                   key=lambda lr: run(method, lr, TUNE_SEED, args.epochs))
        (args.out / "selected.json").write_text(json.dumps({**selected, "aux_lr": args.aux_lr}, indent=2))
        print("Selected learning rates:", selected)
    elif args.mode == "final":
        selected = json.loads((args.out / "selected.json").read_text())
        args.aux_lr = selected["aux_lr"]
        for seed in TEST_SEEDS:
            for method in METHODS:
                run(method, selected[method], seed, args.epochs)
    else:
        for method in METHODS:
            run(method, RATES[method][2], TUNE_SEED, 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("probe", "smoke", "pilot", "tune", "final"))
    parser.add_argument("--data", default="./data")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("runs_official"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--aux-lr", type=float, default=.003)
    args = parser.parse_args()
    if min(args.epochs, args.batch) < 1 or args.workers < 0:
        parser.error("epochs and batch must be positive; workers must be nonnegative")
    main(args)
