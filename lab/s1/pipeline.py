"""Section 1 · the pipeline you optimise.

This file trains ResNet-18 for one epoch on 10k parcel-sized images and then
serves batched predictions. It is correct, and it is slow ON PURPOSE in
several places. Do not guess which: profile first (`python run.py s1 profile`),
name the bottleneck, change ONE thing, re-measure (`python run.py s1 bench --tag ...`).

Contract with the frozen benchmark (lab/s1/bench.py) — keep these names:
    build_model() -> nn.Module
    make_optimizer(model) -> torch.optim.Optimizer
    train_loader() / infer_loader() -> iterable of (x, y)   x: uint8 or float, any layout
    train_one_epoch(model, opt, loader, device) -> list[float]  (per-step losses)
    prepare_for_inference(model, device) -> nn.Module
    infer_step(model, x_on_device) -> logits   (x already moved by the bench)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image

from lab.common import DATA

IMAGE_SIZE = 64          # the camera crop size used at the sorting station
BATCH_SIZE = 16
INFER_BATCH = 256       # inference has no loss guard on batch size; small batches leave the T4 idle between launches
NUM_WORKERS = 0
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)


class ParcelImages(torch.utils.data.Dataset):
    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        self.y = d[f"y_{split}"]
        # resize once with the same PIL bilinear as the reference, keep uint8 CHW (4x less to copy than float32)
        x = np.stack([np.asarray(Image.fromarray(im).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR))
                      for im in d[f"x_{split}"]])
        self.x = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], int(self.y[i])


_NORM: dict = {}


def _normalize(x):
    """uint8 CHW batch -> normalized float on x's device; same math as ToTensor + Normalize."""
    if x.dtype != torch.uint8:
        return x
    if x.device not in _NORM:
        _NORM[x.device] = (torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1) * 255,
                           torch.tensor(STD, device=x.device).view(1, 3, 1, 1) * 255)
    mean, std = _NORM[x.device]
    return (x.float() - mean) / std


def build_model() -> torch.nn.Module:
    m = torchvision.models.resnet18(num_classes=10)
    # normalize on the GPU inside forward: keeps state_dict plain resnet18 and the frozen profile loop working
    m.register_forward_pre_hook(lambda mod, args: (_normalize(args[0]),) + args[1:])
    return m


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)


def train_loader():
    return torch.utils.data.DataLoader(ParcelImages("train"), batch_size=BATCH_SIZE,
                                       shuffle=True, num_workers=NUM_WORKERS)


def infer_loader():
    return torch.utils.data.DataLoader(ParcelImages("test"), batch_size=INFER_BATCH,
                                       shuffle=False, num_workers=NUM_WORKERS)


GRAPH_WARMUP = 3  # eager steps (real batches) before capture: cudnn autotune + optimizer state must exist first


def train_one_epoch(model, opt, loader, device) -> list[float]:
    model.train()
    losses = []
    # fp32 on purpose: at batch 16 the step is launch-bound (~14 ms for ~1 ms of math), so AMP's extra cast kernels made it slower
    # (bench_amp: 1,033 vs 1,158 img/s). One CUDA graph per step replays ~300 kernel launches as a single launch instead.
    graph = device.type == "cuda"
    if graph:
        torch.backends.cudnn.benchmark = True
    g = static_x = static_y = static_loss = None
    for step, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        if graph and g is None and step >= GRAPH_WARMUP:
            static_x, static_y = x.clone(), y.clone()
            g = torch.cuda.CUDAGraph()
            torch.cuda.synchronize()
            opt.zero_grad(set_to_none=True)
            with torch.cuda.graph(g):  # capture only records kernels, so this batch is trained by the replay below
                static_loss = F.cross_entropy(model(static_x), static_y)
                static_loss.backward()
                opt.step()
        if g is not None and x.shape == static_x.shape:
            static_x.copy_(x); static_y.copy_(y)
            g.replay()
            losses.append(static_loss.clone())  # stay on GPU: .item() every step forces CPU to wait for the GPU
        else:
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
            del loss  # a live loss keeps its autograd graph, whose nodes hold the default stream and break the capture
        if step % 100 == 0:
            print(f"  step {step:4d}  loss {torch.stack(losses[-100:]).mean().item():.3f}")
    return torch.stack(losses).float().cpu().tolist()


def prepare_for_inference(model, device):
    return model.to(device).eval()


@torch.no_grad()
def infer_step(model, x):
    with torch.autocast(x.device.type, dtype=torch.float16, enabled=x.device.type == "cuda"):
        return model(x)
