#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from datetime import datetime, timezone

import torch
import torch.nn as nn
import torchvision
from torchvision import transforms

DATA_DIR = "/data"
IMAGE_SIZE = 224
LR = 0.1
LOG_INTERVAL = 20
CKPT_INTERVAL = 200
WORKERS = min(8, os.cpu_count() or 1)
WORKLOAD_ID = os.environ.get("WORKLOAD_ID", "")

STOP = False


def emit(event: str, **fields) -> None:
    record = {"event": event, "t": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), **fields}
    print(json.dumps(record), flush=True)


def on_sigterm(signum, frame) -> None:
    global STOP
    STOP = True


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp16")
    ap.add_argument("--ckpt-dir", default="", help="체크포인트 위치. 체크포인트가 있으면 이어서 학습")
    return ap.parse_args()


def make_loader(batch_size: int):
    # MNIST 28x28 흑백을 resnet50 입력 형태(3채널, 224x224)로 바꿈
    tf = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize([0.1307] * 3, [0.3081] * 3),
    ])
    dataset = torchvision.datasets.MNIST(DATA_DIR, train=True, transform=tf, download=False)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True, drop_last=True,
        num_workers=WORKERS, pin_memory=True, persistent_workers=WORKERS > 0,
    )
    return loader, len(dataset.classes), len(dataset)


def batches(loader, device: torch.device):
    while True:
        for x, y in loader:
            yield x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def save_checkpoint(path_dir: str, step: int, model, optimizer, scheduler, scaler) -> str:
    os.makedirs(path_dir, exist_ok=True)
    path = os.path.join(path_dir, "last.pt")
    tmp = path + ".tmp"
    torch.save({
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
    }, tmp)
    os.replace(tmp, path)
    return path


def main() -> int:
    args = parse_args()
    signal.signal(signal.SIGTERM, on_sigterm)
    torch.manual_seed(0)

    if not torch.cuda.is_available():
        emit("error", message="CUDA device not available")
        return 1
    device = torch.device("cuda")
    try:
        torch.zeros(1, device=device)
    except RuntimeError as exc:
        emit("error", message=f"CUDA device unusable (busy, exclusive mode, or MIG enabled): {exc}")
        return 1
    torch.backends.cudnn.benchmark = True

    try:
        loader, num_classes, num_samples = make_loader(args.batch_size)
    except RuntimeError as exc:
        emit("error", message=f"MNIST not found under {DATA_DIR}: {exc}")
        return 1

    model = torchvision.models.resnet50(num_classes=num_classes).to(device).to(memory_format=torch.channels_last)
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.max_steps)
    criterion = nn.CrossEntropyLoss()
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(args.precision)
    scaler = torch.amp.GradScaler("cuda", enabled=args.precision == "fp16")

    start_step = 0
    ckpt_path = os.path.join(args.ckpt_dir, "last.pt") if args.ckpt_dir else ""
    if ckpt_path and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_step = int(ckpt["step"])
        emit("resume", step=start_step)

    emit("start", workloadId=WORKLOAD_ID, device=torch.cuda.get_device_name(0),
         dataset="mnist", trainSamples=num_samples, numClasses=num_classes,
         batchSize=args.batch_size, imageSize=IMAGE_SIZE, precision=args.precision,
         maxSteps=args.max_steps, startStep=start_step, workers=WORKERS, torch=torch.__version__)

    model.train()
    data_iter = batches(loader, device)
    t_start = time.perf_counter()
    t_window, step_window = t_start, start_step
    step = start_step
    loss_value = float("nan")

    while step < args.max_steps:
        if STOP:
            if args.ckpt_dir:
                save_checkpoint(args.ckpt_dir, step, model, optimizer, scheduler, scaler)
            emit("preempted", step=step)
            return 143

        x, y = next(data_iter)
        x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            loss = criterion(model(x), y)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        step += 1

        if step % LOG_INTERVAL == 0 or step == args.max_steps:
            torch.cuda.synchronize()
            now = time.perf_counter()
            loss_value = float(loss.item())
            steps = step - step_window
            emit("progress", step=step, samples=step * args.batch_size, loss=round(loss_value, 4),
                 stepPerSec=round(steps / (now - t_window), 3),
                 samplesPerSec=round(steps * args.batch_size / (now - t_window), 1),
                 gpuMemAllocatedMiB=round(torch.cuda.memory_allocated() / 2**20, 1),
                 gpuMemPeakMiB=round(torch.cuda.max_memory_allocated() / 2**20, 1),
                 elapsedSec=round(now - t_start, 2))
            t_window, step_window = now, step

        if args.ckpt_dir and step % CKPT_INTERVAL == 0:
            path = save_checkpoint(args.ckpt_dir, step, model, optimizer, scheduler, scaler)
            emit("checkpoint", step=step, path=path)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t_start
    done = step - start_step
    if args.ckpt_dir:
        save_checkpoint(args.ckpt_dir, step, model, optimizer, scheduler, scaler)
    emit("result", workloadId=WORKLOAD_ID, steps=done, finalStep=step, elapsedSec=round(elapsed, 2),
         avgStepPerSec=round(done / elapsed, 3) if elapsed > 0 else None,
         avgSamplesPerSec=round(done * args.batch_size / elapsed, 1) if elapsed > 0 else None,
         finalLoss=None if loss_value != loss_value else round(loss_value, 4),
         gpuMemPeakMiB=round(torch.cuda.max_memory_allocated() / 2**20, 1),
         gpuMemReservedPeakMiB=round(torch.cuda.max_memory_reserved() / 2**20, 1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
