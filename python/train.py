"""Train an MNIST DDPM with optional digit conditioning and epoch checkpoints."""
import argparse
import copy
import csv
import hashlib
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torchvision.datasets import MNIST

from diffusion import Diffusion
from model import NULL_DIGIT, TinyUNet, parameter_count
from utils import configure, environment, save_grid, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data')
    parser.add_argument('--output', default='outputs')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--base-channels', type=int, default=16)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--device', choices=['cpu', 'cuda', 'xpu'], default='cpu')
    parser.add_argument('--channels-last', action='store_true',
                        help='Use channels-last layout for image tensors and convolution weights')
    start_mode = parser.add_mutually_exclusive_group()
    start_mode.add_argument('--resume', action='store_true')
    start_mode.add_argument('--init-checkpoint', type=Path,
                            help='Warm-start digit conditioning from an unconditional EMA checkpoint')
    parser.add_argument('--class-conditioned', action='store_true',
                        help='Train with MNIST digit labels and random label dropout for CFG')
    parser.add_argument('--label-dropout', type=float, default=0.1)
    parser.add_argument('--label-lr', type=float,
                        help='Optional separate learning rate for the new digit embedding')
    parser.add_argument('--limit', type=int, default=0, help='Debug only: limit training data')
    parser.add_argument('--preview-every', type=int, default=5)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error('epochs and batch-size must be positive')
    if args.init_checkpoint and not args.class_conditioned:
        parser.error('--init-checkpoint requires --class-conditioned')
    if args.class_conditioned and not 0 < args.label_dropout < 1:
        parser.error('--label-dropout must be between 0 and 1')
    if args.label_lr is not None and (not args.class_conditioned or not 0 < args.label_lr < float('inf')):
        parser.error('--label-lr requires --class-conditioned and a positive finite rate')
    config = {**vars(args), 'init_checkpoint': str(args.init_checkpoint) if args.init_checkpoint else None}
    accelerator = None if args.device == 'cpu' else getattr(torch, args.device)
    if accelerator is not None:
        if not accelerator.is_available():
            parser.error(f'--device {args.device} requires a matching PyTorch build and device')
        config['accelerator'] = accelerator.get_device_name()
    rng_key = f'{args.device}_rng_state'
    configure(args.seed, args.threads)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    dataset = MNIST(args.data, train=True, download=False)
    images = dataset.data.unsqueeze(1).float().div(127.5).sub(1)
    if args.limit:
        images = images[:args.limit]
    memory_format = torch.channels_last if args.channels_last else torch.contiguous_format
    model = TinyUNet(args.base_channels, class_conditioned=args.class_conditioned).to(
        device=args.device, memory_format=memory_format)
    assert parameter_count(model) <= 5_000_000
    checkpoint_path = output / 'checkpoint.pt'
    if checkpoint_path.exists() and not args.resume:
        raise FileExistsError('Existing checkpoint; use --resume or another --output')
    if args.init_checkpoint:
        source = torch.load(args.init_checkpoint, map_location='cpu', weights_only=False)
        if (source['config']['base_channels'] != args.base_channels
                or source['config'].get('class_conditioned', False)):
            parser.error('--init-checkpoint must be unconditional and match --base-channels')
        missing, unexpected = model.load_state_dict(source['ema'], strict=False)
        if missing != ['label_embedding.weight'] or unexpected:
            raise ValueError('Initialization checkpoint does not match the unconditional U-Net')
        with args.init_checkpoint.open('rb') as file:
            config['initialization'] = {
                'checkpoint': config['init_checkpoint'], 'sha256': hashlib.file_digest(file, 'sha256').hexdigest(),
                'epoch': source['epoch'], 'weights': 'ema',
            }
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    parameters = model.parameters()
    if args.label_lr is not None:
        embedding = model.label_embedding.weight
        parameters = [{'params': [param for param in parameters if param is not embedding]},
                      {'params': [embedding], 'lr': args.label_lr}]
    optimizer = torch.optim.Adam(parameters, lr=args.lr)
    # Form batches on the CPU for XPU training. The Intel driver can fail when
    # gathering timestep coefficients from a float64 schedule on the GPU.
    schedule_device = 'cpu' if args.device == 'xpu' else args.device
    diffusion = Diffusion(device=schedule_device)
    epoch_start, global_step, prior_seconds = 0, 0, 0.
    if args.resume:
        checkpoint = torch.load(checkpoint_path, map_location=args.device, weights_only=False)
        for key in ('base_channels', 'batch_size', 'seed', 'lr', 'limit'):
            if checkpoint['config'][key] != config[key]:
                raise ValueError(f'Resume config mismatch: {key}')
        if checkpoint['config'].get('channels_last', False) != args.channels_last:
            raise ValueError('Resume config mismatch: channels_last')
        if checkpoint['config'].get('class_conditioned', False) != args.class_conditioned:
            raise ValueError('Resume config mismatch: class_conditioned')
        if args.class_conditioned and checkpoint['config']['label_dropout'] != args.label_dropout:
            raise ValueError('Resume config mismatch: label_dropout')
        if checkpoint['config'].get('label_lr') != args.label_lr:
            raise ValueError('Resume config mismatch: label_lr')
        if 'initialization' in checkpoint['config']:
            config['initialization'] = checkpoint['config']['initialization']
            config['init_checkpoint'] = config['initialization']['checkpoint']
        model.load_state_dict(checkpoint['model'])
        ema.load_state_dict(checkpoint['ema'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        epoch_start = checkpoint['epoch']
        global_step = checkpoint['global_step']
        prior_seconds = checkpoint['training_seconds']
        torch.set_rng_state(checkpoint['rng_state'].cpu())
        if accelerator is not None and rng_key in checkpoint:
            accelerator.set_rng_state_all([state.cpu() for state in checkpoint[rng_key]])
        # A crash can leave log rows from an epoch newer than the saved weights.
        # Keep only committed updates before appending resumed observations.
        existing_log = output / 'loss.csv'
        with existing_log.open(newline='') as file:
            reader = csv.DictReader(file)
            fields = reader.fieldnames
            committed_rows = [row for row in reader if int(row['step']) <= global_step]
        if len(committed_rows) != global_step:
            raise RuntimeError('Training log and checkpoint do not agree')
        with existing_log.open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(committed_rows)
    print(environment(), flush=True)
    print(f'Parameters={parameter_count(model):,}; images={len(images)}', flush=True)
    write_json(output / 'config.json', {**config, 'parameters': parameter_count(model),
                                       'train_images': len(images), 'environment': environment()})
    log_path = output / 'loss.csv'
    if not args.resume:
        with log_path.open('w', newline='') as file:
            csv.writer(file).writerow(['epoch', 'step', 'loss', 'training_seconds'])
    run_start = time.perf_counter()
    epoch_losses = checkpoint.get('epoch_losses', []) if args.resume else []
    for epoch in range(epoch_start, args.epochs):
        model.train()
        start = time.perf_counter()
        permutation = torch.randperm(len(images))
        loss_sum = 0.
        with log_path.open('a', newline='') as file:
            writer = csv.writer(file)
            for indices in permutation.split(args.batch_size):
                x0 = images[indices].to(schedule_device)
                t = torch.randint(0, diffusion.timesteps, (len(x0),), device=schedule_device)
                noise = torch.randn_like(x0)
                noisy = diffusion.q_sample(x0, t, noise).to(device=args.device, memory_format=memory_format)
                t, noise = t.to(args.device), noise.to(args.device)
                labels = None
                if args.class_conditioned:
                    labels = dataset.targets[indices].to(args.device)
                    drop = torch.rand(len(x0), device=args.device) < args.label_dropout
                    labels = labels.masked_fill(drop, NULL_DIGIT)
                prediction = model(noisy, t, labels)
                loss = F.mse_loss(prediction, noise)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite training loss')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                global_step += 1
                decay = min(0.995, (1 + global_step) / (10 + global_step))
                with torch.no_grad():
                    torch._foreach_mul_(list(ema.parameters()), decay)
                    torch._foreach_add_(list(ema.parameters()), list(model.parameters()), alpha=1-decay)
                value = loss.item()
                loss_sum += value * len(x0)
                writer.writerow([epoch+1, global_step, value,
                                 prior_seconds + time.perf_counter() - run_start])
                if global_step % 100 == 0:
                    file.flush()
                    print(f'epoch={epoch+1} step={global_step} loss={value:.5f}', flush=True)
        epoch_loss = loss_sum / len(images)
        epoch_losses.append(epoch_loss)
        training_seconds = prior_seconds + time.perf_counter() - run_start
        checkpoint = {'model': model.state_dict(), 'ema': ema.state_dict(),
                      'optimizer': optimizer.state_dict(), 'config': config,
                      'epoch': epoch+1, 'global_step': global_step,
                      'training_seconds': training_seconds, 'epoch_losses': epoch_losses,
                      'rng_state': torch.get_rng_state(), 'parameters': parameter_count(model)}
        if accelerator is not None:
            checkpoint[rng_key] = accelerator.get_rng_state_all()
        temporary = checkpoint_path.with_suffix('.tmp')
        torch.save(checkpoint, temporary)
        temporary.replace(checkpoint_path)
        write_json(output / 'training_summary.json', {k: checkpoint[k] for k in
                   ('epoch', 'global_step', 'training_seconds', 'epoch_losses', 'parameters')})
        print(f'EPOCH {epoch+1}/{args.epochs}: mean MSE={epoch_loss:.6f}; '
              f'epoch seconds={time.perf_counter()-start:.1f}', flush=True)
        if args.preview_every and (epoch+1) % args.preview_every == 0:
            preview_start = time.perf_counter()
            preview_model = copy.deepcopy(ema).to(schedule_device) if args.device == 'xpu' else ema
            labels = torch.arange(64, device=schedule_device) % 10 if args.class_conditioned else None
            save_grid(diffusion.sample(preview_model, count=64, steps=50, method='ddim',
                                       device=schedule_device, class_labels=labels),
                      output / f'preview_epoch_{epoch+1:02d}.png')
            run_start += time.perf_counter() - preview_start
    print('Training complete', flush=True)


if __name__ == '__main__':
    main()
