"""Paired MNIST conditional DDIM benchmark with a separate real-data classifier."""

import argparse
import hashlib
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torchvision.datasets import MNIST

from classifier import DigitClassifier
from diffusion import Diffusion
from model import TinyUNet
from utils import configure, environment, save_grid, write_json


CONDITIONAL = Path('experiments/mnist_cfg_24/training_fast_labels/checkpoint.pt')
CLASSIFIER = Path('outputs/classifier.pt')
STEPS = (10, 20, 50, 200)
GUIDANCE = 2.0
COUNT = 1000


def sha256(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def synchronize(device):
    if device != 'cpu':
        getattr(torch, device).synchronize()


def load_ema(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    config = checkpoint['config']
    model = TinyUNet(config['base_channels'], config.get('class_conditioned', False))
    model.load_state_dict(checkpoint['ema'])
    return model.eval(), checkpoint


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=CONDITIONAL)
    parser.add_argument('--classifier', type=Path, default=CLASSIFIER)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('experiments/conditional_ddim'))
    parser.add_argument('--device', choices=('cpu', 'cuda', 'xpu'), default='cpu')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=100)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--seed', type=int, default=7341)
    args = parser.parse_args()
    if args.batch_size < 1 or COUNT % args.batch_size or args.repeats < 2:
        parser.error('batch size must divide 1000, with at least two measured repeats')
    if args.device != 'cpu' and not getattr(torch, args.device).is_available():
        parser.error(f'PyTorch device unavailable: {args.device}')
    configure(args.seed, args.threads)
    args.output.mkdir(parents=True, exist_ok=True)

    model, checkpoint = load_ema(args.checkpoint)
    if model.label_embedding is None:
        parser.error('the checkpoint must be class-conditioned')
    model.to(device=args.device, memory_format=torch.channels_last)
    classifier = DigitClassifier().eval()
    classifier.load_state_dict(torch.load(args.classifier, map_location='cpu', weights_only=True))
    test = MNIST(args.data, train=False, download=False)
    test_predictions = torch.cat([classifier(batch[:, None].float() / 127.5 - 1).argmax(1)
                                  for batch in test.data.split(256)])
    correct = int((test_predictions == test.targets).sum())

    noise = torch.randn(COUNT, 1, 28, 28, generator=torch.Generator().manual_seed(args.seed))
    labels = torch.arange(COUNT) % 10
    torch.save({'initial_noise': noise, 'labels': labels}, args.output / 'inputs.pt')
    batches = tuple(zip(noise.to(args.device).split(args.batch_size),
                        labels.to(args.device).split(args.batch_size)))
    diffusion = Diffusion()  # CPU float64 scalars also work with XPU image tensors.
    times = {steps: diffusion.sampling_times(steps) for steps in STEPS}
    write_json(args.output / 'timesteps.json', times)
    meta = {
        'checkpoint': str(args.checkpoint), 'checkpoint_sha256': sha256(args.checkpoint),
        'epoch': checkpoint['epoch'], 'updates': checkpoint['global_step'],
        'parameters': checkpoint['parameters'], 'classifier_sha256': sha256(args.classifier),
        'real_test_correct': correct, 'real_test_size': len(test), 'real_test_accuracy': correct / len(test),
        'device': args.device, 'environment': environment(), 'seed': args.seed,
        'batch_size': args.batch_size, 'repeats': args.repeats, 'samples_per_case': COUNT,
        'guidance_scale': GUIDANCE, 'eta': 0, 'spacing': 'uniform', 'timesteps_file': 'timesteps.json',
        'timing_scope': 'All 1000 generations, GPU sync and device-side concat; excludes CPU copies, scoring and PNGs',
        'warmup': 'One batch at 10 DDIM steps',
    }
    if args.device != 'cpu':
        meta['accelerator'] = getattr(torch, args.device).get_device_name()

    def sample(batch, steps):
        batch_noise, batch_labels = batch
        return diffusion.sample(model, count=len(batch_noise), steps=steps, method='ddim',
                                initial_noise=batch_noise, class_labels=batch_labels,
                                guidance_scale=GUIDANCE, device=args.device)

    print(f'Classifier on real MNIST: {correct}/{len(test)}; warming up', flush=True)
    sample(batches[0], STEPS[0])
    records = {steps: {'steps': steps, 'seconds': []} for steps in STEPS}
    for repeat in range(args.repeats):
        rotation = repeat % len(STEPS)
        for steps in STEPS[rotation:] + STEPS[:rotation]:
            synchronize(args.device)
            start = perf_counter()
            generated = torch.cat([sample(batch, steps) for batch in batches])
            synchronize(args.device)
            elapsed = perf_counter() - start
            record = records[steps]
            record['seconds'].append(elapsed)
            record['median_seconds'] = median(record['seconds'])
            if repeat == 0:
                images = generated.cpu()
                if images.shape != noise.shape or not torch.isfinite(images).all():
                    raise FloatingPointError(f'Invalid generation at {steps} steps')
                probabilities = torch.cat([classifier(batch).softmax(1) for batch in images.split(256)])
                confidence, predictions = probabilities.max(1)
                matches = predictions == labels
                record['correct'] = int(matches.sum())
                record['accuracy'] = record['correct'] / COUNT
                record['correct_per_class'] = torch.bincount(labels[matches], minlength=10).tolist()
                torch.save({'images': images, 'labels': labels, 'predictions': predictions,
                            'confidence': confidence}, args.output / f'ddim_{steps}.pt')
                save_grid(images[:30], args.output / f'ddim_{steps}_unfiltered.png', columns=10, scale=4)
            print(f'{steps:3} steps, repeat {repeat+1}: {elapsed:.3f} s; classifier {record["correct"]}/{COUNT}',
                  flush=True)
            write_json(args.output / 'results.json', {**meta, 'cases': list(records.values())})


if __name__ == '__main__':
    main()
