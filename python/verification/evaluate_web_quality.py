"""Pair the old and readable browser presets on holdout browser seeds."""

import argparse
import json
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from classifier import DigitClassifier
from diffusion import Diffusion
from evaluate_conditional import CLASSIFIER, CONDITIONAL, load_ema, sha256
from utils import configure, save_grid, write_json


UNCONDITIONAL = Path('experiments/mnist_width_32/training_xpu/checkpoint.pt')
SEED = 930662
NOISE_JS = """
import {candidateSeed, gaussianNoise} from './web/ddim.js';
const {seeds, repeat} = JSON.parse(process.argv[1]);
for (let i = 0; i < repeat; i++) {
  for (const seed of seeds) process.stdout.write(Buffer.from(gaussianNoise(candidateSeed(seed, i)).buffer));
}
"""


def classifier(checkpoint):
    model = DigitClassifier().eval()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    return model


def browser_noises(seeds, repeat):
    raw = subprocess.check_output(['node', '--input-type=module', '-e', NOISE_JS,
                                   json.dumps({'seeds': seeds, 'repeat': repeat})], cwd=ROOT)
    values = np.frombuffer(raw, dtype='<f4').copy()
    return torch.from_numpy(values).reshape(repeat, len(seeds), 1, 28, 28)


def metrics(judge, images, labels):
    outputs = torch.cat([judge(batch).softmax(1) for batch in images.split(256)])
    confidence, estimates = outputs.max(1)
    data = {
        'high_confidence': int((confidence >= .9).sum()), 'low_confidence': int((confidence < .5).sum()),
        'predicted_class_counts': torch.bincount(estimates, minlength=10).tolist(),
        'ink_fraction': (images > 0).float().mean().item(),
    }
    if labels is not None:
        target = estimates == labels
        data.update(correct=int(target.sum()), correct_per_class=torch.bincount(labels[target], minlength=10).tolist())
    return data


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--judge', type=Path, required=True, help='Separately trained DigitClassifier checkpoint')
    parser.add_argument('--device', choices=('cpu', 'xpu', 'cuda'), default='cpu')
    parser.add_argument('--samples', type=int, default=300)
    parser.add_argument('--output', type=Path, default=Path('experiments/web_quality/holdout'))
    args = parser.parse_args()
    if args.samples < 10 or args.samples % 10:
        parser.error('samples must be a positive multiple of 10')
    if sha256(args.judge) == sha256(CLASSIFIER):
        parser.error('the judge must use separate weights from the selector')
    configure(SEED, 8)
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(Path('web/models/config.json').read_text(encoding='utf-8'))
    quality = cfg['quality']
    rng = random.Random(SEED)
    seeds = [rng.getrandbits(32) for _ in range(args.samples)]
    noises = browser_noises(seeds, quality['max_attempts'])
    judge, selector = classifier(args.judge), classifier(CLASSIFIER)
    diffusion = Diffusion()
    records = []
    report = {'samples_per_case': args.samples, 'seeds': seeds, 'seed_generator': SEED,
              'selector_sha256': sha256(CLASSIFIER), 'judge_sha256': sha256(args.judge),
              'device': args.device, 'quality': quality, 'cases': records}
    for mode, checkpoint in [('unconditional', UNCONDITIONAL), ('conditional', CONDITIONAL)]:
        model, _ = load_ema(checkpoint)
        model.to(device=args.device, memory_format=torch.channels_last)
        labels = torch.arange(args.samples) % 10 if mode == 'conditional' else None

        def generate(steps, noises, digits, scale):
            label_batches = (digits.split(100) if digits is not None else
                             [None] * ((len(noises) + 99) // 100))
            return torch.cat([
                diffusion.sample(model, count=len(batch), steps=steps, method='ddim',
                                 device=args.device, initial_noise=batch, class_labels=targets,
                                 guidance_scale=scale if mode == 'conditional' else 1).cpu()
                for batch, targets in zip(noises.split(100), label_batches)
            ])

        def scores(images, digits):
            probabilities = torch.cat([selector(batch).softmax(1) for batch in images.split(256)])
            return probabilities.max(1).values if digits is None else probabilities.gather(1, digits[:, None])[:, 0]

        for steps in (10, 50):
            baseline = generate(steps, noises[0], labels, cfg['guidance'])
            first = (baseline if labels is None else generate(steps, noises[0], labels, quality['guidance']))
            images = first.clone()
            best_scores = scores(first, labels)
            attempts = torch.ones(len(images), dtype=torch.long)
            used = attempts.clone()
            for attempt in range(1, quality['max_attempts']):
                pending = (best_scores < quality['threshold']).nonzero().flatten()
                if not len(pending):
                    break
                digits = labels[pending] if labels is not None else None
                next_images = generate(steps, noises[attempt, pending], digits, quality['guidance'])
                next_scores = scores(next_images, digits)
                attempts[pending] = attempt + 1
                take = next_scores > best_scores[pending]
                images[pending[take]] = next_images[take]
                best_scores[pending[take]] = next_scores[take]
                used[pending[take]] = attempt + 1
            retried = (attempts > 1).nonzero().flatten()
            if len(retried):
                sample = retried[:8]
                save_grid(torch.cat((baseline[sample], images[sample])),
                          args.output / f'{mode}_{steps}_retried.png', columns=len(sample), scale=4)
            record = {
                'mode': mode, 'steps': steps, 'baseline': metrics(judge, baseline, labels),
                'first_after_guidance': metrics(judge, first, labels), 'readable': metrics(judge, images, labels),
                'attempts': torch.bincount(attempts, minlength=quality['max_attempts'] + 1)[1:].tolist(),
                'below_selector_threshold': int((best_scores < quality['threshold']).sum()),
                'first_retry_seed': seeds[retried[0].item()] if len(retried) else None,
            }
            if len(retried):
                record['first_retry_attempts'] = int(attempts[retried[0]])
                record['first_retry_used'] = int(used[retried[0]])
            records.append(record)
            write_json(args.output / 'results.json', report)
            print(record, flush=True)


if __name__ == '__main__':
    main()
