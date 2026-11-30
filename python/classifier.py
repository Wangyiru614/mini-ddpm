"""Auxiliary digit classifier; confidence is a proxy, not ground-truth sample quality."""
import argparse
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import MNIST

from utils import configure, write_json


class DigitClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32*7*7, 128), nn.ReLU(), nn.Linear(128, 10))

    def forward(self, x):
        return self.network(x)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data')
    parser.add_argument('--output', default='outputs')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--seed', type=int, default=4321)
    args = parser.parse_args()
    configure(args.seed, args.threads)
    model = DigitClassifier()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    train = MNIST(args.data, train=True, download=False)
    test = MNIST(args.data, train=False, download=False)
    images = train.data[:, None].float()/127.5-1
    start = time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        for indices in torch.randperm(len(images)).split(256):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images[indices]), train.targets[indices])
            loss.backward()
            optimizer.step()
        print(f'classifier epoch={epoch+1}, last loss={loss.item():.5f}', flush=True)
    model.eval()
    correct, confident_correct, confident_count = 0, 0, 0
    with torch.inference_mode():
        for indices in torch.arange(len(test)).split(256):
            probabilities = model(test.data[indices, None].float()/127.5-1).softmax(1)
            confidence, predicted = probabilities.max(1)
            matches = predicted == test.targets[indices]
            correct += matches.sum().item()
            confident_count += (confidence >= .9).sum().item()
            confident_correct += (matches & (confidence >= .9)).sum().item()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output/'classifier.pt')
    result = {'train_images': len(train), 'test_images': len(test), 'epochs': args.epochs,
              'threads': args.threads,
              'test_accuracy': correct/len(test), 'threshold': .9,
              'confident_test_fraction': confident_count/len(test),
              'confident_test_accuracy': confident_correct/max(1, confident_count),
              'training_and_test_seconds': time.perf_counter()-start, 'seed': args.seed}
    write_json(output/'classifier_summary.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
