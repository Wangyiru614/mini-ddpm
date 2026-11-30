"""Download official MNIST using torchvision. Run once before offline training."""
import argparse
from torchvision.datasets import MNIST


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data')
    args = parser.parse_args()
    for train in (True, False):
        dataset = MNIST(args.data, train=train, download=True)
        print('train' if train else 'test', len(dataset), tuple(dataset.data.shape))
