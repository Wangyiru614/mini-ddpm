import json
import os
import platform
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def configure(seed=1234, threads=4):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)


def environment():
    return {'python': platform.python_version(), 'torch': torch.__version__,
            'platform': platform.platform(), 'processor': platform.processor(),
            'logical_cpus': os.cpu_count(), 'torch_threads': torch.get_num_threads(),
            'cuda_available': torch.cuda.is_available()}


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def save_grid(images, path, columns=8, scale=3):
    images = ((images.detach().cpu().clamp(-1, 1) + 1) * 127.5).round().byte()
    n, _, h, w = images.shape
    rows = (n + columns - 1) // columns
    grid = Image.new('L', (columns * (w+2) + 2, rows * (h+2) + 2), 30)
    for i in range(n):
        grid.paste(Image.fromarray(images[i, 0].numpy()),
                   (2 + (i % columns)*(w+2), 2 + (i // columns)*(h+2)))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    grid.resize((grid.width*scale, grid.height*scale), Image.Resampling.NEAREST).save(path)
