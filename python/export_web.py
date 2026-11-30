"""Export both EMA U-Nets and build fixed shared inputs for browser parity checks."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image

from classifier import DigitClassifier
from diffusion import Diffusion
from evaluate_conditional import CLASSIFIER, CONDITIONAL, GUIDANCE, STEPS, load_ema, sha256
from model import NULL_DIGIT
from utils import configure, write_json


UNCONDITIONAL = Path('experiments/mnist_width_32/training_xpu/checkpoint.pt')
ALIGNMENT_STEPS = 50
ALIGNMENT_LABEL = 7
ALIGNMENT_SEED = 6142026
READABLE_GUIDANCE = 6
READABLE_ATTEMPTS = 3
READABLE_THRESHOLD = 0.9


def as_float32(values):
    return values.detach().cpu().numpy().astype('<f4', copy=False)


def errors(actual, expected):
    difference = np.abs(actual.astype(np.float64) - expected)
    return {'mean_abs': float(difference.mean()), 'max_abs': float(difference.max())}


def export_classifier(checkpoint, example, output):
    classifier = DigitClassifier().eval()
    classifier.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    path = output / 'quality-classifier.onnx'
    torch.onnx.export(classifier, example, path, input_names=('image',), output_names=('logits',),
                      opset_version=17, dynamo=False)
    onnx.checker.check_model(path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(path, sess_options=options, providers=['CPUExecutionProvider'])
    expected = as_float32(classifier(example))
    actual = session.run(['logits'], {'image': example.numpy()})[0]
    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
    return {'url': path.name, 'weight_sha256': sha256(checkpoint), 'onnx_sha256': sha256(path),
            'bytes': path.stat().st_size, 'pytorch_onnx_cpu_logits': errors(actual, expected)}


def export_model(mode, checkpoint_path, noise, diffusion, output):
    model, checkpoint = load_ema(checkpoint_path)
    conditioned = mode == 'conditional'
    if (model.label_embedding is not None) != conditioned:
        raise ValueError(f'{mode} checkpoint does not match its configured mode')
    time = torch.tensor([diffusion.timesteps - 1], dtype=torch.float32)
    labels = torch.tensor([ALIGNMENT_LABEL], dtype=torch.int32) if conditioned else None
    inputs = ('x_t', 't', 'labels') if conditioned else ('x_t', 't')
    example = (noise, time, labels) if conditioned else (noise, time)
    filename = f'{mode}.onnx'
    path = output / filename
    torch.onnx.export(model, example, path, input_names=inputs, output_names=('epsilon',),
                      opset_version=17, dynamo=False)
    onnx.checker.check_model(path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(path, sess_options=options, providers=['CPUExecutionProvider'])
    one_step = as_float32(model(*example))
    onnx_step = session.run(['epsilon'], {name: tensor.numpy() for name, tensor in zip(inputs, example)})[0]
    delta = errors(onnx_step, one_step)
    np.testing.assert_allclose(onnx_step, one_step, atol=2e-5, rtol=2e-5)
    if conditioned:
        torch.testing.assert_close(model(noise, time, torch.tensor([NULL_DIGIT])), model(noise, time),
                                   rtol=0, atol=0)
    final = as_float32(diffusion.sample(model, count=1, steps=ALIGNMENT_STEPS, method='ddim',
                                        class_labels=labels, initial_noise=noise,
                                        guidance_scale=GUIDANCE if conditioned else 1.0))
    one_step.tofile(output / 'parity' / f'{mode}-epsilon.f32')
    final.tofile(output / 'parity' / f'{mode}-final.f32')
    pixels = np.floor((final.reshape(28, 28).astype(np.float64) + 1) * 127.5 + 0.5).astype('uint8')
    Image.fromarray(pixels).save(output / 'parity' / f'{mode}-python.png')

    def describe(tensors):
        return [{'name': t.name, 'shape': t.shape, 'dtype': t.type} for t in tensors]

    return {'url': filename, 'weight_sha256': sha256(checkpoint_path), 'onnx_sha256': sha256(path),
            'bytes': path.stat().st_size, 'parameters': checkpoint['parameters'],
            'inputs': describe(session.get_inputs()), 'outputs': describe(session.get_outputs()),
            'pytorch_onnx_cpu_single_step': delta}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unconditional', type=Path, default=UNCONDITIONAL)
    parser.add_argument('--conditional', type=Path, default=CONDITIONAL)
    parser.add_argument('--classifier', type=Path, default=CLASSIFIER)
    parser.add_argument('--output', type=Path, default=Path('web/models'))
    args = parser.parse_args()
    configure(ALIGNMENT_SEED, 4)
    output = args.output
    (output / 'parity').mkdir(parents=True, exist_ok=True)
    noise = torch.randn(1, 1, 28, 28, generator=torch.Generator().manual_seed(ALIGNMENT_SEED))
    noise_path = output / 'parity' / 'initial-noise.f32'
    as_float32(noise).tofile(noise_path)
    diffusion = Diffusion()
    models = {}
    for mode, checkpoint in [('unconditional', args.unconditional), ('conditional', args.conditional)]:
        models[mode] = export_model(mode, checkpoint, noise, diffusion, output)
        print(f'{mode}: {models[mode]["pytorch_onnx_cpu_single_step"]}', flush=True)
    classifier = export_classifier(args.classifier, noise.clamp(-1, 1), output)
    write_json(output / 'config.json', {
        'schedule': {'timesteps': diffusion.timesteps, 'beta_start': 1e-4, 'beta_end': 0.02},
        'supported_steps': STEPS, 'guidance': GUIDANCE, 'null_digit': NULL_DIGIT, 'models': models,
        'quality': {'classifier': classifier, 'guidance': READABLE_GUIDANCE,
                    'max_attempts': READABLE_ATTEMPTS, 'threshold': READABLE_THRESHOLD},
        'export': {'opset': 17, 'pytorch_version': torch.__version__, 'onnx_version': onnx.__version__,
                   'onnxruntime_python_version': ort.__version__},
    })
    write_json(output / 'parity' / 'fixture.json', {
        'initial_noise_sha256': hashlib.sha256(noise_path.read_bytes()).hexdigest(),
        'noise_shape': [1, 1, 28, 28], 'noise_dtype': 'little-endian float32',
        'noise_seed': ALIGNMENT_SEED, 't': diffusion.timesteps - 1, 'label': ALIGNMENT_LABEL,
        'steps': ALIGNMENT_STEPS, 'eta': 0, 'guidance': GUIDANCE,
        'timesteps': diffusion.sampling_times(ALIGNMENT_STEPS), 'clean_sentinel': -1,
        'alpha_bars': diffusion.alpha_bars.tolist(),
        'single_step': 'Raw network output, conditional branch only for the conditional model',
    })


if __name__ == '__main__':
    main()
