"""Measure Chrome/Edge WebGPU and compare its DDIM path with fixed PyTorch references."""

import argparse
import base64
from io import BytesIO
import json
import platform
from pathlib import Path
from statistics import median

from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright


RUN_MODE = r'''async ({mode, repeats}) => {
  const {prepareRuntime, loadNetwork, generate} = await import('./runtime.js');
  const {uniformTimes, grayscale} = await import('./ddim.js');
  const start = performance.now();
  const rt = await prepareRuntime();
  const network = await loadNetwork(rt, mode);
  const firstLoadMs = performance.now() - start;
  const {vendor, architecture, isFallbackAdapter} = rt.adapter.info;
  const fixtureRoot = new URL('./models/parity/', location.href);
  async function get(name) {
    const r = await fetch(new URL(name, fixtureRoot));
    if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
    return r;
  }
  function f32(buffer) {
    const view = new DataView(buffer);
    return Float32Array.from({length: view.byteLength / 4}, (_, i) => view.getFloat32(i * 4, true));
  }
  function compare(actual, expected) {
    if (actual.length !== expected.length || !actual.length ||
        !actual.every(Number.isFinite) || !expected.every(Number.isFinite)) {
      throw new Error('Invalid comparison arrays');
    }
    const errors = actual.map((x, i) => Math.abs(x - expected[i]));
    return {mean_abs: errors.reduce((x, y) => x + y, 0) / errors.length, max_abs: Math.max(...errors)};
  }
  const fixture = await (await get('fixture.json')).json();
  const packed = await (await get('initial-noise.f32')).arrayBuffer();
  const hash = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', packed)),
                          b => b.toString(16).padStart(2, '0')).join('');
  if (hash !== fixture.initial_noise_sha256) throw new Error('Shared noise hash mismatch');
  const times = uniformTimes(rt.config.schedule.timesteps, fixture.steps);
  if (JSON.stringify(times) !== JSON.stringify(fixture.timesteps)) throw new Error('Timestep mismatch');
  const scheduleError = compare(rt.bars, fixture.alpha_bars).max_abs;
  if (scheduleError > 1e-12) throw new Error('Schedule mismatch');
  const initialNoise = f32(packed);
  const singleStep = await network.predict(initialNoise, fixture.t, fixture.label);
  const stepRef = f32(await (await get(`${mode}-epsilon.f32`)).arrayBuffer());
  const generateAt = steps => generate(rt, network, {mode, digit: fixture.label, steps, initialNoise});
  const final = await generateAt(fixture.steps);  // Also warm up baseline sampling.
  const finalRef = f32(await (await get(`${mode}-final.f32`)).arrayBuffer());
  const singleError = compare(singleStep, stepRef);
  const finalError = compare(final, finalRef);
  if (singleError.max_abs > 1e-4 || finalError.max_abs > 2e-3) throw new Error(JSON.stringify({singleError, finalError}));
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 28;
  const ctx = canvas.getContext('2d');
  const pixels = ctx.createImageData(28, 28);
  final.forEach((value, i) => {
    const gray = grayscale(value);
    pixels.data.set([gray, gray, gray, 255], i * 4);
  });
  ctx.putImageData(pixels, 0, 0);
  const finalPng = canvas.toDataURL('image/png');
  const refPng = await createImageBitmap(await (await get(`${mode}-python.png`)).blob());
  ctx.drawImage(refPng, 0, 0);
  const referencePixels = ctx.getImageData(0, 0, 28, 28).data;
  const browserPixels = Float64Array.from(final, grayscale);
  const pythonPixels = Float64Array.from({length: 784}, (_, i) => referencePixels[4 * i]);
  const pixelError = compare(browserPixels, pythonPixels);
  pixelError.different = browserPixels.filter((value, i) => value !== pythonPixels[i]).length;
  const timings = {};
  for (const steps of rt.config.supported_steps) timings[steps] = [];
  for (let i = 0; i < repeats; i += 1) {
    const order = rt.config.supported_steps;
    for (const steps of [...order.slice(i % order.length), ...order.slice(0, i % order.length)]) {
      const tick = performance.now();
      await generateAt(steps);
      timings[steps].push(performance.now() - tick);
    }
  }
  await network.release();
  return {firstLoadMs, adapter: {vendor, architecture, isFallbackAdapter}, scheduleError,
          hash, fixtureSteps: fixture.steps, label: mode === 'conditional' ? fixture.label : null,
          singleError, finalError, pixelError, finalPng, timings, runtime: rt.ort.env.versions.web};
}'''


COUNT_GPU_CALLS = r'''(() => {
  if (!globalThis.GPUAdapter || !globalThis.GPUComputePassEncoder) return;
  const counts = {dispatches: 0, adapters: []};
  globalThis.webgpuTestCounts = counts;
  const requestDevice = GPUAdapter.prototype.requestDevice;
  GPUAdapter.prototype.requestDevice = function(...args) {
    const {vendor, architecture, isFallbackAdapter} = this.info;
    counts.adapters.push({vendor, architecture, isFallbackAdapter});
    return requestDevice.apply(this, args);
  };
  for (const name of ['dispatchWorkgroups', 'dispatchWorkgroupsIndirect']) {
    const dispatch = GPUComputePassEncoder.prototype[name];
    GPUComputePassEncoder.prototype[name] = function(...args) {
      counts.dispatches++;
      return dispatch.apply(this, args);
    };
  }
})();'''


VERIFY_GPU = r'''async () => {
  const {prepareRuntime, loadNetwork} = await import('./runtime.js');
  const rt = await prepareRuntime();
  const evidence = globalThis.webgpuTestCounts;
  const output = {requested_devices: evidence.adapters};
  for (const mode of ['unconditional', 'conditional']) {
    const network = await loadNetwork(rt, mode);
    const before = evidence.dispatches;
    await network.predict(new Float32Array(784), 999, 7);
    output[mode] = {compute_dispatches: evidence.dispatches - before};
    if (output[mode].compute_dispatches < 1) throw new Error(`No WebGPU compute dispatch: ${mode}`);
    await network.release();
  }
  if (!evidence.adapters.length || evidence.adapters.some(adapter => adapter.isFallbackAdapter)) {
    throw new Error('Inference did not request a hardware WebGPU device');
  }
  return output;
}'''


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def run_generation(page, *, mode, digit, steps, seed, readable):
    page.select_option('#mode', mode)
    if mode == 'conditional':
        page.select_option('#digit', str(digit))
    page.select_option('#steps', str(steps))
    page.fill('#seed', str(seed))
    page.locator('#readable').set_checked(readable)
    page.click('#generate')
    page.wait_for_function("!document.querySelector('#fields').disabled", timeout=120_000)
    status = page.locator('#status').inner_text()
    if not status.startswith('生成完成') or page.locator('#progress').evaluate('(el) => el.value') != steps:
        raise RuntimeError(status)
    return status, page.locator('#result').evaluate('(el) => el.toDataURL()')


def verify_quality_ui(browser, url, output):
    context = browser.new_context(viewport={'width': 1216, 'height': 850})
    page = context.new_page()
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.goto(url, wait_until='domcontentloaded')
    assert page.locator('#readable').is_checked()

    def classify_canvas():
        return page.evaluate("""async () => {
          const {prepareRuntime, loadQualityClassifier} = await import('./runtime.js?v=2');
          window.qualityTestClassifier ??= await loadQualityClassifier(await prepareRuntime());
          const pixels = document.querySelector('#result').getContext('2d').getImageData(0, 0, 28, 28).data;
          const tensor = Float32Array.from({length: 784}, (_, i) => pixels[i * 4] / 127.5 - 1);
          const scores = await window.qualityTestClassifier.probabilities(tensor);
          const peak = Math.max(...scores);
          return {predicted: scores.indexOf(peak), confidence: peak, target_9: scores[9]};
        }""")

    seed = 3520072520
    comparison = Image.new('RGB', (450, 288), '#f2f4f3')
    draw = ImageDraw.Draw(comparison)
    draw.text((150, 24), 'Baseline', fill='#152722', anchor='mm')
    draw.text((308, 24), 'Improved', fill='#152722', anchor='mm')
    conditional = []
    for row, steps in enumerate((10, 200)):
        draw.text((74, 105 + 124 * row), f'{steps} steps', fill='#152722', anchor='rm')
        pair = []
        for checked in (False, True):
            case = {'mode': 'conditional', 'digit': 9, 'steps': steps, 'seed': seed, 'readable': checked}
            status, image = run_generation(page, **case)
            scores = classify_canvas()
            assert scores['predicted'] == (9 if checked else 7), scores
            if checked:
                assert scores['target_9'] >= .9 and '重采' not in status, status
            raw = base64.b64decode(image.split(',', 1)[1])
            thumb = Image.open(BytesIO(raw)).convert('RGB').resize((112, 112), Image.Resampling.NEAREST)
            comparison.paste(thumb, (94 + 158 * int(checked), 49 + 124 * row))
            pair.append({**case, 'status': status, 'classifier': scores,
                         'ui_seconds': float(page.locator('#generate-time').inner_text().split()[0])})
            if steps == 10 and checked:
                assert run_generation(page, **case)[1] == image
                page.screenshot(path=output / 'digit9.png', full_page=True)
        conditional.extend(pair)
    comparison.save(output / 'seed_3520072520.png')

    case = {'mode': 'unconditional', 'digit': None, 'steps': 10, 'seed': 412515819}
    old_status, old_image = run_generation(page, **case, readable=False)
    old_scores = classify_canvas()
    status, new_image = run_generation(page, **case, readable=True)
    scores = classify_canvas()
    assert old_scores['confidence'] < .9 <= scores['confidence'], (old_scores, scores)
    assert '重采 1 次' in status and new_image != old_image
    assert run_generation(page, **case, readable=True)[1] == new_image
    assert not errors, errors
    context.close()
    return {'conditional': conditional, 'unconditional': {
        **case, 'baseline': {'status': old_status, 'classifier': old_scores},
        'readable': {'status': status, 'classifier': scores}, 'retry_reproduced': True,
    }}


def verify_ui(browser, url, output):
    context = browser.new_context(viewport={'width': 1216, 'height': 850})
    page = context.new_page()
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.goto(url, wait_until='domcontentloaded')
    assert page.locator('#digit option').all_text_contents() == list('0123456789')
    assert page.locator('#steps option').all_text_contents() == ['10', '20', '50', '200']
    def run(mode, seed):
        return run_generation(page, mode=mode, digit=7, steps=10, seed=seed, readable=False)[1]

    first = run('conditional', 2026)
    assert run('conditional', 2026) == first
    assert run('conditional', 2027) != first
    run('conditional', 2026)
    page.screenshot(path=output / 'desktop.png', full_page=True)
    unconditioned = run('unconditional', 2026)
    assert page.locator('#digit').is_disabled() and unconditioned != first
    page.set_viewport_size({'width': 390, 'height': 844})
    assert page.evaluate('document.documentElement.scrollWidth === innerWidth')
    page.screenshot(path=output / 'narrow.png', full_page=True)
    assert not errors, errors
    context.close()

    context = browser.new_context()
    context.add_init_script("Object.defineProperty(Navigator.prototype, 'gpu', {get: () => undefined})")
    page = context.new_page()
    page.goto(url, wait_until='domcontentloaded')
    page.locator('#status[data-error]').wait_for()
    message = page.locator('#status').inner_text()
    assert 'WebGPU' in message
    context.close()
    return {'same_seed_equal_canvas': True, 'changed_seed_changes_canvas': True,
            'both_modes_complete': True, 'no_horizontal_overflow_at_390px': True,
            'webgpu_missing_simulation': message}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8280/')
    parser.add_argument('--output', type=Path, default=Path('experiments/web_validation/browser'))
    parser.add_argument('--channel', choices=('chrome', 'msedge'), default='chrome')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--headed', action='store_true')
    parser.add_argument('--quality-only', action='store_true', help='Run the deployed stroke and retry regressions only')
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('repeats must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=args.channel, headless=not args.headed)
        result = {'url': args.url, 'browser': args.channel, 'version': browser.version,
                  'headless': not args.headed, 'os': platform.platform(), 'batch_size': 1,
                  'repeats': args.repeats, 'modes': {}}
        if args.quality_only:
            result['quality'] = verify_quality_ui(browser, args.url, args.output)
            write_json(args.output / 'results.json', result)
            print(f'Quality regressions passed on {args.url}', flush=True)
            browser.close()
            return
        for mode in ('unconditional', 'conditional'):
            context = browser.new_context()
            page = context.new_page()
            page.goto(args.url, wait_until='domcontentloaded')
            print(f'{mode}: loading, comparing and benchmarking {args.url}', flush=True)
            data = page.evaluate(RUN_MODE, {'mode': mode, 'repeats': args.repeats})
            png = base64.b64decode(data.pop('finalPng').split(',', 1)[1])
            Image.open(BytesIO(png)).verify()
            (args.output / f'{mode}-browser.png').write_bytes(png)
            data['median_ms'] = {steps: median(values) for steps, values in data['timings'].items()}
            result['modes'][mode] = data
            write_json(args.output / 'results.json', result)
            print(mode, data['singleError'], data['finalError'], data['median_ms'], flush=True)
            context.close()
        profiling_context = browser.new_context()
        profiling_context.add_init_script(COUNT_GPU_CALLS)
        profile_page = profiling_context.new_page()
        profile_page.goto(args.url, wait_until='domcontentloaded')
        result['webgpu_dispatch'] = profile_page.evaluate(VERIFY_GPU)
        profiling_context.close()
        result['ui'] = verify_ui(browser, args.url, args.output)
        write_json(args.output / 'results.json', result)
        browser.close()


if __name__ == '__main__':
    main()
