import {alphaBars, candidateSeed, gaussianNoise, sampleDDIM, uniformTimes} from './ddim.js?v=2';

const RUNTIME = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
const MODELS = new URL('./models/', import.meta.url);
const f32 = Math.fround;

async function checkedFetch(url, label) {
  try {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return response;
  } catch (error) {
    throw new Error(`${label}读取失败（${error.message}）。请检查网络连接后重试。`);
  }
}

export async function prepareRuntime() {
  if (!globalThis.isSecureContext) throw new Error('WebGPU 需要 HTTPS 或 localhost。');
  if (!navigator.gpu) throw new Error('此浏览器未提供 WebGPU。请使用新版 Chrome 或 Edge，并开启图形加速。');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('浏览器未找到可用的 WebGPU 适配器。请检查图形加速或显卡驱动。');
  if (adapter.info?.isFallbackAdapter) {
    throw new Error('浏览器只提供了软件 WebGPU 适配器。请开启图形加速并检查显卡驱动。');
  }
  let ort;
  try {
    ort = await import(`${RUNTIME}ort.webgpu.min.mjs`);
  } catch (error) {
    throw new Error(`ONNX Runtime Web 下载失败（${error.message}）。请检查网络连接后重试。`);
  }
  ort.env.wasm.wasmPaths = RUNTIME;
  ort.env.wasm.numThreads = 1;  // GitHub Pages need not set cross-origin isolation headers.
  ort.env.webgpu.adapter = adapter;
  const config = await (await checkedFetch(new URL('config.json?v=2', MODELS), '采样配置')).json();
  return {ort, adapter, config, bars: alphaBars(config.schedule)};
}

async function openModel(ort, {url}, fileLabel) {
  const bytes = await (await checkedFetch(new URL(url, MODELS), fileLabel)).arrayBuffer();
  return ort.InferenceSession.create(bytes, {executionProviders: ['webgpu']});
}

async function readOutput(session, feeds, name) {
  try {
    const result = await session.run(feeds);
    const output = result[name];
    try {
      return Float32Array.from(await output.getData());
    } finally {
      output.dispose();
    }
  } finally {
    Object.values(feeds).forEach(tensor => tensor.dispose());
  }
}

export async function loadNetwork(runtime, mode) {
  const {ort, config} = runtime;
  if (!Object.hasOwn(config.models, mode)) throw new RangeError('生成模式无效');
  const session = await openModel(ort, config.models[mode], '模型权重');
  const conditioned = mode === 'conditional';

  async function predict(image, t, label) {
    const feeds = {
      x_t: new ort.Tensor('float32', image, [1, 1, 28, 28]),
      t: new ort.Tensor('float32', Float32Array.of(t), [1]),
    };
    if (conditioned) feeds.labels = new ort.Tensor('int32', Int32Array.of(label), [1]);
    return readOutput(session, feeds, 'epsilon');
  }

  return {predict, release: () => session.release()};
}

export async function loadQualityClassifier({ort, config}) {
  const session = await openModel(ort, config.quality.classifier, '字形检查模型');
  async function probabilities(image) {
    const feeds = {image: new ort.Tensor('float32', image, [1, 1, 28, 28])};
    const logits = await readOutput(session, feeds, 'logits');
    if (logits.length !== 10 || !logits.every(Number.isFinite)) {
      throw new Error('字形检查模型返回了无效结果');
    }
    const peak = Math.max(...logits);
    const weights = Array.from(logits, value => Math.exp(value - peak));
    const total = weights.reduce((sum, value) => sum + value, 0);
    return weights.map(value => value / total);
  }
  return {probabilities, release: () => session.release()};
}

export function generate(runtime, network, {mode, digit, steps, initialNoise, onProgress,
                                            guidance = runtime.config.guidance}) {
  const {config, bars} = runtime;
  if (!config.supported_steps.includes(steps)) throw new RangeError('采样步数无效');
  const conditioned = mode === 'conditional';
  if (conditioned && (!Number.isInteger(digit) || digit < 0 || digit > 9)) {
    throw new RangeError('目标数字需为 0 至 9');
  }
  const times = uniformTimes(config.schedule.timesteps, steps);
  async function predict(image, t) {
    const epsilon = await network.predict(image, t, digit);
    if (conditioned && guidance !== 1) {
      const base = await network.predict(image, t, config.null_digit);
      return epsilon.map((value, i) => f32(base[i] + f32(guidance * f32(value - base[i]))));
    }
    return epsilon;
  }
  return sampleDDIM({initialNoise, times, bars, predict, onProgress});
}

export async function generateReadable(runtime, network, classifier,
                                       {mode, digit, steps, seed, onAttempt, onProgress}) {
  const {guidance, threshold, max_attempts: limit} = runtime.config.quality;
  // Validate the original seed before deriving retries.
  let initialNoise = gaussianNoise(seed);
  let best;
  for (let i = 0; i < limit; i += 1) {
    const attempt = i + 1;
    if (i) initialNoise = gaussianNoise(candidateSeed(seed, i));
    onAttempt?.(attempt, limit, initialNoise);
    const image = await generate(runtime, network, {mode, digit, steps, initialNoise, guidance, onProgress});
    const probabilities = await classifier.probabilities(image);
    const score = mode === 'conditional' ? probabilities[digit] : Math.max(...probabilities);
    if (score >= threshold) return {image, attempts: attempt, usedAttempt: attempt, accepted: true};
    if (!best || score > best.score) best = {image, score, usedAttempt: attempt};
  }
  return {image: best.image, attempts: limit, usedAttempt: best.usedAttempt, accepted: false};
}
