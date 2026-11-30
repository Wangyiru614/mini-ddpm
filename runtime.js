import {alphaBars, sampleDDIM, uniformTimes} from './ddim.js';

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

export async function prepareRuntime({profile} = {}) {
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
  if (profile) ort.env.webgpu.profiling = {mode: 'default', ondata: profile};
  const config = await (await checkedFetch(new URL('config.json', MODELS), '采样配置')).json();
  return {ort, adapter, config, bars: alphaBars(config.schedule)};
}

export async function loadNetwork(runtime, mode) {
  const {ort, config} = runtime;
  if (!Object.hasOwn(config.models, mode)) throw new RangeError('生成模式无效');
  const bytes = await (await checkedFetch(new URL(config.models[mode].url, MODELS), '模型权重')).arrayBuffer();
  const session = await ort.InferenceSession.create(bytes, {executionProviders: ['webgpu']});
  const conditioned = mode === 'conditional';

  async function predict(image, t, label) {
    const feeds = {
      x_t: new ort.Tensor('float32', image, [1, 1, 28, 28]),
      t: new ort.Tensor('float32', Float32Array.of(t), [1]),
    };
    if (conditioned) feeds.labels = new ort.Tensor('int32', Int32Array.of(label), [1]);
    try {
      const {epsilon} = await session.run(feeds);
      try {
        return Float32Array.from(await epsilon.getData());
      } finally {
        epsilon.dispose();
      }
    } finally {
      Object.values(feeds).forEach(tensor => tensor.dispose());
    }
  }

  return {predict, release: () => session.release()};
}

export function generate(runtime, network, {mode, digit, steps, initialNoise, onProgress}) {
  const {config, bars} = runtime;
  if (!config.supported_steps.includes(steps)) throw new RangeError('采样步数无效');
  const conditioned = mode === 'conditional';
  if (conditioned && (!Number.isInteger(digit) || digit < 0 || digit > 9)) {
    throw new RangeError('目标数字需为 0 至 9');
  }
  const times = uniformTimes(config.schedule.timesteps, steps);
  async function predict(image, t) {
    const epsilon = await network.predict(image, t, digit);
    if (conditioned && config.guidance !== 1) {
      const base = await network.predict(image, t, config.null_digit);
      return epsilon.map((value, i) => f32(base[i] + f32(config.guidance * f32(value - base[i]))));
    }
    return epsilon;
  }
  return sampleDDIM({initialNoise, times, bars, predict, onProgress});
}
