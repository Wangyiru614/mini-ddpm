// 0..999 are training indices. The clean endpoint is represented by -1.
const PIXELS = 28 * 28;
const f32 = Math.fround;

export function alphaBars({timesteps, beta_start, beta_end}) {
  let product = 1;
  return Float64Array.from({length: timesteps}, (_, t) => {
    const beta = beta_start + (beta_end - beta_start) * t / (timesteps - 1);
    product *= 1 - beta;
    return product;
  });
}

export function uniformTimes(timesteps, steps) {
  if (!Number.isInteger(steps) || steps < 2 || steps > timesteps) {
    throw new RangeError('采样步数无效');
  }
  return Array.from({length: steps}, (_, i) =>
    Math.round((timesteps - 1) * (steps - 1 - i) / (steps - 1)));
}

export function gaussianNoise(seed) {
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) {
    throw new RangeError('种子需为 0 至 4294967295 的整数');
  }
  // Mulberry32 and Box–Muller. The shared Python fixture uses bytes from disk.
  let state = seed >>> 0;
  function uniform() {
    state = (state + 0x6d2b79f5) >>> 0;
    let bits = Math.imul(state ^ (state >>> 15), state | 1);
    bits ^= bits + Math.imul(bits ^ (bits >>> 7), bits | 61);
    return (((bits ^ (bits >>> 14)) >>> 0) + 0.5) / 4294967296;
  }
  const noise = new Float32Array(PIXELS);
  for (let i = 0; i < PIXELS; i += 2) {
    const radius = Math.sqrt(-2 * Math.log(uniform()));
    const angle = 2 * Math.PI * uniform();
    noise[i] = radius * Math.cos(angle);
    noise[i + 1] = radius * Math.sin(angle);
  }
  return noise;
}

// The first attempt uses the requested seed. Retries traverse distinct uint32 seeds.
export function candidateSeed(seed, attemptIndex) {
  return (seed + Math.imul(attemptIndex, 0x9e3779b9)) >>> 0;
}

export function grayscale(x) {
  return Math.round((Math.max(-1, Math.min(1, x)) + 1) * 127.5);
}

export async function sampleDDIM({initialNoise, times, bars, predict, onProgress}) {
  if (!(initialNoise instanceof Float32Array) || initialNoise.length !== PIXELS ||
      !initialNoise.every(Number.isFinite)) {
    throw new TypeError('初始噪声需为 784 个有限的 Float32 数值');
  }
  let image = initialNoise.slice();
  for (let i = 0; i < times.length; i += 1) {
    const t = times[i];
    const s = times[i + 1] ?? -1;
    const eps = await predict(image, t);
    const at = bars[t];
    const as = s >= 0 ? bars[s] : 1;
    const signalT = f32(Math.sqrt(at));
    const noiseT = f32(Math.sqrt(1 - at));
    const signalS = f32(Math.sqrt(as));
    const noiseS = f32(Math.sqrt(1 - as));
    const next = new Float32Array(PIXELS);
    for (let j = 0; j < PIXELS; j += 1) {
      const estimate = f32(f32(image[j] - f32(noiseT * eps[j])) / signalT);
      const x0 = Math.max(-1, Math.min(1, estimate));
      const consistentEps = f32(f32(image[j] - f32(signalT * x0)) / noiseT);
      next[j] = f32(f32(signalS * x0) + f32(noiseS * consistentEps));
    }
    image = next;
    if (onProgress) await onProgress(i + 1, times.length, image);
  }
  if (!image.every(Number.isFinite)) throw new Error('去噪结果含有非有限值');
  return image;
}
