import {gaussianNoise, grayscale} from './ddim.js';
import {generate, loadNetwork, prepareRuntime} from './runtime.js';

const byId = id => document.getElementById(id);
const form = byId('controls');
const fields = byId('fields');
const mode = byId('mode');
const digit = byId('digit');
const steps = byId('steps');
const seed = byId('seed');
const canvas = byId('result');
const context = canvas.getContext('2d');
const progress = byId('progress');
const status = byId('status');
const loadTime = byId('load-time');
const generateTime = byId('generate-time');
const models = new Map();
let runtime;

function render(image, label) {
  const pixels = context.createImageData(28, 28);
  for (let i = 0; i < image.length; i += 1) {
    const value = grayscale(image[i]);
    pixels.data.set([value, value, value, 255], i * 4);
  }
  context.putImageData(pixels, 0, 0);
  canvas.setAttribute('aria-label', label);
}

function showStatus(message, error = false) {
  status.textContent = message;
  status.toggleAttribute('data-error', error);
}

function timesText(milliseconds) {
  return `${(milliseconds / 1000).toFixed(2)} s`;
}

function updateMode() {
  digit.disabled = mode.value !== 'conditional';
  const cached = models.get(mode.value);
  loadTime.textContent = cached ? timesText(cached.load) : '–';
}

function reportAvailability() {
  if (location.protocol === 'file:') {
    showStatus('请通过 HTTPS 或 localhost 打开网页，浏览器无法从本地文件直接加载模型。', true);
  } else if (!globalThis.isSecureContext || !navigator.gpu) {
    showStatus(!globalThis.isSecureContext ? 'WebGPU 需要 HTTPS 或 localhost。' :
      '此浏览器未提供 WebGPU。请使用新版 Chrome 或 Edge，并开启图形加速。', true);
  }
}

mode.addEventListener('change', updateMode);
byId('random-seed').addEventListener('click', () => {
  seed.value = crypto.getRandomValues(new Uint32Array(1))[0];
});
form.addEventListener('submit', async event => {
  event.preventDefault();
  if (fields.disabled) return;
  const selected = mode.value;
  const label = Number(digit.value);
  const count = Number(steps.value);
  const randomSeed = seed.valueAsNumber;
  fields.disabled = true;
  form.setAttribute('aria-busy', 'true');
  progress.max = count;
  progress.value = 0;
  generateTime.textContent = '–';
  try {
    if (!models.has(selected)) {
      showStatus('正在加载 WebGPU 推理环境与模型权重…');
      const start = performance.now();
      runtime ??= await prepareRuntime();
      const network = await loadNetwork(runtime, selected);
      models.set(selected, {network, load: performance.now() - start});
    }
    const {network, load} = models.get(selected);
    loadTime.textContent = timesText(load);
    const initialNoise = gaussianNoise(randomSeed);
    render(initialNoise, '初始高斯噪声');
    showStatus(`采样中 · 0 / ${count}`);
    const start = performance.now();
    const image = await generate(runtime, network, {
      mode: selected, digit: label, steps: count, initialNoise,
      onProgress(done, total, intermediate) {
        progress.value = done;
        if (done === 1 || done % 5 === 0 || done === total) {
          showStatus(`采样中 · ${done} / ${total}`);
          render(intermediate, `采样进度 ${done} / ${total}`);
        }
      },
    });
    generateTime.textContent = timesText(performance.now() - start);
    render(image, selected === 'conditional' ? `以数字 ${label} 为目标生成的手写图像` : '无条件生成的手写数字图像');
    showStatus(`生成完成 · ${count} 步 · 种子 ${randomSeed}`);
  } catch (error) {
    showStatus(`生成失败。${error.message}`, true);
  } finally {
    fields.disabled = false;
    form.removeAttribute('aria-busy');
  }
});

updateMode();
reportAvailability();
