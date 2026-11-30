# mini-DDPM WebGPU

[打开生成器](https://wangyiru614.github.io/mini-ddpm/)

## 在浏览器生成数字

使用开启图形加速的 Chrome 或 Edge 打开网页。选择无条件生成或指定 0–9，设置 10、20、50、200 个 DDIM 步及随机种子，再点击生成。采样在当前浏览器中运行，进度条旁显示首次会话加载与本次生成耗时。重新输入相同设置与种子可复现该浏览器的结果。首次运行需要下载相应 ONNX 权重及固定版本的 ONNX Runtime Web 1.31.1。

### 提高字形可辨性

网页默认开启此选项。指定数字模式从第一步起使用 CFG = 6，加强目标标签对笔画的引导。两种模式都在浏览器用一个独立训练的 MNIST 分类器检查成图。无条件模式取最高类别概率，指定数字模式取目标类别概率。低于 0.90 时从固定种子派生新噪声，最多生成三张候选，每次使用所选 DDIM 步数。先达到阈值的图直接显示。若三张均低于阈值，显示得分最高的图并提示可能难以辨认或与目标不符。重采次数显示在进度条下，并计入本次生成耗时。首次加载耗时对应 U-Net 会话，字形检查模型只在启用选项时加载一次。

关闭此选项可运行报告的未筛选基线。指定数字模式恢复 CFG = 2，两个模式都只生成一次。浏览器生成结果取决于模式、目标数字、步数、种子和是否启用此选项。

## 本地预览与发布

完整实验包从项目根目录执行 `python -m http.server 8280 --directory web --bind 127.0.0.1`，GitHub 上的网页仓库从根目录执行 `python -m http.server 8280 --bind 127.0.0.1`。浏览器访问 `http://127.0.0.1:8280/`。部署到 GitHub Pages 时，把网页文件和 `models/` 放在分支的网页根目录，添加 `.nojekyll`，在 Settings → Pages → Build and deployment 选 Deploy from a branch、`main`、`/(root)`。相对路径支持 `/mini-ddpm/` 子路径。网页通过 jsDelivr 获取 ORT 固定版本，单线程 WASM 初始化无需配置跨源隔离响应头。请求模型前会检查 WebGPU 和硬件适配器。

## 重建 ONNX 和验证

完整项目根目录自带两份 PyTorch 检查点，命令如下。网页仓库中对应的导出脚本与 Python 模块放在 `python/`，可用 `--unconditional`、`--conditional` 与 `--output` 显式指定文件和输出目录。

```powershell
python -m pip install -r requirements-web.txt
python export_web.py
python verification/verify_browser.py --url http://127.0.0.1:8280/ --output experiments/web_validation/local
```

导出使用 opset 17 和固定批量 1。`x_t` 与 `epsilon` 均为 `[1,1,28,28]` 的 float32。`t` 为 `[1]` 的 float32，传入训练索引 `0…999`，其中 `0` 对应论文的第 1 步。条件模型还接收 `[1]` 的 int32 `labels`，0–9 对应数字，10 是内部 CFG 空标签。无条件模式每步调用一次 U-Net，条件模式每步调用条件预测与空标签预测。字形检查模型接收 `[1,1,28,28]` float32 `image`，输出 `[1,10]` float32 `logits`。网页的 DDIM 设为 η=0，沿均匀时间子序列更新，干净终点使用 `-1` 约定。

`models/parity/initial-noise.f32` 是共用的 `[1,1,28,28]` 小端 float32 噪声。`fixture.json` 给出 SHA-256、条件标签 7、完整 50 步序列以及训练的累计 α。另有 PyTorch 的单步输出、最终张量和 PNG。验证脚本使用这些字节比较浏览器与 Python，并用网页独立的随机种子功能做重复生成检查。源码入口为 `app.js`、`ddim.js` 和 `runtime.js`。

### 断笔回归与配对检查

用实际公开网页复查种子 `3520072520`、目标 9 的 10 步和 200 步。基线两张都被判为 7。开启改善后，两张的上半圈均闭合，并在首个候选得到 9。无条件种子 `412515819` 的 10 步测试验证了重采与复现。运行下列命令可重现：

```powershell
python verification/verify_browser.py --quality-only --url https://wangyiru614.github.io/mini-ddpm/ --output experiments/web_quality/public
```

配对测试取另 300 个浏览器种子，条件模式每类 30 张。使用一份重新训练的评价 CNN（训练种子 8319，5 轮，真实 MNIST 测试集准确率 98.8%）。无条件 10 步、50 步的高置信样本由 220、244 张增至 261、277 张。条件 10 步、50 步的目标命中数由 277、269 张增至 300、300 张。关闭重采、仅将 CFG 提至 6 时命中 294、295 张。高置信定义为评价 CNN 的最高类别概率至少 0.9，是可辨性的近似指标。

```powershell
python classifier.py --output runs/quality-judge --seed 8319 --epochs 5 --threads 4
python verification/evaluate_web_quality.py --judge runs/quality-judge/classifier.pt --device xpu
```
