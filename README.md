# WebGPU Agent

![演示：离线加载主模型并流式回答](docs/demo.gif)

在浏览器中运行的端侧大语言模型对话应用：**模型权重、推理计算与流式输出全部在本机完成，不经过任何后端，也不需要向服务器发送数据**。

基于 [Transformers.js](https://github.com/huggingface/transformers.js) 官方 WebGPU 示例改造，换用了更适合端侧中文问答的 LFM2.5-350M-Instruct，并把模型权重、ONNX Runtime WASM 运行时和 MathJax 全部本地化，做到**断网可用**。

- 前端：React 19 + TypeScript + Vite 8 + Tailwind CSS 4
- 推理：`@huggingface/transformers` 4.2 + ONNX Runtime Web（WebGPU 加速，WASM 多线程兜底）
- 隔离：推理全程在 Web Worker 中执行，主线程只负责 UI，不阻塞渲染

![界面截图：离线加载 LFM2.5-350M-Instruct 并流式作答](docs/screenshot-chat.png)

## 功能特性

- **纯端侧推理**：WebGPU 加速，输入与生成结果不离开浏览器；支持流式打字机输出、实时 tokens/s 统计、随时中断生成。
- **真正的离线可用**：不只是权重，连 ORT 的 WASM 运行时与 MathJax 公式渲染资源都已落到本地，断网时不发起任何外网请求。
- **模型来源自动探测**：默认 `auto` 模式——本地有 `models/` 权重就离线加载；没有则自动回退 Hugging Face 在线下载（带进度条）。也可用 `local` / `remote` 强制指定。
- **双模型 + 自动兜底**：主模型 `LFM2.5-350M-Instruct (q4)`；在 GPU / 驱动不兼容的机器上会自动（或手动）切到 `SmolLM2-135M-Instruct` 兼容模型，演示不会红屏。
- **流式渲染性能优化**：主线程用 `requestAnimationFrame` 合帧提交，配合 `React.memo` 隔离历史消息，避免高频 token 回调反复触发 Markdown / MathJax 全量解析。
- **异常可恢复**：加载失败、模型缺失、Worker 线程报错都会明确提示并恢复按钮状态，无需刷新页面即可重试。

## 快速开始

环境要求：Node.js ≥ 20、pnpm；浏览器建议使用支持 WebGPU 的新版 Chrome / Edge（需开启硬件加速）。

```bash
pnpm install
pnpm dev
```

打开 http://localhost:5173，点击「加载主模型」即可。

- 本地没有权重时，`auto` 模式会从 Hugging Face 下载模型（主模型约 280MB，首次需要联网）。
- 想获得**完全离线**的演示效果，先下载权重到 `models/`：

```bash
pnpm fetch:models          # 下载主模型 + 兼容模型到 <项目根>/models（支持断点续传）
pnpm dev                   # 再次启动会自动探测到本地权重，直接离线加载
```

也可以只下载主模型：`pnpm fetch:models -- --only primary`，或加 `-- --dry-run` 先查看文件清单与体积。

## 模型来源配置

在项目根目录创建 `.env.local`（可参考 `.env.example`）：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `VITE_MODEL_SOURCE` | `auto` | `auto`：本地优先、缺失回退在线；`local`：只用本地，缺失直接报错；`remote`：只在 Hugging Face 下载 |
| `VITE_LOCAL_MODEL_PATH` | `/models/` | 本地模型路由前缀，需与 Vite 插件路由一致 |
| `WEBGPU_MODEL_ROOT` | `<项目根>/models` | 磁盘上的权重根目录（Vite 插件读取） |
| `WEBGPU_MODEL_ROUTE` | `/models/` | Vite 插件对外暴露的路由前缀 |
| `VITE_HF_ENDPOINT` | `https://huggingface.co` | 可选，在线下载使用的 Hugging Face 镜像端点（如 `https://hf-mirror.com`）；下载脚本对应 `HF_ENDPOINT` 环境变量 |

> 注意：`VITE_*` 变量在构建时注入；`WEBGPU_MODEL_ROOT` 只在 `dev` / `preview` 服务端读取。

## 常用命令

| 命令 | 作用 |
| --- | --- |
| `pnpm dev` | 启动开发服务器（挂载本地模型路由） |
| `pnpm build` | TypeScript 检查 + 生产构建；产物不含权重（`models/` 不会打进 `dist`） |
| `pnpm preview` | 预览生产构建（同样挂载本地模型路由） |
| `pnpm lint` | ESLint 检查 |
| `pnpm fetch:models` | 下载离线权重到 `models/`（断点续传 + 大小校验 + 失败重试） |

## 架构

```mermaid
flowchart LR
  subgraph Main["主线程（React UI）"]
    UI[聊天界面 / 进度条 / 性能指标]
    RAF[rAF 合帧缓冲<br/>每帧只提交一次状态]
  end

  subgraph Worker["Web Worker（推理线程）"]
    W[worker.js<br/>模型来源解析 / 加载 / 预热 / 生成]
    TS[TextStreamer<br/>逐 token 回调]
  end

  subgraph Runtime["推理运行时"]
    TJS[Transformers.js 4.2]
    ORT[ONNX Runtime Web<br/>WebGPU / WASM]
  end

  subgraph Assets["本地资源（同源）"]
    M[(models/ 权重<br/>LFM2.5-350M / SmolLM2-135M)]
    O[public/ort/ WASM 运行时]
    MJ[public/mathjax/ 公式渲染]
  end

  UI -- postMessage: load / generate / interrupt --> W
  W --> TJS --> ORT
  TJS -. 读取权重 .-> M
  ORT -. 加载 WASM .-> O
  W -- update / ready / fallback --> RAF --> UI
  TS --> W
  UI -. 公式渲染 .-> MJ

  Vite[Vite 插件<br/>vite-plugin-local-models] -. 将 /models/* 映射到磁盘 .-> M
```

推理链路：

1. 主线程创建 Worker，`postMessage({ type: "load" })`。
2. Worker 按 `VITE_MODEL_SOURCE` 探测本地 `/models/<repo-id>/config.json`，决定走本地还是远程。
3. `AutoTokenizer` + `AutoModelForCausalLM` 加载模型，随后执行一次 **加载 + 预热**（用 dummy 输入跑 1 个 token），把「加载成功但一推理就崩」的问题提前暴露在加载阶段。
4. 生成时 `TextStreamer` 逐 token 回传，主线程用 rAF 合帧追加到消息列表。
5. 主模型加载 / 预热失败：Worker 回报 `fallback`，页面带上 `?compat=1` 重载，在干净环境里加载兼容模型（详见下文「降级策略」）。

## 关键工程问题与解法

### 1. 离线可用 ≠ 把权重放到本地

只本地化权重仍然会在断网时失败，因为还有两处硬编码的 CDN 依赖：

| 漏洞 | 表现 | 解法 |
| --- | --- | --- |
| ORT WASM 走 jsdelivr | 断网卡在拉 `ort-wasm-simd-threaded.asyncify.wasm` | 拷贝到 `public/ort/`，在 worker 顶部覆盖 `env.backends.onnx.wasm.wasmPaths` |
| MathJax 走 jsdelivr | 断网时公式渲染失败并留下外网请求 | 拷贝到 `public/mathjax/`，`MathJaxContext` 的 `src` 指向本地 |
| 浏览器 Cache 副本 | 本地文件仍往 Cache API 存一份 GB 级副本 | 本地模式关闭 `env.useBrowserCache` |
| WASM 多线程需要跨源隔离 | 缺 COOP/COEP 时 ORT 退回单线程，回退 CPU 的算子极慢 | dev / preview 服务统一附加 COOP + COEP 响应头 |

验证结果：本地模式下 `/models/*` 与 `/ort/*` 全部同源 200，Hugging Face、ORT CDN、MathJax CDN 请求均为 0。

### 2. 模型选型靠实测，而不是看参数量

在这套运行时（transformers.js 4.2.0 + onnxruntime-web 1.26-dev）上，**WebGPU 的 fp16 计算路径在本机产出坏 logits**，fp32 路径正常。实测矩阵、失败案例与最终选型（LFM2.5-350M + q4，约 116 tok/s）见 [docs/MODEL-SELECTION.md](docs/MODEL-SELECTION.md)。

### 3. 降级必须在干净的浏览上下文里进行

主模型由于驱动 / 显存 / 运行时组合失败后，ORT 的 WebGPU EP 可能已经整体失效：此时在同一 Worker 里换模型、甚至重建 Worker 都救不回来（实测连 `requestAdapter` 都会失败）。因此降级策略是：Worker 上报原因 → 主线程把原因写入 `sessionStorage` 并带 `?compat=1` 重载页面 → 在全新上下文加载兼容模型。界面会如实显示当前模型、权重来源与降级原因。

### 4. 高频流式输出的渲染开销

Worker 每秒可产生上百次 `update` 消息。若每条都 `setMessages`，整段聊天记录都会重新执行 `marked.parse` + `DOMPurify.sanitize` + MathJax 渲染，输出越长越卡。优化为：

- 主线程把一帧内的多条 `update` 累积到缓冲区，用 `requestAnimationFrame` 每帧统一提交一次；
- `Message` 组件用 `React.memo` 包裹，历史消息 props 不变时跳过重渲染，只有正在流式输出的最后一条会被重新解析；
- 正确处理了 `thinking → answering` 分界在合帧后的 `answerIndex` 偏移计算。

更多诊断过程与复现实验记录见 [docs/OPTIMIZATION.md](docs/OPTIMIZATION.md)。

## 模型

| 角色 | 模型 | 量化 | 体积 | 说明 |
| --- | --- | --- | --- | --- |
| 主模型 | `onnx-community/LFM2.5-350M-ONNX` | q4（fp32 计算） | 约 280MB | 中文问答正常，WebGPU 下约 116 tok/s |
| 兼容模型 | `onnx-community/SmolLM2-135M-Instruct-ONNX` | q4 | 约 172MB | 秒级就绪，作为低配 / 异常机器兜底，英文语料为主 |

解码采用贪心（`do_sample: false`）+ `repetition_penalty: 1.1`，保证演示输出确定、可复现。

## 目录结构

```text
.
├─ src/
│  ├─ App.tsx                  # 主界面、Worker 通信、rAF 合帧、降级重载
│  ├─ worker.js                # Web Worker：模型来源解析、加载预热、流式生成
│  └─ components/              # Chat / Message(memo) / Progress / 图标
├─ public/
│  ├─ ort/                     # 本地化的 ONNX Runtime WASM（asyncify 变体）
│  └─ mathjax/                 # 本地化的 MathJax 与语音资源
├─ scripts/fetch-model.mjs     # 离线权重下载脚本（无第三方依赖）
├─ vite-plugin-local-models.ts # 将 /models/* 映射到磁盘（支持 Range、防目录穿越）
├─ docs/
│  ├─ MODEL-SELECTION.md       # 量化精度实测矩阵与选型记录
│  └─ OPTIMIZATION.md          # 稳定性与性能优化全过程
├─ .env.example
└─ vite.config.ts
```

## 部署说明

`pnpm build` 产出纯静态的 `dist/`，可直接托管到任意静态站点。产物不包含模型权重：

- 没有 `/models/` 的环境：`auto` 模式会从 Hugging Face 在线加载（首次约 280MB）。
- 需要离线部署时：把 `models/` 目录单独托管到站点的 `/models/` 路径下（或使用 `pnpm preview` 配合 `WEBGPU_MODEL_ROOT`）。

## 已知限制

- 需要支持 WebGPU 的浏览器（新版 Chrome / Edge），且开启硬件加速。
- 350M 参数模型适合演示端侧推理链路，复杂推理与长文能力有限。
- 当前单轮对话每次请求重新 prefill，尚未启用 KV Cache 复用；`past_key_values` 的缓存位已在代码中预留。
- 兼容模型以英文语料为主，中文能力较弱，仅用于保证链路可演示。

## 致谢与许可

- 上游示例：[huggingface/transformers.js-examples](https://github.com/huggingface/transformers.js-examples)（Apache-2.0）
- 模型：[LFM2.5-350M](https://huggingface.co/onnx-community/LFM2.5-350M-ONNX)、[SmolLM2-135M](https://huggingface.co/onnx-community/SmolLM2-135M-Instruct-ONNX)

本项目基于 Apache-2.0 许可发布，详见 [LICENSE](LICENSE)。
