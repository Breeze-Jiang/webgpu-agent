# 稳定性与性能优化记录

目标：在不改变「React + Web Worker + Transformers.js」整体结构的前提下，保证浏览器端侧推理项目在真实机器上可加载、可生成、错误可恢复，并且断网可用。

## 第一轮：恢复能力（兼容性 + 界面状态）

旧版在部分浏览器 / 运行时组合中创建上传缓冲区失败：

```text
RangeError: createBuffer failed, size (466747392) is too large for the implementation when mappedAtCreation == true
```

根因是旧版 Transformers.js 3.7.1 搭配的 ONNX Runtime Web 1.22 开发版，在向 WebGPU 上传大权重张量时创建了单个 `mappedAtCreation` 暂存缓冲区。同时界面存在恢复缺陷：

- 加载失败后按钮被永久禁用，只能刷新页面；
- 切换模型时旧下载项仍留在列表，进度数字与进度条不一致；
- 页面没有展示 Worker 实际运行的模型；
- 重复点击加载可能创建多份加载任务。

对应修复：

- 升级 Transformers.js 到 4.2.0；
- 主 / 兼容双模型配置，`loadingPromise` 去重；
- 加载前清理旧进度（`reset-progress`），界面回报真实模型名与运行模式；
- 失败后恢复按钮可重试状态。

## 第二轮：断网可用（权重 + WASM 运行时 + MathJax 本地化）

只把模型搬到本地是**假离线**：

| 漏洞 | 表现 | 修法 |
| --- | --- | --- |
| 权重走远程 | 每次点加载都从 Hugging Face 现下 GB 级权重 | `allowLocalModels = true` / 本地模式 `allowRemoteModels = false`，配合 Vite 插件把 `/models/*` 挂到磁盘 |
| WASM 走远程 | transformers.js 把 `ONNX_ENV.wasm.wasmPaths` 硬编码指向 jsdelivr CDN，断网卡在拉 `ort-wasm-simd-threaded.asyncify.wasm` | 拷到 `public/ort/`，worker 顶部覆盖 `wasmPaths` |
| 浏览器缓存副本 | 本地文件仍往 Cache API 存一份 GB 级副本 | 本地模式 `useBrowserCache = false` |
| MathJax 走远程 | `better-react-mathjax` 默认从 jsdelivr 拉 MathJax 4.1.0 与语音资源 | 资源拷到 `public/mathjax/`，`<MathJaxContext src="/mathjax/tex-mml-chtml.js">` |
| ORT 线程数 | 缺 COOP/COEP 时 WASM 回退单线程 | dev / preview 统一返回 `Cross-Origin-Opener-Policy: same-origin` + `Cross-Origin-Embedder-Policy: require-corp` |

验证：生产构建下 `/models/*` 全部 200，远程 Hugging Face / ORT CDN / MathJax CDN 请求均为 0。

## 第三轮：模型选型与兼容链路

- 规模上限、dtype 矩阵与最终选型见 [MODEL-SELECTION.md](MODEL-SELECTION.md)。
- **加载 + 预热绑定**：`from_pretrained` 成功不代表能推理，1.5B 档出现过首次 `generate` 才炸的情况；`loadAndWarmup` 用 dummy 输入跑 1 个 token，把问题提前到加载阶段暴露。
- **主模型失败 → 重载页面 → 兼容模型**：WebGPU EP 创建 pipeline 失败后，同一浏览上下文的 WebGPU 状态不可恢复；Worker 只回报原因，主线程存 `sessionStorage` 并带 `?compat=1` 重载。
- **切换模型前释放旧实例**：未销毁的 ORT session 会让下一次加载抛 `Cannot read properties of undefined (reading 'destroy')`。

## 第四轮：无思维链模型的渲染修复

原版渲染分支按 DeepSeek-R1 设计，假设输出必然包含 ` thinking` 段。换成 LFM2.5 / SmolLM2 后 Worker 全程回报 `state="answering"`，`answerIndex` 为 0，旧分支只显示三点加载动画、正文永不渲染（表现为 token 计数在涨但界面空白）。修复为：有思维链段才显示折叠的 reasoning，否则全部内容按回答渲染。

## 第五轮：可移植性 + 流式渲染性能

### 可移植性

- 去掉硬编码的绝对磁盘路径，默认读取 `<项目根>/models`（`WEBGPU_MODEL_ROOT` 可覆盖）；
- 新增零依赖脚本 `scripts/fetch-model.mjs`：从 Hugging Face 下载所选 dtype 的权重与分词器，支持断点续传、按 Content-Length 校验、失败重试；
- 新增 `auto` / `local` / `remote` 三种模型来源策略：默认 `auto` 先探测本地 `/models/<repo-id>/config.json`，有本地权重就离线加载，没有则在线下载；线上部署无需改代码即可工作；
- 界面明确展示「主模型 / 兼容模式 · 模型名 · 本地权重（离线）/ Hugging Face 在线权重」。

### 流式渲染性能

Worker 每秒可能产生上百次 `update` 消息。优化前每次 `setMessages` 都会让整个聊天记录重新跑 `marked.parse` + `DOMPurify.sanitize` + MathJax，文本越长越卡。优化：

1. **rAF 合帧**：`App.tsx` 把一帧内的 `update` 累积到缓冲区（文本、tps、token 数、状态、`answerIndex` 偏移），`requestAnimationFrame` 每帧只提交一次 `setMessages`；
2. **`React.memo`**：`Message` 组件按 `role / content / answerIndex` 做浅比较，历史消息跳过重渲染，只有流式输出的最后一条重新解析；
3. 在 `complete` / `error` 时先 flush 缓冲区再结束生成状态，避免丢失最后一帧输出。

### 工程化

- 清理未使用的静态资源与重复 lockfile，统一使用 pnpm；
- 补充 `.gitignore`（`models/` 不入库）、LICENSE、GitHub Actions CI（lint + build）；
- README 聚焦定位、启动方式、架构与关键决策；细节实验记录移入 `docs/`。

## 实测环境与结果

环境：Windows、Chrome 153、WebGPU 适配器 `nvidia/blackwell`、`shader-f16` 可用。

```bash
node --check src/worker.js
pnpm lint
pnpm build
pnpm dev
```

- 主模型路径：LFM2.5-350M 从本地加载完成（约 6s），问答「1+1 等于几」回答 `2`。
- 兼容路径：SmolLM2-135M（q4）就绪，Worker 回报 `mode=compatibility`。
- 网络：本地模式下 `/models/*` 与 `/ort/*` 全部同源加载，无外网请求。
- 390 × 844 手机视口无横向溢出、文字遮挡或控件重叠。
