# 模型与量化档位选型记录

本项目的模型选型全部来自实测，而不是只看参数量或榜单分数。测试环境：

- Windows，Chrome 153
- `@huggingface/transformers` 4.2.0
- `onnxruntime-web` 1.26.0-dev.20260416
- WebGPU 适配器 `nvidia/blackwell`，`shader-f16` 可用

## 第一轮：规模上限

目标是替换官方示例的 `DeepSeek-R1-Distill-Qwen-1.5B`。逐个档位实测 WebGPU 加载与生成：

| 模型 | 参数量 | q4f16 + WebGPU |
| --- | --- | --- |
| SmolLM2-135M-Instruct | 135M | 可加载可生成（3.0s） |
| SmolLM2-360M-Instruct | 360M | 可加载可生成（4.2s） |
| Qwen2.5-0.5B-Instruct | 0.5B | 可加载可生成（5.7s） |
| DeepSeek-R1-Distill-Qwen-1.5B | 1.5B | 失败 |
| Qwen2.5-1.5B-Instruct | 1.5B | 失败 |

两份来源不同的 1.5B 权重都失败、0.5B 及以下三档全部通过 → 本机规模上限落在 **0.5B ~ 1.5B 之间**。

1.5B 的典型失败表现：

| 配置 | 报错 |
| --- | --- |
| DeepSeek `q4f16` + webgpu | `Failed to create a WebGPU compute pipeline: A valid external Instance reference no longer exists`（位于 `/model/embed_tokens/Gather`） |
| DeepSeek `q4f16` + wasm | `Shape mismatch attempting to re-use buffer. {1,1,1536} != {1,6,1536}`（导出时把 seq 维固化了，prefill 6 个 token 即撞车） |
| DeepSeek `q4` + webgpu | `Can't create a session. ERROR_CODE: 6 ... std::bad_alloc` |
| Qwen2.5-1.5B `q4f16` + webgpu | `TypeError: Cannot read properties of undefined (reading 'destroy')` |

其中 `compute pipeline` 这一类的失败是**破坏性**的：报错之后整个浏览器会话都拿不到 GPU adapter，换 Worker、重载页面都救不回来，只能重启浏览器（有头与 headless 均复现）。因此集成层做了「主模型失败 → 换兼容模型 + 重载页面」的降级链路，而不是假设加载失败都可以原地重试。

## 第二轮：量化档位（0.5B → LFM2.5-350M）

Qwen2.5-0.5B 上线后发现输出退化成复读。为了区分原因，先排除了 chat template（本地渲染逐字符正确）与解码参数（多配置对照实验），再用一个「一次加载、多组解码配置」的实验矩阵实测不同 dtype：

| 权重 | 计算精度 | WebGPU 结果 |
| --- | --- | --- |
| Qwen2.5-0.5B `q4f16` | fp16 | 输出复读 / 跑题（4/4 个 prompt 退化） |
| Qwen2.5-0.5B `fp16` | fp16 | 同样退化 |
| Qwen2.5-0.5B `int8` | fp32 回退 CPU | 回答正确，但约 2.7 tok/s |
| Qwen2.5-0.5B `q4` | fp32 激活 | `Gather` 节点运行时失败 |
| SmolLM2-360M `q4f16` | fp16 | 纯标点乱码 |
| SmolLM2-135M `q4f16` | fp16 | 同样乱码 |
| **LFM2.5-350M `q4`** | **fp32** | **回答正确，约 116 tok/s** |

结论：**在这套栈上，问题不在某个具体模型，而在 fp16 计算路径**——凡走 WebGPU fp16 计算的档位都产出坏 logits，而 fp32 路径正常；`int8` 之所以正确只是因为回退到了 CPU（慢约 40 倍）。该现象与社区对 v4.2.0 的实测记录一致（Qwen2.5 系列各量化档在 WebGPU 上异常，LFM2.5 + q4 可用）。

因此最终选型为 **LFM2.5-350M-Instruct + q4**（fp32 计算路径）：

- 350M 参数，权重约 280MB，原生支持中文（LFM2.5 的训练语料含中文）；
- 实测中文问答正常（「1+1 等于几」答 2、「什么是 HTTP」给出一句话定义），生成约 116 tok/s；
- 相比 0.5B `int8` 回退 CPU 的路径快约 40 倍。

## 解码参数

- **贪心解码**（`do_sample: false`）：确定性输出，演示更稳。
- **`repetition_penalty: 1.1`**：350M 小模型贪心解码容易陷入重复，实测 1.1 是甜点——再高（如 1.3）会把模型推出中文。
- `top_p` 在 transformers.js 4.2.0 中并未被 `_get_logits_processor()` 使用，因此不写，避免造成「已配置」的错觉。
- 兼容模型额外设置 `no_repeat_ngram_size: 4` 与 `max_new_tokens: 512`：135M 在长输出下会陷入「句式不变、数字递增」的循环，n-gram 禁重比重复惩罚更有效。

## 兼容模型：SmolLM2-135M-Instruct (q4)

作为显式兜底入口（`?compat=1` / 「加载兼容模型」按钮），约 1.6s 就绪：

- 载体是「证明推理链路在这台机器上跑得通」，而不是「回答质量好」——它英文语料为主，中文能力弱。
- 必须用 `q4` 而非 `q4f16`：后者会落进上面那条损坏的 fp16 路径，输出乱码。
- 运行时通过 `reload` 到全新浏览上下文加载：主模型失败会破坏当前页面的 WebGPU 会话，原地重建 Worker 无效。
