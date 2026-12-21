import {
  env,
  AutoTokenizer,
  AutoModelForCausalLM,
  TextStreamer,
  InterruptableStoppingCriteria,
} from "@huggingface/transformers";

// ---------------------------------------------------------------------------
// 运行环境：Web Worker（不能访问 DOM）
//
// 所有推理都在这里进行，主线程只负责 UI。这样模型加载、预热、逐 token 生成
// 都不会阻塞页面渲染。
// ---------------------------------------------------------------------------

// 模型来源策略（VITE_MODEL_SOURCE）：
//   auto   （默认）先探测本地 /models/<repo-id>/config.json：
//                  有本地权重 → 纯本地加载（离线可用，不发起任何外网请求）
//                  没有本地权重 → 回退 Hugging Face 在线下载（首次约 280MB）
//   local  只允许本地权重，缺失时给出可操作的错误提示（演示现场保证确定性）
//   remote 只从 Hugging Face 下载
const RAW_MODEL_SOURCE = (import.meta.env.VITE_MODEL_SOURCE ?? "auto").trim().toLowerCase();
const MODEL_SOURCE = ["auto", "local", "remote"].includes(RAW_MODEL_SOURCE)
  ? RAW_MODEL_SOURCE
  : "auto";

const LOCAL_MODEL_PATH = (() => {
  const p = import.meta.env.VITE_LOCAL_MODEL_PATH ?? "/models/";
  return p.endsWith("/") ? p : `${p}/`;
})();

// 可选的 Hugging Face 镜像端点（如 https://hf-mirror.com），仅在线下载时生效。
const REMOTE_ENDPOINT = (import.meta.env.VITE_HF_ENDPOINT ?? "").trim().replace(/\/+$/, "");

// ---------------------------------------------------------------------------
// ONNX Runtime 的 WASM 运行时也要本地化，否则“模型在本地”仍是假离线。
//
// transformers.js 默认把 ONNX_ENV.wasm.wasmPaths 指向 jsdelivr CDN（Chrome 走
// asyncify 变体），断网时会卡在拉 ort-wasm-simd-threaded.asyncify.wasm。
// 文件已从 node_modules 拷到 public/ort/，随 dev 与 build 同源发布。
// 只覆盖 Chrome/Firefox 使用的 asyncify 变体（本项目演示目标为 Chrome WebGPU）。
// ---------------------------------------------------------------------------
const ORT_WASM_DIR = import.meta.env.VITE_ORT_WASM_DIR ?? "/ort/";
const ortWasmEnv = env.backends?.onnx?.wasm;
if (ortWasmEnv) {
  ortWasmEnv.wasmPaths = {
    mjs: `${ORT_WASM_DIR}ort-wasm-simd-threaded.asyncify.mjs`,
    wasm: `${ORT_WASM_DIR}ort-wasm-simd-threaded.asyncify.wasm`,
  };
} else {
  // eslint-disable-next-line no-console
  console.warn("[worker] env.backends.onnx.wasm 不可用，ONNX Runtime 将回退到 CDN —— 断网会失败");
}

// ---------------------------------------------------------------------------
// 模型配置
//
// 选型是逐个实测出来的，不是按参数量拍脑袋：
// 在这套栈（transformers.js 4.2.0 + onnxruntime-web 1.26-dev）上，
// WebGPU 的 fp16 计算路径在本机产出坏 logits（q4f16 / fp16 输出复读或乱码），
// 而 fp32 路径正常。LFM2.5-350M 配 q4（fp32 计算）实测中文问答正确、约 116 tok/s。
// 完整对照表见 docs/MODEL-SELECTION.md。
// ---------------------------------------------------------------------------
const MODEL_PROFILES = {
  primary: {
    id: "onnx-community/LFM2.5-350M-ONNX",
    label: "LFM2.5-350M-Instruct",
    mode: "primary",
    dtype: "q4",
    // 普通指令模型，输出没有  thinking 标记，首个 token 起就是正式回答。
    supportsThinking: false,
  },
  compatibility: {
    id: "onnx-community/SmolLM2-135M-Instruct-ONNX",
    label: "SmolLM2-135M-Instruct",
    mode: "compatibility",
    dtype: "q4",
    supportsThinking: false,
    // 135M 在长输出下会掉进「同构句式换数字」的复读循环，repetition_penalty 压不住，
    // 用 no_repeat_ngram_size 禁重；同时压低 max_new_tokens，兜底路径早完早好。
    generateOverrides: { no_repeat_ngram_size: 4, max_new_tokens: 512 },
  },
};

class ModelSourceError extends Error {
  constructor(message) {
    super(message);
    this.name = "ModelSourceError";
  }
}

function getErrorMessage(error) {
  return String((error && (error.stack || error.message)) || error || "Unknown worker error");
}

function isLargeMappedBufferError(error) {
  const message = getErrorMessage(error);
  // 只对已确认的 WebGPU 大映射缓冲区错误做分类；网络等真实故障继续明确失败。
  return (
    /createBuffer/i.test(message) &&
    /too large/i.test(message) &&
    /mappedAtCreation/i.test(message)
  );
}

function formatWorkerError(error) {
  const firstLine = getErrorMessage(error).split("\n", 1)[0];
  return firstLine || "Unknown worker error";
}

// ---------------------------------------------------------------------------
// 模型来源解析与 env 配置
// ---------------------------------------------------------------------------

/** 探测本地是否已有该模型的 config.json（有则视为可离线加载）。 */
async function probeLocalModel(profile) {
  try {
    const res = await fetch(`${LOCAL_MODEL_PATH}${profile.id}/config.json`, {
      cache: "no-store",
    });
    if (!res.ok) return false;
    const contentType = res.headers.get("content-type") ?? "";
    if (!contentType.includes("json")) return false;
    const config = await res.json();
    return typeof config === "object" && config !== null && typeof config.model_type === "string";
  } catch {
    return false;
  }
}

/** 按选定的来源设置 transformers.js 的运行环境。 */
function applyModelSource(source) {
  if (source === "local") {
    env.allowLocalModels = true;
    // 离线模式关闭远程兜底：权重缺失就明确报错，不静默联网。
    env.allowRemoteModels = false;
    env.localModelPath = LOCAL_MODEL_PATH;
    // 本地文件直接从磁盘流式读取，不再往浏览器 Cache 里存一份 GB 级副本。
    env.useBrowserCache = false;
  } else {
    env.allowLocalModels = false;
    env.allowRemoteModels = true;
    // 在线模式允许 Cache API 复用已下载的权重，二次打开无需重新下载。
    env.useBrowserCache = true;
    if (REMOTE_ENDPOINT) {
      env.remoteHost = REMOTE_ENDPOINT.endsWith("/") ? REMOTE_ENDPOINT : `${REMOTE_ENDPOINT}/`;
    }
  }
}

async function resolveModelSource(profile) {
  if (MODEL_SOURCE === "remote") {
    applyModelSource("remote");
    return "remote";
  }

  const localReady = await probeLocalModel(profile);

  if (MODEL_SOURCE === "local") {
    if (!localReady) {
      throw new ModelSourceError(
        `本地模型缺失：${profile.id}（未找到 ${LOCAL_MODEL_PATH}${profile.id}/config.json）。` +
          "请先运行 `pnpm fetch:models` 下载权重，或将 VITE_MODEL_SOURCE 设为 auto / remote。",
      );
    }
    applyModelSource("local");
    return "local";
  }

  // auto：本地权重存在就离线加载，否则回退 Hugging Face 在线下载。
  const source = localReady ? "local" : "remote";
  applyModelSource(source);
  return source;
}

// ---------------------------------------------------------------------------
// WebGPU 能力自检
// ---------------------------------------------------------------------------
async function check() {
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      // 实测：主模型加载失败之后，整个浏览器的 WebGPU 会话可能已被破坏，
      // 此时连兜底模型也拿不到 adapter，只能重载或重启浏览器。
      throw new Error(
        "WebGPU adapter unavailable. If the primary model just failed, this browser session's " +
          "WebGPU may already be broken by that failure — restart the browser, or reload and " +
          'use "Load compatibility model" directly.',
      );
    }
  } catch (e) {
    self.postMessage({
      status: "error",
      data: e.toString(),
    });
  }
}

// ---------------------------------------------------------------------------
// 文本生成管线（单例：模型与分词器只初始化一次）
// ---------------------------------------------------------------------------
class TextGenerationPipeline {
  static profile = MODEL_PROFILES.primary;
  static tokenizer = null;
  static model = null;

  // 释放当前实例。切换模型前必须调用：失败的模型会把未销毁的 ORT session /
  // WebGPU 资源留在环境里，不释放就加载下一个会抛
  // "Cannot read properties of undefined (reading 'destroy')"。
  static async dispose() {
    const [model, tokenizer] = await Promise.all([
      Promise.resolve(this.model).catch(() => null),
      Promise.resolve(this.tokenizer).catch(() => null),
    ]);
    this.model = null;
    this.tokenizer = null;
    try {
      await model?.dispose?.();
    } catch (error) {
      // eslint-disable-next-line no-console
      console.warn("[worker] dispose model failed", error);
    }
    try {
      await tokenizer?.dispose?.();
    } catch (error) {
      // eslint-disable-next-line no-console
      console.warn("[worker] dispose tokenizer failed", error);
    }
  }

  static async useProfile(profile) {
    await this.dispose();
    this.profile = profile;
    past_key_values_cache = null;
    stopping_criteria.reset();
  }

  static async getInstance(progress_callback = null) {
    const profile = this.profile;
    // 不复用已拒绝的 Promise：失败即清空，下一轮重试重新创建。
    if (!this.tokenizer) {
      this.tokenizer = AutoTokenizer.from_pretrained(profile.id, {
        progress_callback,
      });
    }
    if (!this.model) {
      this.model = AutoModelForCausalLM.from_pretrained(profile.id, {
        dtype: profile.dtype,
        device: "webgpu",
        progress_callback,
      });
    }

    try {
      const [tokenizer, model] = await Promise.all([this.tokenizer, this.model]);
      return [tokenizer, model, profile];
    } catch (error) {
      this.tokenizer = null;
      this.model = null;
      throw error;
    }
  }
}

const stopping_criteria = new InterruptableStoppingCriteria();

// 预留的 KV Cache 缓存位（当前版本每次请求重新 prefill，保留接口便于后续多轮复用）。
let past_key_values_cache = null;

async function generate(messages) {
  const [tokenizer, model, profile] = await TextGenerationPipeline.getInstance();

  const inputs = tokenizer.apply_chat_template(messages, {
    add_generation_prompt: true,
    return_dict: true,
  });

  let END_THINKING_TOKEN_ID = null;
  if (profile.supportsThinking) {
    const [, endThinkingTokenId] = tokenizer.encode("＜｜Thinking～▁end▁of▁thinking｜＞", {
      add_special_tokens: false,
    });
    END_THINKING_TOKEN_ID = endThinkingTokenId;
  }

  // 只有带思维链标记的模型才需要 thinking 状态，其余从首个 token 起渲染正式回答。
  let state = profile.supportsThinking ? "thinking" : "answering";
  let startTime;
  let numTokens = 0;
  let tps;

  // 每生成一个 token 调用一次：统计速度 + 判断是否从 thinking 切到 answering。
  const token_callback_function = (tokens) => {
    startTime ??= performance.now();

    if (numTokens++ > 0) {
      tps = (numTokens / (performance.now() - startTime)) * 1000;
    }
    if (END_THINKING_TOKEN_ID !== null && tokens[0] == END_THINKING_TOKEN_ID) {
      state = "answering";
    }
  };

  // TextStreamer 解码出可读文字后回调，把文字片段 + 速度 + 状态发给主线程。
  const callback_function = (output) => {
    self.postMessage({
      status: "update",
      output,
      tps,
      numTokens,
      state,
    });
  };

  const streamer = new TextStreamer(tokenizer, {
    skip_prompt: true,
    skip_special_tokens: true,
    callback_function,
    token_callback_function,
  });

  self.postMessage({ status: "start" });

  const { past_key_values, sequences } = await model.generate({
    ...inputs,

    // 贪心解码：同样的提问给出同样的回答，演示时确定性更强。
    // 端侧小模型贪心解码容易陷进重复循环，实测 LFM2.5-350M 配 repetition_penalty 1.1
    // 最稳；再高（1.3）会把模型推出中文。注意 top_p 在本版 transformers.js 中不生效。
    do_sample: false,
    repetition_penalty: 1.1,
    max_new_tokens: 2048,
    // 各模型可在 profile.generateOverrides 里覆盖公共参数。
    ...(profile.generateOverrides ?? {}),
    streamer,
    stopping_criteria,
    return_dict_in_generate: true,
  });
  past_key_values_cache = past_key_values;

  const decoded = tokenizer.batch_decode(sequences, {
    skip_special_tokens: true,
  });

  self.postMessage({
    status: "complete",
    output: decoded,
  });
}

let loadingPromise = null;

async function loadModel(profile, progress_callback) {
  await TextGenerationPipeline.useProfile(profile);
  return await TextGenerationPipeline.getInstance(progress_callback);
}

// 加载 + 预热必须绑在一起：图能加载成功，却可能在第一次 generate 才炸
// （compute pipeline 创建失败 / WASM 越界），预热让这类问题在加载阶段就暴露。
async function loadAndWarmup(profile, progress_callback) {
  const pipeline = await loadModel(profile, progress_callback);

  self.postMessage({
    status: "loading",
    data: "正在编译 shader 并预热模型…",
  });

  const [tokenizer, model] = pipeline;
  const inputs = tokenizer("a");
  await model.generate({ ...inputs, max_new_tokens: 1 });

  return pipeline;
}

function announceReady(pipeline, extra = {}) {
  const [, , profile] = pipeline;
  self.postMessage({ status: "ready", data: profile.label, mode: profile.mode, ...extra });
}

async function performLoad({ forceCompatibility = false } = {}) {
  const profile = forceCompatibility
    ? MODEL_PROFILES.compatibility
    : MODEL_PROFILES.primary;

  self.postMessage({
    status: "loading",
    data: forceCompatibility
      ? `正在加载兼容模型 ${profile.label}…`
      : `正在加载主模型 ${profile.label}…`,
  });

  let source;
  try {
    source = await resolveModelSource(profile);
  } catch (error) {
    // local 模式下缺少权重属于配置问题，直接报错，不触发 GPU 降级。
    self.postMessage({ status: "error", data: formatWorkerError(error) });
    return null;
  }

  const progress_callback = (x) => {
    self.postMessage(x);
  };

  if (forceCompatibility) {
    const pipeline = await loadAndWarmup(profile, progress_callback);
    announceReady(pipeline, { source });
    return pipeline;
  }

  try {
    const pipeline = await loadAndWarmup(profile, progress_callback);
    announceReady(pipeline, { source });
    return pipeline;
  } catch (error) {
    // 主模型起不来时不在本 Worker 里原地换模型：ORT 的 WebGPU EP 一旦
    // compute pipeline 创建失败就整体失效，同一线程再加载兜底模型也会失败。
    // 这里只上报失败原因，由主线程重建页面（?compat=1）用干净环境加载兜底模型。
    const reason = formatWorkerError(error);
    self.postMessage({
      status: "fallback",
      data: reason,
      hint: isLargeMappedBufferError(error) ? "gpu-buffer-limit" : "webgpu-runtime",
    });
    return null;
  }
}

async function load(options = {}) {
  // 复用同一个加载 Promise，避免快速重复点击创建多份模型和 GPU 会话。
  if (loadingPromise) return await loadingPromise;
  loadingPromise = performLoad(options);
  try {
    return await loadingPromise;
  } finally {
    loadingPromise = null;
  }
}

self.addEventListener("message", async (e) => {
  const { type, data } = e.data;

  try {
    switch (type) {
      case "check":
        await check();
        break;

      case "load":
        await load(data);
        break;

      case "generate":
        stopping_criteria.reset();
        await generate(data);
        break;

      case "interrupt":
        stopping_criteria.interrupt();
        break;

      case "reset":
        past_key_values_cache = null;
        stopping_criteria.reset();
        break;

      default:
        self.postMessage({
          status: "error",
          data: `Unknown worker message type: ${String(type)}`,
        });
    }
  } catch (err) {
    // eslint-disable-next-line no-console
    console.error("[worker] unhandled error for type", type, err);
    self.postMessage({
      status: "error",
      data: formatWorkerError(err),
    });
  }
});
