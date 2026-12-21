import { useEffect, useState, useRef } from "react";

import Chat from "./components/Chat";
import ArrowRightIcon from "./components/icons/ArrowRightIcon";
import StopIcon from "./components/icons/StopIcon";
import Progress from "./components/Progress";

// 流式渲染性能说明：
// Worker 每生成一个 token 就会 postMessage 一次 update（实测 100+ 次/秒）。
// 若每次 update 都 setMessages，整段聊天记录会在每帧被重新 marked.parse +
// DOMPurify.sanitize + MathJax 渲染，文本越长越卡。
// 这里做两层优化：
//   1. 主线程用 requestAnimationFrame 合并一帧内的多条 update，再一次性 setMessages
//      （最多 60 次/秒，且同一帧内只触发一次 React 重渲染）。
//   2. Chat 里的 Message 组件用 React.memo 包裹，历史消息 props 不变就跳过重渲染，
//      只有正在流式输出的最后一条会被重新解析。

const IS_WEBGPU_AVAILABLE = !!navigator.gpu;
const STICKY_SCROLL_THRESHOLD = 120; // 距底部的距离（px）
const EXAMPLES = [
  "1+1 等于几？只回答数字。",
  "用一句话解释什么是 WebGPU。",
  "解方程 x^2 - 3x + 2 = 0",
  "用 JavaScript 写一个计算斐波那契数列第 n 项的函数。",
];

type AppStatus = "loading" | "ready" | null;
type ModelMode = "primary" | "compatibility";
type ModelSource = "local" | "remote";
type ChatMessage = {
  role: "user" | "assistant";
  content: string;
  answerIndex?: number;
};
type ProgressItem = {
  file: string;
  progress: number;
  total: number;
};

/** 一帧内累积的流式输出，flush 时一次性提交给 React。 */
type PendingUpdate = {
  output: string;
  touched: boolean;
  tps?: number;
  numTokens?: number;
  state?: "thinking" | "answering";
  /** 本批次内 thinking → answering 的分界偏移（相对于本批次 output 起始） */
  answerOffset?: number;
};

// ?compat=1 → 直接加载兜底模型。两个用途：
//   1) GPU / 运行时对主模型不友好时的手动入口；
//   2) 自检路径：区分「Worker 环境坏了」还是「只是主模型不行」。
const FORCE_COMPAT = new URLSearchParams(window.location.search).get("compat") === "1";

// 降级原因要跨页面重载传递（降级本身靠重载实现），所以借 sessionStorage 搭个桥。
const DEGRADE_REASON_KEY = "webgpu-agent:degradedReason";

type WorkerResponse = {
  status:
    | "loading"
    | "initiate"
    | "progress"
    | "done"
    | "reset-progress"
    | "ready"
    | "start"
    | "update"
    | "complete"
    | "fallback"
    | "error";
  data?: string;
  file?: string;
  progress?: number;
  total?: number;
  output?: string;
  tps?: number;
  numTokens?: number;
  state?: "thinking" | "answering";
  mode?: ModelMode;
  /** 本次加载实际使用的权重来源：本地磁盘（离线）或 Hugging Face（在线） */
  source?: ModelSource;
};

const EMPTY_PENDING: PendingUpdate = { output: "", touched: false };

function App() {
  const worker = useRef<Worker | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const chatContainerRef = useRef<HTMLDivElement | null>(null);

  // 流式输出合帧：pendingUpdateRef 收集一帧内的 update，rafRef 保存待执行的帧回调。
  const pendingUpdateRef = useRef<PendingUpdate>({ ...EMPTY_PENDING });
  const rafRef = useRef<number | null>(null);

  // Model loading and progress
  // ?compat=1 时页面一挂载就处于 loading 态（直接加载兜底模型），用初值表达，
  // 避免在 effect 内同步 setState 触发多余的级联渲染。
  const [status, setStatus] = useState<AppStatus>(FORCE_COMPAT ? "loading" : null);
  const [error, setError] = useState<string | null>(null);
  const [loadingMessage, setLoadingMessage] = useState(
    FORCE_COMPAT ? "正在加载兼容模型…" : "",
  );
  const [progressItems, setProgressItems] = useState<ProgressItem[]>([]);
  // 以 Worker 回报的实际模型为准，兼容模式下明确展示 SmolLM2，避免与主模型混淆。
  const [activeModel, setActiveModel] = useState("");
  const [modelMode, setModelMode] = useState<ModelMode>("primary");
  const [modelSource, setModelSource] = useState<ModelSource | null>(null);
  // 记录降级原因，界面要能回答「为什么显示的不是主模型」。
  // 初值从 sessionStorage 取 —— 降级通过重载完成，原因必须跨重载带过来。
  const [degradedReason, setDegradedReason] = useState<string | null>(() => {
    try {
      return sessionStorage.getItem(DEGRADE_REASON_KEY);
    } catch {
      return null;
    }
  });

  // Inputs and outputs
  const [isRunning, setIsRunning] = useState(false);
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [tps, setTps] = useState<number | null>(null);
  const [numTokens, setNumTokens] = useState<number | null>(null);

  function onEnter(message: string) {
    const nextMessages: ChatMessage[] = [...messages, { role: "user", content: message }];
    setMessages(nextMessages);
    setTps(null);
    setNumTokens(null);
    setIsRunning(true);
    setInput("");
    // 在提交事件里直接发送同一份消息快照，避免 effect 同步 setState 与重复触发。
    worker.current?.postMessage({ type: "generate", data: nextMessages });
  }

  function onInterrupt() {
    // 不在这里 set isRunning(false)：Worker 结束时会发 complete。
    worker.current?.postMessage({ type: "interrupt" });
  }

  function resizeInput() {
    if (!textareaRef.current) return;

    const target = textareaRef.current;
    target.style.height = "auto";
    const newHeight = Math.min(Math.max(target.scrollHeight, 24), 200);
    target.style.height = `${newHeight}px`;
  }

  useEffect(() => {
    resizeInput();
  }, [input]);

  // 组件挂载时创建 Worker，卸载时终止。
  useEffect(() => {
    const currentWorker = new Worker(new URL("./worker.js", import.meta.url), {
      type: "module",
    });
    worker.current = currentWorker;
    currentWorker.postMessage({ type: "check" });
    if (FORCE_COMPAT) {
      // ?compat=1 进来的（含降级重载）：直接加载兜底模型，用户不用再点一次。
      currentWorker.postMessage({ type: "load", data: { forceCompatibility: true } });
    }

    /** 取消待执行的帧回调并清空缓冲（不提交）。 */
    const dropPending = () => {
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
      pendingUpdateRef.current = { ...EMPTY_PENDING };
    };

    /** 把一帧内累积的输出一次性提交给 React。 */
    const flushPending = () => {
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
      const pending = pendingUpdateRef.current;
      if (!pending.touched) return;
      pendingUpdateRef.current = { ...EMPTY_PENDING };

      setTps(pending.tps ?? null);
      setNumTokens(pending.numTokens ?? null);
      setMessages((prev) => {
        const cloned = [...prev];
        const last = cloned.at(-1);
        // 异常或乱序 update 没有助手消息时直接忽略，避免读取 undefined 导致页面崩溃。
        if (!last || last.role !== "assistant") return prev;
        const data: ChatMessage = {
          ...last,
          content: last.content + pending.output,
        };
        if (data.answerIndex === undefined) {
          if (pending.answerOffset !== undefined) {
            data.answerIndex = last.content.length + pending.answerOffset;
          } else if (pending.state === "answering") {
            data.answerIndex = last.content.length;
          }
        }
        cloned[cloned.length - 1] = data;
        return cloned;
      });
    };

    const onMessageReceived = (e: MessageEvent<WorkerResponse>) => {
      switch (e.data.status) {
        // 模型加载
        case "loading":
          setStatus("loading");
          setLoadingMessage(e.data.data ?? "正在加载模型…");
          break;

        case "initiate":
          // 多个文件并发加载时进度回调很频繁，按文件追加进度项。
          if (e.data.file) {
            setProgressItems((prev) => [
              ...prev,
              {
                file: e.data.file as string,
                progress: e.data.progress ?? 0,
                total: e.data.total ?? 0,
              },
            ]);
          }
          break;

        case "progress":
          setProgressItems((prev) =>
            prev.map((item) => {
              if (item.file === e.data.file) {
                return {
                  ...item,
                  progress: e.data.progress ?? item.progress,
                  total: e.data.total ?? item.total,
                };
              }
              return item;
            }),
          );
          break;

        case "done":
          setProgressItems((prev) => prev.filter((item) => item.file !== e.data.file));
          break;

        case "reset-progress":
          // 主模型触发兼容回退时清空旧下载项，避免数字与新模型进度条不匹配。
          setProgressItems([]);
          break;

        case "ready":
          // 以 Worker 回报为准保存实际模型身份与来源，清除加载阶段的旧错误和进度。
          dropPending();
          setActiveModel(e.data.data ?? "Loaded model");
          setModelMode(e.data.mode ?? "primary");
          setModelSource(e.data.source ?? null);
          // 主模型正常加载成功时清掉上次遗留的降级原因，免得显示过期提示。
          if ((e.data.mode ?? "primary") === "primary") {
            try {
              sessionStorage.removeItem(DEGRADE_REASON_KEY);
            } catch {
              // 忽略：清不掉只是界面上多留一句旧提示。
            }
            setDegradedReason(null);
          }
          setError(null);
          setProgressItems([]);
          setStatus("ready");
          break;

        // 开始推理
        case "start":
          dropPending();
          setMessages((prev) => [...prev, { role: "assistant", content: "" }]);
          break;

        case "update": {
          // 不直接 setState，而是累积到缓冲区，由 rAF 每帧统一提交一次。
          const { output, tps: nextTps, numTokens: nextNumTokens, state } = e.data;
          const pending = pendingUpdateRef.current;
          if (pending.answerOffset === undefined && state === "answering") {
            pending.answerOffset = pending.output.length;
          }
          pending.output += output ?? "";
          pending.tps = nextTps;
          pending.numTokens = nextNumTokens;
          pending.state = state;
          pending.touched = true;
          if (rafRef.current === null) {
            rafRef.current = requestAnimationFrame(flushPending);
          }
          break;
        }

        case "complete":
          // 先提交最后一帧缓冲，再结束生成状态。
          flushPending();
          setIsRunning(false);
          break;

        case "fallback": {
          // 主模型在本机 GPU / 运行时上起不来 → 降级到兜底模型。
          //
          // 为什么必须重载页面，而不是在当前页面里换模型或重建 Worker：
          // 实测（headless 与有头都复现）——第一个 Worker 被 terminate 后，
          // 同一页面再 requestAdapter 会直接失败。坏掉的是这个浏览上下文的
          // WebGPU 状态，只有重载才能拿到干净的 GPU adapter。
          dropPending();
          const reason = e.data.data ?? "WebGPU runtime unavailable";
          try {
            sessionStorage.setItem(DEGRADE_REASON_KEY, reason);
          } catch {
            // 无痕模式等场景写不了 sessionStorage：降级照常，只是界面少一句原因。
          }
          const next = new URL(window.location.href);
          next.searchParams.set("compat", "1");
          window.location.replace(next.toString());
          break;
        }

        case "error":
          // 加载失败后退出 loading 并清空残留进度，使用户无需刷新页面即可重试。
          flushPending();
          setError(e.data.data ?? "Unknown worker error");
          setProgressItems([]);
          setStatus((prev) => (prev === "loading" ? null : prev));
          setIsRunning(false);
          break;
      }
    };

    const onErrorReceived = (e: ErrorEvent) => {
      console.error("Worker error:", e);
      flushPending();
      setError(e.message || "Worker failed unexpectedly");
      setProgressItems([]);
      setStatus((prev) => (prev === "loading" ? null : prev));
      setIsRunning(false);
    };

    currentWorker.addEventListener("message", onMessageReceived);
    currentWorker.addEventListener("error", onErrorReceived);

    return () => {
      dropPending();
      currentWorker.removeEventListener("message", onMessageReceived);
      currentWorker.removeEventListener("error", onErrorReceived);
      currentWorker.terminate();
      if (worker.current === currentWorker) worker.current = null;
    };
  }, []);

  useEffect(() => {
    if (!chatContainerRef.current || !isRunning) return;
    const element = chatContainerRef.current;
    if (
      element.scrollHeight - element.scrollTop - element.clientHeight <
      STICKY_SCROLL_THRESHOLD
    ) {
      element.scrollTop = element.scrollHeight;
    }
  }, [messages, isRunning]);

  return IS_WEBGPU_AVAILABLE ? (
    <div className="flex flex-col h-screen mx-auto justify-end text-gray-800 dark:text-gray-200 bg-white dark:bg-gray-900">
      {status === null && messages.length === 0 && (
        <div className="h-full overflow-auto scrollbar-thin flex justify-center items-center flex-col relative">
          <div className="flex flex-col items-center mb-1 max-w-[440px] text-center">
            <h1 className="text-4xl font-bold mb-1">WebGPU Agent</h1>
            <h2 className="font-semibold">
              在浏览器里运行的端侧大语言模型 —— WebGPU 加速，推理不经过任何后端。
            </h2>
          </div>

          <div className="flex flex-col items-center px-4">
            <p className="max-w-[520px] mb-4">
              <br />
              即将加载{" "}
              <a
                href="https://huggingface.co/onnx-community/LFM2.5-350M-ONNX"
                target="_blank"
                rel="noreferrer"
                className="font-medium underline"
              >
                LFM2.5-350M-Instruct
              </a>
              （350M 参数，q4 量化），由{" "}
              <a
                href="https://huggingface.co/docs/transformers.js"
                target="_blank"
                rel="noreferrer"
                className="underline"
              >
                🤗&nbsp;Transformers.js
              </a>{" "}
              与 ONNX Runtime Web 在 Web Worker 中完成推理，输入和输出都不会发送到服务器。
              模型权重、WASM 运行时与 MathJax 资源均已本地化：本地有权重（
              <code>pnpm fetch:models</code>）时断网也能运行，否则首次会自动从
              Hugging Face 下载约 280MB。基于{" "}
              <a
                href="https://github.com/huggingface/transformers.js-examples/tree/main/deepseek-r1-webgpu"
                target="_blank"
                rel="noreferrer"
                className="font-medium underline"
              >
                Transformers.js 官方 WebGPU 示例
              </a>{" "}
              改造。
            </p>

            <div className="flex flex-wrap items-center justify-center gap-3">
              <button
                className="border px-4 py-2 rounded-lg bg-blue-400 text-white hover:bg-blue-500 disabled:bg-blue-100 cursor-pointer disabled:cursor-not-allowed select-none"
                onClick={() => {
                  // 每次重试前清理旧错误和进度，只在本次加载期间禁用按钮。
                  setError(null);
                  setProgressItems([]);
                  worker.current?.postMessage({
                    type: "load",
                    data: { forceCompatibility: FORCE_COMPAT },
                  });
                  setStatus("loading");
                }}
                disabled={status === "loading"}
              >
                加载主模型
              </button>
              <button
                className="border px-4 py-2 rounded-lg bg-white text-gray-700 hover:bg-gray-100 disabled:opacity-50 cursor-pointer disabled:cursor-not-allowed select-none dark:bg-gray-700 dark:text-gray-100 dark:hover:bg-gray-600"
                onClick={() => {
                  // 直接用兜底模型启动（?compat=1），跳过主模型。
                  // 不同机器 / 驱动的 WebGPU 承受力差异很大，这是显式兜底入口，
                  // 也是排查「环境问题还是模型问题」的自检开关。
                  const next = new URL(window.location.href);
                  next.searchParams.set("compat", "1");
                  window.location.assign(next.toString());
                }}
                disabled={status === "loading"}
                title="跳过主模型，直接加载 SmolLM2-135M 兜底模型（秒级就绪，英文语料为主）"
              >
                加载兼容模型
              </button>
            </div>
          </div>
        </div>
      )}

      {status === "loading" && (
        <div className="w-full max-w-[500px] text-left mx-auto p-4 bottom-0 mt-auto">
          <p className="text-center mb-1">{loadingMessage}</p>
          {progressItems.map(({ file, progress, total }, i) => (
            <Progress key={i} text={file} percentage={progress} total={total} />
          ))}
        </div>
      )}

      {status === "ready" && (
        <div
          ref={chatContainerRef}
          className="overflow-y-auto scrollbar-thin w-full flex flex-col items-center flex-1 min-h-0"
        >
          {activeModel && (
            <div className="w-full px-4 py-2 text-center text-xs text-gray-500 dark:text-gray-300">
              <p>
                {modelMode === "compatibility" ? "兼容模式" : "主模型"} · {activeModel}
                {modelSource && (
                  <>
                    {" · "}
                    <span
                      className={
                        modelSource === "local"
                          ? "text-emerald-600 dark:text-emerald-400"
                          : "text-sky-600 dark:text-sky-400"
                      }
                    >
                      {modelSource === "local" ? "本地权重（离线）" : "Hugging Face 在线权重"}
                    </span>
                  </>
                )}
              </p>
              {degradedReason && (
                <p className="mt-1 text-[11px] text-amber-600 dark:text-amber-400">
                  主模型在本机 GPU 与当前 ONNX Runtime 组合下不可用（{degradedReason}）
                  ，已自动切换到兼容模型以保证可演示。
                </p>
              )}
            </div>
          )}
          <Chat messages={messages} />
          {messages.length === 0 && (
            <div className="w-full max-w-[960px] px-4 flex flex-wrap justify-center gap-2 py-2">
              {EXAMPLES.map((msg, i) => (
                <div
                  key={i}
                  className="m-1 border border-gray-300 dark:border-gray-600 rounded-md p-2 bg-gray-100 dark:bg-gray-700 cursor-pointer"
                  onClick={() => onEnter(msg)}
                >
                  {msg}
                </div>
              ))}
            </div>
          )}
          <p className="text-center text-sm min-h-6 text-gray-500 dark:text-gray-300 mt-auto">
            {tps !== null && numTokens !== null && messages.length > 0 && (
              <>
                {!isRunning && (
                  <span>
                    本轮生成 {numTokens} tokens，用时 {(numTokens / tps).toFixed(2)} 秒 ·{" "}
                  </span>
                )}
                <span className="font-medium text-center mr-1 text-black dark:text-white">
                  {tps.toFixed(2)}
                </span>
                <span className="text-gray-500 dark:text-gray-300">tokens/s</span>
                {!isRunning && (
                  <>
                    <span> · </span>
                    <span
                      className="underline cursor-pointer"
                      onClick={() => {
                        worker.current?.postMessage({ type: "reset" });
                        setMessages([]);
                        setTps(null);
                        setNumTokens(null);
                      }}
                    >
                      重置对话
                    </span>
                  </>
                )}
              </>
            )}
          </p>
        </div>
      )}

      {error && (status === "ready" || status === "loading" || status === null) && (
        <div className="w-full max-w-[600px] mx-auto px-4 py-2 mb-2 border border-red-400 rounded-lg bg-red-50 dark:bg-red-900/30 text-red-700 dark:text-red-300 text-sm">
          <p className="font-semibold mb-1">出错了：</p>
          <p className="whitespace-pre-wrap break-all">{error}</p>
        </div>
      )}

      <div className="mt-2 border border-gray-300 dark:bg-gray-700 rounded-lg w-[600px] max-w-[80%] max-h-[200px] mx-auto relative mb-3 flex">
        <textarea
          ref={textareaRef}
          className="scrollbar-thin w-[550px] dark:bg-gray-700 px-3 py-4 rounded-lg bg-transparent border-none outline-hidden text-gray-800 disabled:text-gray-400 dark:text-gray-200 placeholder-gray-500 dark:placeholder-gray-400 disabled:placeholder-gray-200 resize-none disabled:cursor-not-allowed"
          placeholder="输入你的问题…（Enter 发送）"
          rows={1}
          value={input}
          disabled={status !== "ready"}
          title={status === "ready" ? "模型已就绪" : "模型尚未加载"}
          onKeyDown={(e) => {
            if (
              input.length > 0 &&
              !isRunning &&
              e.key === "Enter" &&
              !e.shiftKey
            ) {
              e.preventDefault();
              onEnter(input);
            }
          }}
          onInput={(e) => setInput(e.currentTarget.value)}
        />
        {isRunning ? (
          <div className="cursor-pointer" onClick={onInterrupt}>
            <StopIcon className="h-8 w-8 p-1 rounded-md text-gray-800 dark:text-gray-100 absolute right-3 bottom-3" />
          </div>
        ) : input.length > 0 ? (
          <div className="cursor-pointer" onClick={() => onEnter(input)}>
            <ArrowRightIcon
              className="h-8 w-8 p-1 bg-gray-800 dark:bg-gray-100 text-white dark:text-black rounded-md absolute right-3 bottom-3"
            />
          </div>
        ) : (
          <div>
            <ArrowRightIcon
              className="h-8 w-8 p-1 bg-gray-200 dark:bg-gray-600 text-gray-50 dark:text-gray-800 rounded-md absolute right-3 bottom-3"
            />
          </div>
        )}
      </div>

      <p className="text-xs text-gray-400 text-center mb-3">
        内容由端侧模型生成，可能不准确，请自行判断。
      </p>
    </div>
  ) : (
    <div className="fixed w-screen h-screen bg-black z-10 bg-opacity-[92%] text-white text-2xl font-semibold flex justify-center items-center text-center">
      当前浏览器不支持 WebGPU
      <br />
      请使用新版 Chrome / Edge 并开启硬件加速
    </div>
  );
}

export default App;
