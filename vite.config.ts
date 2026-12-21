import { defineConfig } from "vite";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { localModels } from "./vite-plugin-local-models.ts";

// ONNX Runtime 的 WASM 后端只有在页面 crossOriginIsolated 时才肯开多线程。
// 缺这两个响应头时，ORT 会退回单线程执行——实测单线程约 2.4 GFLOPS，
// 回退到 CPU 的算子（如 int8 的 MatMulInteger）慢到只有 2 tok/s 级别。
// 模型权重与运行时都是同源资源，开 require-corp 不影响它们加载。
const crossOriginIsolationHeaders = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

// https://vite.dev/config/
export default defineConfig({
  plugins: [
    tailwindcss(),
    react(),
    // 把本地模型目录（默认 <项目根>/models）挂到 /models/，
    // 让 transformers.js 以本地模型方式加载，演示时不必联网下载权重。
    localModels(),
  ],

  server: { headers: crossOriginIsolationHeaders },
  preview: { headers: crossOriginIsolationHeaders },

  optimizeDeps: {
    // @huggingface/transformers 只在 Worker 里被 import，主线程静态分析扫不到，
    // Vite 要等 Worker 首次运行才发现它，于是触发「二次依赖预构建 + 整页 reload」。
    // 放到演示场景里就是：刚点完 Load model，页面自己刷新，前功尽弃。
    // 提前声明，让它跟其它依赖在同一轮预构建里完成。
    include: ["@huggingface/transformers"],
  },
});
