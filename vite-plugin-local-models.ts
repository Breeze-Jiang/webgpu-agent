/**
 * 把磁盘上的本地模型目录挂到 `/models/` 路由下，供 transformers.js 以“本地模型”方式加载。
 *
 * 为什么需要：`@huggingface/transformers` 在浏览器 / Web Worker 环境里
 * `env.allowLocalModels` 默认是 false，且本地模型路径必须是同源 URL；
 * 百 MB 级权重不适合放进 `public/`（构建时会整份拷进 dist）。
 * 因此用中间件在 dev / preview 时按需从磁盘流式读取，同时支持 Range 断点续传。
 *
 * 目录约定：<项目根>/models/<hf-repo-id>/<文件名>（由 `pnpm fetch:models` 下载填充）
 * 路由映射：/models/<hf-repo-id>/<文件名>
 *
 * 可用环境变量覆盖（无需改代码）：
 *   WEBGPU_MODEL_ROOT   磁盘根目录，默认 <项目根>/models（相对路径基于启动目录解析）
 *   WEBGPU_MODEL_ROUTE  路由前缀，默认 /models/
 */
import fs from "node:fs";
import path from "node:path";
import type { Connect, Plugin } from "vite";

const MIME_TYPES: Record<string, string> = {
  ".json": "application/json; charset=utf-8",
  ".jinja": "text/plain; charset=utf-8",
  ".txt": "text/plain; charset=utf-8",
  ".onnx": "application/octet-stream",
  ".onnx_data": "application/octet-stream",
  ".bin": "application/octet-stream",
};

function toRoute(prefix: string): string {
  const p = prefix.startsWith("/") ? prefix : `/${prefix}`;
  return p.endsWith("/") ? p : `${p}/`;
}

/** 解析 Range 头，只支持单段 `bytes=start-end`。返回 null 表示不处理。 */
function parseRange(header: string | undefined, size: number): { start: number; end: number } | null {
  if (!header) return null;
  const m = /^bytes=(\d*)-(\d*)$/.exec(header.trim());
  if (!m) return null;
  const [, rawStart, rawEnd] = m;
  if (rawStart === "" && rawEnd === "") return null;

  let start: number;
  let end: number;
  if (rawStart === "") {
    // bytes=-N ：最后 N 个字节
    const suffix = Number(rawEnd);
    if (!Number.isFinite(suffix) || suffix <= 0) return null;
    start = Math.max(size - suffix, 0);
    end = size - 1;
  } else {
    start = Number(rawStart);
    end = rawEnd === "" ? size - 1 : Number(rawEnd);
  }
  if (!Number.isFinite(start) || !Number.isFinite(end)) return null;
  if (start > end || start >= size) return null;
  return { start, end: Math.min(end, size - 1) };
}

export interface LocalModelsOptions {
  /** 磁盘上的模型根目录 */
  root?: string;
  /** 对外暴露的路由前缀 */
  route?: string;
  /** 是否打印每个请求的日志（默认只打印大于 1MB 的整文件请求） */
  verbose?: boolean;
}

export function localModels(options: LocalModelsOptions = {}): Plugin {
  const root = path.resolve(options.root ?? process.env.WEBGPU_MODEL_ROOT ?? "models");
  const route = toRoute(options.route ?? process.env.WEBGPU_MODEL_ROUTE ?? "/models/");
  const verbose = options.verbose ?? process.env.WEBGPU_MODEL_VERBOSE === "1";

  const handler: Connect.NextHandleFunction = (req, res, next) => {
    const method = req.method ?? "GET";
    if (method !== "GET" && method !== "HEAD") return next();

    const rawUrl = req.url ?? "";
    const pathname = decodeURIComponent(rawUrl.split("?")[0] ?? "");
    if (!pathname.startsWith(route)) return next();

    const rel = pathname.slice(route.length);
    if (rel === "") return next();

    // 防目录穿越：解析后必须仍在 root 之内
    const target = path.resolve(root, rel);
    const rootWithSep = root.endsWith(path.sep) ? root : root + path.sep;
    if (target !== root && !target.startsWith(rootWithSep)) {
      res.statusCode = 403;
      res.setHeader("Content-Type", "text/plain; charset=utf-8");
      res.end("Forbidden: path escapes the model root");
      return;
    }

    let stat: fs.Stats;
    try {
      stat = fs.statSync(target);
    } catch {
      // 404 信息带明确路径，方便排查“本地权重没下全 / 目录指错”
      res.statusCode = 404;
      res.setHeader("Content-Type", "text/plain; charset=utf-8");
      res.end(
        `Local model file not found: ${rel}\n` +
          `Looked in: ${target}\n` +
          `Model root: ${root}\n` +
          (fs.existsSync(root)
            ? ""
            : "The model root itself does not exist. Run `pnpm fetch:models` to populate it.\n"),
      );
      return;
    }

    if (!stat.isFile()) return next();

    const ext = path.extname(target).toLowerCase();
    const baseHeaders: Record<string, string> = {
      "Content-Type": MIME_TYPES[ext] ?? "application/octet-stream",
      "Accept-Ranges": "bytes",
      // 模型动辄上百 MB，不进 HTTP 缓存，避免在浏览器里再存一份副本
      "Cache-Control": "no-store",
      // 页面开了 COEP（为了 ORT WASM 多线程），显式声明权重是同源资源
      "Cross-Origin-Resource-Policy": "same-origin",
      "X-Served-From": "local-models",
    };

    const range = parseRange(req.headers.range, stat.size);
    const start = range ? range.start : 0;
    const end = range ? range.end : stat.size - 1;

    res.statusCode = range ? 206 : 200;
    for (const [k, v] of Object.entries(baseHeaders)) res.setHeader(k, v);
    res.setHeader("Content-Length", String(end - start + 1));
    if (range) res.setHeader("Content-Range", `bytes ${start}-${end}/${stat.size}`);

    const printable = stat.size > 1024 * 1024 ? `${(stat.size / 1024 / 1024).toFixed(1)}MB` : `${stat.size}B`;
    if (verbose || stat.size > 1024 * 1024) {
      console.log(`[local-models] ${method} ${rel} → ${res.statusCode} (${printable})`);
    }

    if (method === "HEAD") {
      res.end();
      return;
    }

    const stream = fs.createReadStream(target, { start, end });
    stream.on("error", (err) => {
      console.error(`[local-models] 读取失败 ${target}:`, err.message);
      if (!res.headersSent) {
        res.statusCode = 500;
        res.end("Failed to read local model file");
      } else {
        res.destroy();
      }
    });
    res.on("close", () => stream.destroy());
    stream.pipe(res);
  };

  const report = () => {
    if (fs.existsSync(root)) {
      // 兼容两种布局：<root>/<repo>/config.json 与 <root>/<org>/<repo>/config.json
      const repos: string[] = [];
      for (const entry of fs.readdirSync(root, { withFileTypes: true })) {
        if (!entry.isDirectory()) continue;
        const firstDir = path.join(root, entry.name);
        if (fs.existsSync(path.join(firstDir, "config.json"))) {
          repos.push(entry.name);
          continue;
        }
        for (const child of fs.readdirSync(firstDir, { withFileTypes: true })) {
          if (
            child.isDirectory() &&
            fs.existsSync(path.join(firstDir, child.name, "config.json"))
          ) {
            repos.push(`${entry.name}/${child.name}`);
          }
        }
      }
      console.log(
        `[local-models] 本地模型目录 ${root}` +
          (repos.length
            ? `（发现 ${repos.length} 个可用仓库：${repos.join(", ")}）`
            : "（为空，将按 VITE_MODEL_SOURCE 回退在线下载）"),
      );
    } else {
      console.log(
        `[local-models] 未发现本地模型目录 ${root}` +
          " —— 默认 auto 模式会从 Hugging Face 在线下载；离线演示请先执行 `pnpm fetch:models`",
      );
    }
  };

  return {
    name: "webgpu-agent:local-models",
    configureServer(server) {
      report();
      server.middlewares.use(handler);
    },
    configurePreviewServer(server) {
      report();
      server.middlewares.use(handler);
    },
  };
}

export default localModels;
