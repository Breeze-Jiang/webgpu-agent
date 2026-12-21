#!/usr/bin/env node
/**
 * 下载本地演示所需的 ONNX 权重与分词器文件到 models/ 目录，供离线模式使用。
 *
 * 用法：
 *   pnpm fetch:models                        # 下载主模型 + 兼容模型（q4）
 *   pnpm fetch:models -- --only primary      # 只下载主模型
 *   pnpm fetch:models -- --only compatibility
 *   pnpm fetch:models -- --dtype q4          # 量化档位（默认 q4）
 *   pnpm fetch:models -- --dir ./models      # 输出目录（默认 <项目根>/models）
 *   pnpm fetch:models -- --dry-run           # 只列出将下载的文件与体积
 *
 * 特性：断点续传（Range）、按远端 Content-Length 校验完整性、失败自动重试。
 * 不依赖任何第三方包，Node.js >= 20 直接运行。
 */
import fs from "node:fs";
import fsp from "node:fs/promises";
import path from "node:path";
import { once } from "node:events";
import { fileURLToPath } from "node:url";

const HF_HOST = (process.env.HF_ENDPOINT || "https://huggingface.co").replace(/\/+$/, "");
const PROJECT_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

const PROFILES = {
  primary: {
    label: "主模型 LFM2.5-350M-Instruct",
    id: "onnx-community/LFM2.5-350M-ONNX",
  },
  compatibility: {
    label: "兼容模型 SmolLM2-135M-Instruct",
    id: "onnx-community/SmolLM2-135M-Instruct-ONNX",
  },
};

/** 分词器 / 模型配置等根目录小文件（存在才下载）。 */
const ROOT_FILES = new Set([
  "config.json",
  "generation_config.json",
  "tokenizer.json",
  "tokenizer_config.json",
  "special_tokens_map.json",
  "vocab.json",
  "merges.txt",
  "chat_template.jinja",
  "preprocessor_config.json",
  "quantize_config.json",
]);

function printHelp() {
  console.log(`用法: node scripts/fetch-model.mjs [选项]

选项:
  --only <all|primary|compatibility>  选择要下载的模型（默认 all）
  --dtype <q4>                        量化档位（默认 q4）
  --dir <path>                        输出目录（默认 <项目根>/models，也可用 WEBGPU_MODEL_ROOT）
  --dry-run                           只列出文件与体积，不实际下载
  -h, --help                          显示帮助

环境变量:
  HF_ENDPOINT                         覆盖 Hugging Face 地址（如 https://hf-mirror.com）`);
}

function parseArgs(argv) {
  const options = {
    only: "all",
    dtype: "q4",
    dir: process.env.WEBGPU_MODEL_ROOT
      ? path.resolve(process.env.WEBGPU_MODEL_ROOT)
      : path.join(PROJECT_ROOT, "models"),
    dryRun: false,
  };

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "-h" || arg === "--help") {
      printHelp();
      process.exit(0);
    } else if (arg === "--dry-run") {
      options.dryRun = true;
    } else if (arg === "--only" || arg === "--dtype" || arg === "--dir") {
      const value = argv[++i];
      if (!value) {
        throw new Error(`选项 ${arg} 缺少取值`);
      }
      const key = arg.slice(2);
      options[key] = key === "dir" ? path.resolve(value) : value;
    } else {
      throw new Error(`未知参数: ${arg}（用 --help 查看用法）`);
    }
  }

  if (!["all", "primary", "compatibility"].includes(options.only)) {
    throw new Error(`--only 只能是 all / primary / compatibility，收到: ${options.only}`);
  }
  if (!/^[a-z0-9_]+$/i.test(options.dtype)) {
    throw new Error(`--dtype 不合法: ${options.dtype}`);
  }
  options.dtype = options.dtype.toLowerCase();
  return options;
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes)) return "?";
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

/** 选出某个模型在指定 dtype 下需要下载的文件。 */
function selectFiles(fileList, dtype) {
  const onnxPrefix = `onnx/model_${dtype}.`;
  return fileList
    .filter((name) => {
      if (ROOT_FILES.has(name)) return true;
      // 仅匹配目标量化档位，例如 onnx/model_q4.onnx / onnx/model_q4.onnx_data
      // （不会误匹配 model_q4f16.onnx 这类其它档位）
      return name.startsWith(onnxPrefix);
    })
    .sort();
}

async function fetchJson(url) {
  const res = await fetch(url, { headers: { Accept: "application/json" } });
  if (!res.ok) {
    throw new Error(`请求失败 ${res.status} ${res.statusText}: ${url}`);
  }
  return await res.json();
}

async function headRemote(url) {
  const res = await fetch(url, { method: "HEAD", redirect: "follow" });
  if (!res.ok) {
    throw new Error(`HEAD 请求失败 ${res.status} ${res.statusText}: ${url}`);
  }
  const length = Number(res.headers.get("content-length"));
  return { size: Number.isFinite(length) && length > 0 ? length : null };
}

/**
 * 下载单个文件：支持断点续传与完整性校验。
 * @returns {Promise<{ skipped: boolean; size: number }>}
 */
async function downloadFile({ url, dest, expectedSize, label }) {
  let existing = 0;
  try {
    existing = (await fsp.stat(dest)).size;
  } catch {
    existing = 0;
  }

  if (expectedSize !== null && existing === expectedSize) {
    console.log(`  ✓ 已是最新，跳过 ${label}（${formatBytes(existing)}）`);
    return { skipped: true, size: existing };
  }
  if (existing > 0 && expectedSize !== null && existing > expectedSize) {
    // 本地文件比远端还大，说明已损坏：删掉重下
    await fsp.rm(dest, { force: true });
    existing = 0;
  }
  // 本地文件大小未知且已有内容时按「完整」处理（罕见情况，避免重复下载）
  if (existing > 0 && expectedSize === null) {
    console.log(`  ✓ 已存在 ${label}（${formatBytes(existing)}），跳过`);
    return { skipped: true, size: existing };
  }

  await fsp.mkdir(path.dirname(dest), { recursive: true });

  const headers = {};
  if (existing > 0) headers.Range = `bytes=${existing}-`;
  const res = await fetch(url, { headers, redirect: "follow" });
  if (!res.ok && res.status !== 206) {
    throw new Error(`下载失败 ${res.status} ${res.statusText}: ${url}`);
  }
  if (!res.body) throw new Error(`下载响应没有 body: ${url}`);

  const append = res.status === 206 && existing > 0;
  if (!append && existing > 0) {
    // 服务端忽略了 Range，重新全量写入
    await fsp.rm(dest, { force: true });
  }
  const startAt = append ? existing : 0;
  const contentLength = Number(res.headers.get("content-length"));
  const total =
    expectedSize ?? (Number.isFinite(contentLength) ? contentLength + startAt : null);

  console.log(
    `  ↓ ${label}（${formatBytes(total ?? 0)}${append ? `，从 ${formatBytes(startAt)} 处续传` : ""}）`,
  );

  const file = fs.createWriteStream(dest, { flags: append ? "a" : "w" });
  let downloaded = startAt;
  let lastReport = 0;
  const startedAt = Date.now();

  const reportProgress = () => {
    const now = Date.now();
    // 终端里每 400ms 刷新同一行；被重定向到文件/CI 时每 4 秒输出一行日志。
    if (now - lastReport < (process.stdout.isTTY ? 400 : 4000)) return;
    lastReport = now;
    const elapsed = Math.max((now - startedAt) / 1000, 0.001);
    const speed = (downloaded - startAt) / elapsed;
    const percent = total ? ` ${((downloaded / total) * 100).toFixed(1)}%` : "";
    const line =
      `    ${label}: ${formatBytes(downloaded)} / ${formatBytes(total ?? 0)}${percent}` +
      ` · ${formatBytes(speed)}/s`;
    if (process.stdout.isTTY) {
      process.stdout.write(`\r${line}   `);
    } else {
      console.log(line);
    }
  };

  try {
    for await (const chunk of res.body) {
      const buf = Buffer.from(chunk);
      downloaded += buf.byteLength;
      if (!file.write(buf)) {
        await once(file, "drain");
      }
      reportProgress();
    }
  } finally {
    await new Promise((resolve, reject) => {
      file.end(() => resolve());
      file.on("error", reject);
    });
    if (process.stdout.isTTY) process.stdout.write("\r\x1b[2K");
  }

  if (total !== null && downloaded !== total) {
    throw new Error(
      `文件大小不一致 ${label}: 期望 ${total}，实际 ${downloaded}（可重新运行本脚本续传）`,
    );
  }
  console.log(`  ✓ 完成 ${label}（${formatBytes(downloaded)}）`);
  return { skipped: false, size: downloaded };
}

async function downloadProfile(profileKey, options) {
  const profile = PROFILES[profileKey];
  console.log(`\n== ${profile.label}（${profile.id}，dtype=${options.dtype}）==`);

  const info = await fetchJson(`${HF_HOST}/api/models/${profile.id}`);
  const allFiles = (info.siblings ?? []).map((s) => s.rfilename).filter(Boolean);
  const files = selectFiles(allFiles, options.dtype);
  if (files.length === 0) {
    throw new Error(`仓库里没有匹配 dtype=${options.dtype} 的文件，请检查 --dtype`);
  }

  const plan = [];
  for (const file of files) {
    const url = `${HF_HOST}/${profile.id}/resolve/main/${file}`;
    const { size } = await headRemote(url);
    plan.push({ file, url, size });
  }

  const totalBytes = plan.reduce((sum, item) => sum + (item.size ?? 0), 0);
  console.log(`  文件 ${plan.length} 个，共约 ${formatBytes(totalBytes)}`);
  if (options.dryRun) {
    for (const item of plan) {
      console.log(`  - ${item.file}\t${formatBytes(item.size ?? 0)}`);
    }
    return { files: plan.map((p) => ({ path: p.file, size: p.size })), totalBytes, id: profile.id };
  }

  const manifestFiles = [];
  for (const item of plan) {
    const dest = path.join(options.dir, profile.id, item.file);
    let lastError = null;
    for (let attempt = 1; attempt <= 3; attempt += 1) {
      try {
        const result = await downloadFile({
          url: item.url,
          dest,
          expectedSize: item.size,
          label: item.file,
        });
        manifestFiles.push({ path: item.file, size: result.size });
        lastError = null;
        break;
      } catch (error) {
        lastError = error;
        if (attempt < 3) {
          const wait = attempt * 1500;
          console.warn(`  ! ${item.file} 第 ${attempt} 次失败（${error.message}），${wait}ms 后重试…`);
          await new Promise((resolve) => setTimeout(resolve, wait));
        }
      }
    }
    if (lastError) throw lastError;
  }
  return { files: manifestFiles, totalBytes, id: profile.id };
}

async function main() {
  const options = parseArgs(process.argv.slice(2));
  const keys =
    options.only === "all" ? ["primary", "compatibility"] : [options.only];

  console.log(`模型输出目录: ${options.dir}`);
  console.log(`Hugging Face 端点: ${HF_HOST}`);
  console.log(`量化档位: ${options.dtype}${options.dryRun ? "（dry-run）" : ""}`);

  const results = [];
  for (const key of keys) {
    results.push({ key, ...(await downloadProfile(key, options)) });
  }

  if (options.dryRun) {
    console.log("\n（dry-run 结束，未写入任何文件）");
    return;
  }

  await fsp.mkdir(options.dir, { recursive: true });
  const manifestPath = path.join(options.dir, "manifest.json");
  await fsp.writeFile(
    manifestPath,
    JSON.stringify(
      {
        dtype: options.dtype,
        generatedAt: new Date().toISOString(),
        models: Object.fromEntries(
          results.map((r) => [r.id.replace("/", "__"), { repoId: r.id, files: r.files }]),
        ),
      },
      null,
      2,
    ) + "\n",
    "utf-8",
  );

  console.log(`\n全部完成，权重目录: ${options.dir}`);
  console.log(`文件清单: ${manifestPath}`);
  console.log("现在运行 `pnpm dev` 即可：默认 auto 模式会探测到本地权重，断网也能推理。");
}

main().catch((error) => {
  console.error(`\n下载失败: ${error.message}`);
  process.exitCode = 1;
});
