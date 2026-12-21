import { memo, useState } from "react";
import { marked } from "marked";
import DOMPurify from "dompurify";

import BotIcon from "./icons/BotIcon";
import BrainIcon from "./icons/BrainIcon";
import UserIcon from "./icons/UserIcon";

import { MathJaxContext, MathJax } from "better-react-mathjax";
import "./Chat.css";

function render(text) {
  // Replace all instances of single backslashes before brackets with double backslashes
  // See https://github.com/markedjs/marked/issues/546 for more information.
  text = text.replace(/\\([\[\]\(\)])/g, "\\\\$1");

  const result = DOMPurify.sanitize(
    marked.parse(text, {
      breaks: true,
    }),
  );
  return result;
}
function Message({ role, content, answerIndex }) {
  // 设定上兼容两类模型：
  //   - 带思维链的推理模型：answerIndex 指向思考段结束位置，thinking 非空；
  //   - 普通指令模型（LFM2.5 / SmolLM2，本项目实际使用）：没有思考段，
  //     answerIndex 为 0 或 undefined，全部 content 直接按回答渲染。
  // 早期只按推理模型的分支渲染，普通模型会卡在三点加载动画、正文空白。
  const hasThinking = answerIndex !== undefined && answerIndex > 0;
  const thinking = hasThinking ? content.slice(0, answerIndex) : "";
  const answer = hasThinking ? content.slice(answerIndex) : content;

  const [showThinking, setShowThinking] = useState(false);

  const doneThinking = answer.length > 0;

  return (
    <div className="flex items-start space-x-4">
      {role === "assistant" ? (
        <>
          <BotIcon className="h-6 w-6 min-h-6 min-w-6 my-3 text-gray-500 dark:text-gray-300" />
          <div className="bg-gray-200 dark:bg-gray-700 rounded-lg p-4">
            <div className="min-h-6 text-gray-800 dark:text-gray-200 overflow-wrap-anywhere">
              {thinking.length > 0 ? (
                <>
                  <div className="bg-white dark:bg-gray-800 rounded-lg flex flex-col">
                    <button
                      className="flex items-center gap-2 cursor-pointer p-4 hover:bg-gray-50 dark:hover:bg-gray-900 rounded-lg "
                      onClick={() => setShowThinking((prev) => !prev)}
                      style={{ width: showThinking ? "100%" : "auto" }}
                    >
                      <BrainIcon
                        className={doneThinking ? "" : "animate-pulse"}
                      />
                      <span>
                        {doneThinking ? "View reasoning." : "Thinking..."}
                      </span>
                      <span className="ml-auto text-gray-700">
                        {showThinking ? "▲" : "▼"}
                      </span>
                    </button>
                    {showThinking && (
                      <MathJax
                        className="border-t border-gray-200 dark:border-gray-700 px-4 py-2"
                        dynamic
                      >
                        <span
                          className="markdown"
                          dangerouslySetInnerHTML={{
                            __html: render(thinking),
                          }}
                        />
                      </MathJax>
                    )}
                  </div>
                  {doneThinking && (
                    <MathJax className="mt-2" dynamic>
                      <span
                        className="markdown"
                        dangerouslySetInnerHTML={{
                          __html: render(answer),
                        }}
                      />
                    </MathJax>
                  )}
                </>
              ) : answer.length > 0 ? (
                // 无思维链模型（answerIndex 为 0 / undefined）：直接把全部内容当回答渲染。
                <MathJax dynamic>
                  <span
                    className="markdown"
                    dangerouslySetInnerHTML={{
                      __html: render(answer),
                    }}
                  />
                </MathJax>
              ) : (
                <span className="h-6 flex items-center gap-1">
                  <span className="w-2.5 h-2.5 bg-gray-600 dark:bg-gray-300 rounded-full animate-pulse"></span>
                  <span className="w-2.5 h-2.5 bg-gray-600 dark:bg-gray-300 rounded-full animate-pulse animation-delay-200"></span>
                  <span className="w-2.5 h-2.5 bg-gray-600 dark:bg-gray-300 rounded-full animate-pulse animation-delay-400"></span>
                </span>
              )}
            </div>
          </div>
        </>
      ) : (
        <>
          <UserIcon className="h-6 w-6 min-h-6 min-w-6 my-3 text-gray-500 dark:text-gray-300" />
          <div className="bg-blue-500 text-white rounded-lg p-4">
            <p className="min-h-6 overflow-wrap-anywhere">{content}</p>
          </div>
        </>
      )}
    </div>
  );
}

// 流式输出时只有最后一条消息的 content 会变化：memo 让历史消息跳过
// 重新渲染，避免每次 update 都重跑 marked.parse + DOMPurify + MathJax。
const MemoMessage = memo(Message);

export default function Chat({ messages }) {
  const empty = messages.length === 0;

  return (
    <div
      className={`flex-1 p-6 max-w-[960px] w-full ${empty ? "flex flex-col items-center justify-end" : "space-y-4"}`}
    >
      {/* MathJax 也走本地副本（public/mathjax/），与权重、ORT WASM 一起做到
          “断网可用”——默认配置会从 jsdelivr CDN 拉取，断网时公式渲染失败。 */}
      <MathJaxContext src="/mathjax/tex-mml-chtml.js">
        {empty ? (
          <div className="text-xl">模型已就绪，输入问题开始对话。</div>
        ) : (
          messages.map((msg, i) => <MemoMessage key={`message-${i}`} {...msg} />)
        )}
      </MathJaxContext>
    </div>
  );
}
