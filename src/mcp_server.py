"""rag-notes MCP 服务器（stdio）——把本地知识库挂给支持 MCP 的 AI 客户端。

## 分工设计：库当「资料员」，宿主 AI 当「嘴」

- `search_notes`（主）：**只做检索** —— 把原文材料连出处递出去，
  由宿主 AI 自己组织答案（它通常比本机 4B 更聪明）
- `ask_notes`（备）：调本机模型生成完整答案（慢，且要本机 Ollama）
- `list_projects`：库里收录了哪些项目/语料（给宿主 AI 导航用）

## 隐私边界（重要）

stdio 传输 = **本机子进程、不开网络端口**。但材料会进入宿主 AI 的
对话上下文 —— 若宿主是云端模型，内容即走「AI 读取」通道（项目红线里的
已知例外）。**只在本机 AI 客户端上挂载本服务。**

## 客户端配置（示例，路径按需改）

    {
      "mcpServers": {
        "rag-notes": {
          "command": "python",
          "args": ["<仓库>/src/mcp_server.py", "--persist", "<仓库>/data/chroma"]
        }
      }
    }

依赖：`pip install mcp`（可选功能，不装不影响问答 CLI）。
手动调试：`python src/mcp_server.py --persist data/chroma`

⚠️ stdio 模式下 **stdout 是协议通道** —— 本文件（及其调用的代码路径）
不得向 stdout 打印任何东西；诊断信息一律走 stderr。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# ⚠️ 必须在 import httpx / openai 之前清代理（同 cli.py：全局代理会劫走
#    到本机 127.0.0.1 的请求，见 problem/003 坑 C）
for _k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_k, None)
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError as exc:  # pragma: no cover
    print(f"⚠️ 需要 MCP SDK：pip install mcp（缺少：{exc}）", file=sys.stderr)
    raise SystemExit(2)


class NoteBase:
    """懒加载的知识库门面 —— 三个 MCP 工具共享同一份资源。

    启动时不碰 Chroma / Ollama（客户端拉起服务要快）；第一次工具调用
    才初始化并缓存。Ollama 未启动、库不存在等情形抛 `ToolError`
    （工具级错误：客户端看到友好文案，而不是协议崩溃）。
    """

    def __init__(self, persist: Path, model: str | None = None,
                 embed_model: str | None = None,
                 base_url: str = "http://127.0.0.1:11434"):
        self.persist = persist
        self.model = model
        self.embed_model = embed_model or "qwen3-embedding:0.6b"
        self.base_url = base_url
        self._client = None
        self._embedder = None
        self._retriever = None
        self._pinned = None
        self._chat = None
        self._n_source = 0
        self._n_kb = 0

    def _ensure(self) -> None:
        """建 Chroma 连接（**不碰 Ollama** —— `list_projects` 不该被它拦）。"""
        if self._client is not None:
            return
        if not self.persist.exists():
            raise ToolError(
                f"向量库不存在：{self.persist} —— 先入库："
                f"python src/index.py <语料目录> {self.persist} --project <项目名>")

        import chromadb
        from chromadb.config import Settings
        from retrieve import find_pinned, has_collection

        self._client = chromadb.PersistentClient(
            path=str(self.persist), settings=Settings(anonymized_telemetry=False))
        col = self._client.get_collection("source_chunks")
        self._n_source = col.count()
        self._n_kb = (self._client.get_collection("kb_entries").count()
                      if has_collection(self._client, "kb_entries") else 0)
        self._pinned = find_pinned(col, "已被修订", where={"source_project": "terms"})

    def _ensure_ollama(self) -> None:
        """嵌入/生成所需（懒）：探活 + 建 embedder/retriever。未启动抛 ToolError。"""
        if self._retriever is not None:
            return
        self._ensure()
        from embed import OllamaEmbedder
        from llm import ensure_service
        from retrieve import HybridRetriever

        try:
            ensure_service(self.base_url)
        except SystemExit:
            raise ToolError("Ollama 服务未启动。请先运行：ollama serve") from None

        self._embedder = OllamaEmbedder(model=self.embed_model,
                                       base_url=self.base_url.rstrip("/") + "/v1")
        # 与 cli 一致：邻块扩展默认开（2026-10-13 归因 A/B 正向，learnings/005）
        self._retriever = HybridRetriever(self._client, self._embedder, expand_neighbors=True)

    def _search_hits(self, query: str, k: int, project: str | None):
        self._ensure_ollama()
        where = {"source_project": project} if project else None
        return self._retriever.search(query, k=k, where=where)

    def search(self, query: str, k: int = 5, project: str | None = None) -> str:
        """检索 → 带编号的材料清单（含常驻修订提示，编号与 `ask_notes` 口径一致）。"""
        hits = self._search_hits(query, k, project)
        if not hits:
            return "没有找到相关材料。（可换一种说法，或确认语料已入库。）"
        from qa import build_context
        head = (f"【rag-notes 材料】库共 {self._n_source} 块原文 / {self._n_kb} 条知识条目"
                + (f"，已按项目「{project}」过滤" if project else "")
                + f"；本次命中 {len(hits)} 块。")
        body = build_context(list(self._pinned or []) + list(hits))
        return f"{head}\n\n{body}"

    def ask(self, query: str, k: int = 5, project: str | None = None) -> str:
        """完整问答：检索 + 本机模型生成（答案带出处清单）。"""
        self._ensure_ollama()
        from llm import DEFAULT_MODEL, OllamaChat
        from qa import ask, format_answer
        if self._chat is None:
            self._chat = OllamaChat(model=self.model or DEFAULT_MODEL, base_url=self.base_url)
        hits = self._search_hits(query, k, project)
        return format_answer(ask(query, hits, self._chat, pinned=self._pinned))

    def list_projects(self) -> str:
        """库的范围：各 source_project 的块数。"""
        self._ensure()
        from collections import Counter
        got = self._client.get_collection("source_chunks").get(include=["metadatas"])
        c = Counter((m or {}).get("source_project") or "(未标注)" for m in got["metadatas"])
        lines = [f"库共 {len(got['ids'])} 块原文，收录项目："]
        for name, n in c.most_common():
            lines.append(f"- {name}：{n} 块")
        if self._n_kb:
            lines.append(f"另有知识条目层 {self._n_kb} 条（kb_entries）。")
        return "\n".join(lines)


def build_server(nb: NoteBase) -> MCPServer:
    """把 NoteBase 包装成 MCP 服务器（三个工具）。"""
    mcp = MCPServer(
        "rag-notes",
        instructions=(
            "本地私人笔记知识库（全本地、答案带出处）。"
            "用户问到他笔记里的内容时：先调 search_notes 拿材料，据此作答并标注 [n] 出处；"
            "需要库自己生成的完整答案时用 ask_notes；不确定库的范围时用 list_projects。"
        ),
    )

    @mcp.tool()
    def search_notes(query: str, k: int = 5, project: str | None = None) -> str:
        """检索本地笔记库，返回带出处编号的原文材料（推荐：由你据此组织答案）。
        `project` 可选，用于只查某个项目/语料；不传则查全库。"""
        return nb.search(query, k=k, project=project)

    @mcp.tool()
    def ask_notes(query: str, k: int = 5, project: str | None = None) -> str:
        """用本机模型对笔记库提问，返回完整答案 + 出处清单（较慢；需本机 Ollama 在跑）。"""
        return nb.ask(query, k=k, project=project)

    @mcp.tool()
    def list_projects() -> str:
        """列出笔记库收录的项目/语料及各自规模（了解库的范围用）。"""
        return nb.list_projects()

    return mcp


def main() -> int:
    from config import load_config
    cfg = load_config()
    ap = argparse.ArgumentParser(description="rag-notes MCP 服务器（stdio）")
    ap.add_argument("--persist", default=str(ROOT / cfg["persist_dir"]),
                    help="Chroma 目录（默认取 wenqu.config.json）")
    ap.add_argument("--model", default=cfg["model"],
                    help="ask_notes 的生成模型（默认取配置/llm.DEFAULT_MODEL）")
    ap.add_argument("--base-url", default=cfg["base_url"])
    args = ap.parse_args()

    nb = NoteBase(Path(args.persist).expanduser(), model=args.model,
                  embed_model=cfg["embed_model"], base_url=args.base_url)
    build_server(nb).run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
