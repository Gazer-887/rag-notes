"""问渠图形前台：本地单页问答界面（标准库实现，零新增依赖）。

用法：
    python src/web.py
    python src/web.py --port 9000 --persist data/chroma-example
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

for _k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_k, None)
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

STATE: dict = {"ready": False, "error": "尚未初始化"}


def init_backend(persist: str, model: str | None, base_url: str,
                 embed_model: str | None = None) -> None:
    try:
        import chromadb
        from chromadb.config import Settings
        from embed import OllamaEmbedder
        from llm import DEFAULT_MODEL, OllamaChat, ensure_service
        from retrieve import HybridRetriever, find_pinned, has_collection

        ensure_service(base_url)
        path = Path(persist).expanduser()
        if not path.is_absolute():
            path = ROOT / path
        if not path.exists():
            STATE.update(ready=False, error=f"找不到向量库 {path}，先入库：python src/index.py <语料目录> {persist} --project <项目名>")
            return
        client = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
        kb_ready = has_collection(client, "kb_entries")
        col = client.get_collection("source_chunks")
        embedder = OllamaEmbedder(model=embed_model or "qwen3-embedding:0.6b",
                                 base_url=base_url.rstrip("/") + "/v1")
        STATE.update(
            ready=True, error="", client=client, col=col, kb_ready=kb_ready,
            total=col.count(),
            kb_total=client.get_collection("kb_entries").count() if kb_ready else 0,
            model=model or DEFAULT_MODEL, embedder=embedder,
            chat=OllamaChat(model=model or DEFAULT_MODEL, base_url=base_url),
            retriever=HybridRetriever(client, embedder, expand_neighbors=True),
            pinned=find_pinned(col, "已被修订"),
        )
    except BaseException as e:
        if isinstance(e, KeyboardInterrupt):
            raise
        STATE.update(ready=False, error=f"{type(e).__name__}: {e}（Ollama 没起先运行 ollama serve）")


def do_ask(question: str, k: int = 5, project: str | None = None) -> dict:
    if not STATE.get("ready"):
        return {"error": STATE.get("error", "后端未就绪")}
    from qa import ask

    where = {"source_project": project} if project else None
    hits = STATE["retriever"].search(question, k=k, where=where)
    ans = ask(question, hits, STATE["chat"], pinned=STATE.get("pinned"))
    return {
        "answer": ans.text,
        "hits": [
            {"label": h.label(), "text": h.text.strip()[:1200],
             "score": round(float(getattr(h, "score", 0) or 0), 4),
             "is_kb": bool(getattr(h, "is_kb", False))}
            for h in hits if not h.meta.get("ctx_of")
        ],
    }


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>问渠 · 本地知识库问答</title>
<style>
:root{--bg:#f5f6f8;--card:#fff;--text:#1c1f24;--muted:#6b7280;--border:#e4e7ec;--accent:#1f5fbf;--accent-hover:#174a96;--soft:#eef2f8;--err-bg:#fef2f2;--err-border:#f3c2c2;--err-text:#a11a1a}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei","PingFang SC",sans-serif;font-size:15px;line-height:1.6}
.wrap{max-width:1060px;margin:0 auto;padding:28px 20px 48px}
header{display:flex;align-items:baseline;justify-content:space-between;gap:16px;flex-wrap:wrap;margin-bottom:18px}
h1{font-size:24px;font-weight:600;margin:0;letter-spacing:.5px}
#status{font-size:13px;color:var(--muted)}
#status.err{color:var(--err-text)}
.card{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:18px 20px;margin-bottom:16px}
textarea{width:100%;min-height:104px;border:1px solid var(--border);border-radius:8px;padding:12px 14px;font:inherit;font-size:16px;color:var(--text);background:#fff;resize:vertical;outline:none}
textarea:focus{border-color:var(--accent);box-shadow:0 0 0 3px rgba(31,95,191,.12)}
.row{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-top:12px;flex-wrap:wrap}
.hint{font-size:13px;color:var(--muted)}
button{font:inherit;cursor:pointer}
.primary{background:var(--accent);color:#fff;border:none;border-radius:8px;padding:9px 22px;font-size:15px;font-weight:500}
.primary:hover{background:var(--accent-hover)}
.primary:disabled{opacity:.55;cursor:default}
.examples{display:flex;gap:8px;flex-wrap:wrap;margin-top:14px;padding-top:12px;border-top:1px solid var(--border)}
.ex{background:var(--soft);border:1px solid transparent;border-radius:16px;padding:5px 12px;font-size:13px;color:#374151}
.ex:hover{border-color:var(--accent);color:var(--accent)}
.grid{display:grid;grid-template-columns:minmax(0,1.05fr) minmax(0,.95fr);gap:16px;align-items:start}
@media(max-width:860px){.grid{grid-template-columns:1fr}}
.cap{font-size:12px;color:var(--muted);letter-spacing:.08em;margin-bottom:10px}
#answer{white-space:pre-wrap;font-size:15px;line-height:1.8;min-height:220px}
.muted{color:var(--muted);font-size:14px}
.hit{border:1px solid var(--border);border-radius:8px;padding:12px 14px 12px 46px;margin:10px 0;position:relative;background:#fff}
.num{position:absolute;left:12px;top:12px;width:24px;height:24px;border-radius:50%;background:var(--soft);color:var(--accent);font-size:12px;font-weight:600;display:flex;align-items:center;justify-content:center}
.src{font-size:13px;color:var(--muted);margin-bottom:6px;word-break:break-word}
.txt{white-space:pre-wrap;font-size:14px;line-height:1.7;color:#374151}
.errbox{background:var(--err-bg);border:1px solid var(--err-border);color:var(--err-text);border-radius:8px;padding:12px 14px;font-size:14px}
footer{text-align:center;color:var(--muted);font-size:12px;margin-top:8px}
</style>
</head>
<body>
<div class="wrap">
<header><h1>问渠</h1><div id="status">正在连接…</div></header>
<div class="card">
<textarea id="q" placeholder="输入你的问题，例如：那个 bug 的根因是什么？"></textarea>
<div class="row">
<span class="hint">Ctrl + Enter 发送</span>
<button class="primary" id="go">提问</button>
</div>
<div class="examples">
<button class="ex">这些示例讲了什么？</button>
<button class="ex">为什么不能事后补偿？</button>
<button class="ex">材料里写了哪些模型选型？</button>
</div>
</div>
<div class="grid">
<section class="card">
<div class="cap">回答</div>
<div id="answer" class="muted">输入问题后，这里会显示带编号引用的回答。</div>
</section>
<section class="card">
<div class="cap">引用材料</div>
<div id="hits"><div class="muted">检索到的原文材料会显示在这里。</div></div>
</section>
</div>
<footer>问渠 · 本地运行 · 数据不出本机</footer>
</div>
<script>
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
fetch('/api/status').then(r => r.json()).then(s => {
  const el = $('status');
  if (s.ready) { el.textContent = `原文层 ${s.total} 块 · 知识层 ${s.kb_total} 条 · 模型 ${s.model}`; }
  else { el.textContent = s.error || '后端未就绪'; el.classList.add('err'); }
}).catch(e => { const el = $('status'); el.textContent = '状态读取失败：' + e; el.classList.add('err'); });
document.querySelectorAll('.ex').forEach(b => b.onclick = () => { $('q').value = b.textContent; ask(); });
$('go').onclick = ask;
$('q').addEventListener('keydown', e => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) ask(); });
async function ask() {
  const q = $('q').value.trim();
  if (!q) return;
  $('go').disabled = true;
  $('go').textContent = '查询中…';
  $('answer').className = 'muted';
  $('answer').textContent = '正在检索并生成回答…';
  $('hits').innerHTML = '<div class="muted">正在检索…</div>';
  try {
    const r = await fetch('/api/ask', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({question:q, k:5})});
    const d = await r.json();
    if (d.error) {
      $('answer').className = '';
      $('answer').innerHTML = '<div class="errbox">' + esc(d.error) + '</div>';
      $('hits').innerHTML = '';
      return;
    }
    $('answer').className = '';
    $('answer').textContent = d.answer || '（无回答）';
    $('hits').innerHTML = d.hits.length
      ? d.hits.map((h, i) => `<div class="hit"><span class="num">${i+1}</span><div class="src">${esc(h.label)}${h.is_kb ? ' · 知识层' : ''}</div><div class="txt">${esc(h.text)}</div></div>`).join('')
      : '<div class="muted">未检索到相关材料。</div>';
  } catch (e) {
    $('answer').className = '';
    $('answer').innerHTML = '<div class="errbox">请求失败：' + esc(String(e)) + '</div>';
  } finally {
    $('go').disabled = false;
    $('go').textContent = '提问';
  }
}
</script>
</body>
</html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/api/status":
            data = {k: STATE.get(k) for k in ("ready", "error", "total", "kb_total", "model")}
            self._send(200, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8")
        else:
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")

    def do_POST(self) -> None:
        if self.path != "/api/ask":
            self._send(404, b"{}", "application/json")
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n) or b"{}")
            out = do_ask(str(req.get("question", "")).strip(),
                         int(req.get("k", 5)), req.get("project"))
        except Exception as e:
            out = {"error": f"{type(e).__name__}: {e}"}
        self._send(200, json.dumps(out, ensure_ascii=False).encode(), "application/json; charset=utf-8")


def main() -> int:
    from config import load_config
    cfg = load_config()
    ap = argparse.ArgumentParser(description="问渠图形前台")
    ap.add_argument("--persist", default=cfg["persist_dir"])
    ap.add_argument("--port", type=int, default=cfg["port"])
    ap.add_argument("--model", default=cfg["model"])
    ap.add_argument("--base-url", default=cfg["base_url"])
    args = ap.parse_args()
    init_backend(args.persist, args.model, args.base_url, cfg["embed_model"])
    print(f"问渠前台：http://127.0.0.1:{args.port}  （Ctrl-C 退出）")
    if not STATE.get("ready"):
        print("⚠ 后端未就绪，页面会显示原因：", STATE.get("error"))
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
