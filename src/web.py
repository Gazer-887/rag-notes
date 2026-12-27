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
            STATE.update(ready=False, error=f"找不到向量库 {path}，先入库："
                         f"python src/index.py <语料目录> {persist} --project <项目名>")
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
:root{
  --ink:#151d1b;--ink-2:#1f2b28;--paper:#f4efe4;--card:#fbf8f1;
  --text:#1b211e;--muted:#6d746d;--line:rgba(27,33,30,.14);
  --cinnabar:#b5402c;--cinnabar-d:#963121;--teal:#2d635d;
  --serif:"Source Han Serif SC","Noto Serif CJK SC","STZhongsong","Songti SC","SimSun",Georgia,serif;
  --sans:"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
}
*{box-sizing:border-box}
html,body{min-height:100%}
body{margin:0;background:var(--paper);color:var(--text);font-family:var(--serif);
  -webkit-font-smoothing:antialiased}
button{font:inherit}
.page{display:grid;grid-template-columns:318px minmax(0,1fr);min-height:100vh}

.rail{position:relative;background:var(--ink);color:#efe9dc;padding:42px 32px 28px;display:flex;
  flex-direction:column;overflow:hidden}
.rail::after{content:"渠";position:absolute;right:-28px;bottom:96px;font-size:240px;line-height:1;
  color:rgba(239,233,220,.035);pointer-events:none;font-weight:700}
.brand{display:flex;align-items:center;gap:14px;position:relative;z-index:1}
.seal{width:48px;height:48px;flex:0 0 48px;background:var(--cinnabar);color:#fff8ee;display:flex;
  flex-direction:column;align-items:center;justify-content:center;font-size:14px;line-height:1.12;
  font-weight:700;border-radius:2px;box-shadow:inset 0 0 0 2px rgba(255,248,238,.22);
  transform:rotate(-2deg)}
h1{margin:0;font-size:42px;font-weight:700;letter-spacing:7px;line-height:1}
.brand-sub{font-family:var(--sans);font-size:9px;letter-spacing:.26em;color:rgba(239,233,220,.48);
  margin-top:8px}
.verse{margin:46px 0 0;padding-left:14px;border-left:1px solid rgba(239,233,220,.22);font-size:13px;
  line-height:2.15;letter-spacing:1.5px;color:rgba(239,233,220,.7)}
.verse small{display:block;margin-top:6px;font-family:var(--sans);font-size:9px;
  letter-spacing:.16em;color:rgba(239,233,220,.36)}
.examples{margin-top:38px;position:relative;z-index:1}
.cap{font-family:var(--sans);font-size:10px;letter-spacing:.22em;color:rgba(239,233,220,.4);
  margin-bottom:10px}
.ex{display:flex;gap:11px;width:100%;background:none;border:0;
  border-top:1px solid rgba(239,233,220,.13);padding:11px 0;color:rgba(239,233,220,.8);
  font-family:var(--serif);font-size:13px;line-height:1.55;text-align:left;cursor:pointer;
  transition:color .2s,padding .2s}
.ex i{font-family:Georgia,serif;font-style:normal;font-size:10px;letter-spacing:.04em;
  color:var(--cinnabar);padding-top:3px;transition:color .2s}
.ex:hover{color:#fff;padding-left:5px}
.ex:hover i{color:#e36b50}
.meta{margin-top:auto;padding-top:20px;border-top:1px solid rgba(239,233,220,.16);
  font-family:var(--sans);position:relative;z-index:1}
.meta-row{display:flex;justify-content:space-between;align-items:baseline;padding:6px 0}
.meta-row span{font-size:10px;letter-spacing:.14em;color:rgba(239,233,220,.42)}
.meta-row b{font-weight:500;font-size:12px;color:#f2ecdf;font-variant-numeric:tabular-nums;
  letter-spacing:.02em}
.status{display:flex;align-items:center;gap:8px;margin-top:16px;font-family:var(--sans);
  font-size:10px;letter-spacing:.1em;color:rgba(239,233,220,.55)}
.dot{width:6px;height:6px;border-radius:50%;background:#72c092;
  box-shadow:0 0 0 3px rgba(114,192,146,.14)}
.dot.err{background:#e36b50;box-shadow:0 0 0 3px rgba(227,107,80,.16)}

.main{position:relative;min-width:0;padding:38px 60px 24px;display:flex;flex-direction:column;
  overflow:hidden;
  background:radial-gradient(900px 520px at 82% 4%,rgba(255,255,255,.75),transparent 62%)}
.flow{position:absolute;top:0;right:0;width:58%;height:100%;color:var(--teal);opacity:.1;
  pointer-events:none}
.flow path:nth-child(2){stroke-dasharray:3 8;animation:drift 22s linear infinite}
@keyframes drift{to{stroke-dashoffset:-240}}
.topline{position:relative;z-index:1;display:flex;justify-content:space-between;gap:16px;
  font-family:var(--sans);font-size:10px;letter-spacing:.2em;color:var(--muted);padding-bottom:14px;
  border-bottom:1px solid var(--line)}
.ask{position:relative;z-index:1;margin-top:26px;padding-bottom:14px;
  border-bottom:1px solid var(--ink)}
.ask-label{font-family:var(--sans);font-size:10px;letter-spacing:.2em;color:var(--muted);
  margin-bottom:8px}
textarea{display:block;width:100%;min-height:82px;padding:0;border:0;outline:none;resize:none;
  background:transparent;color:var(--text);font-family:var(--serif);font-size:25px;line-height:1.62;
  letter-spacing:.5px}
textarea::placeholder{color:rgba(27,33,30,.3)}
.ask-bar{display:flex;justify-content:space-between;align-items:center;gap:14px;margin-top:8px}
.hint{font-family:var(--sans);font-size:10px;letter-spacing:.08em;color:var(--muted)}
.send{display:inline-flex;align-items:center;gap:9px;border:0;border-radius:2px;
  background:var(--cinnabar);color:#fff8ee;padding:10px 20px;font-family:var(--sans);font-size:12px;
  letter-spacing:.16em;cursor:pointer;box-shadow:0 6px 18px rgba(181,64,44,.18);
  transition:background .2s,transform .2s}
.send:hover{background:var(--cinnabar-d);transform:translateY(-1px)}
.send:disabled{opacity:.5;cursor:default;transform:none}
.send .arr{font-family:Georgia,serif;font-size:14px;line-height:1}

.stage{position:relative;z-index:1;flex:1;padding-top:30px}
.empty{position:relative;min-height:360px;display:flex;flex-direction:column;justify-content:center;
  padding-left:6px}
.empty.hide{display:none}
.ripple{position:absolute;right:6%;top:50%;width:330px;height:330px;transform:translateY(-50%);
  color:var(--teal);opacity:.14;pointer-events:none}
.ripple circle{fill:none;stroke:currentColor;stroke-width:1}
.ripple circle:nth-child(2){stroke-dasharray:2 6}
.ripple circle:nth-child(4){opacity:.5}
.quote{margin:0;font-size:38px;line-height:1.58;letter-spacing:5px;font-weight:700;
  color:rgba(27,33,30,.72);position:relative}
.sub{margin:18px 0 0;font-family:var(--sans);font-size:11px;letter-spacing:.18em;color:var(--muted)}

.result{display:none;grid-template-columns:minmax(0,1.35fr) minmax(250px,.65fr);gap:42px;
  align-items:start}
.result.show{display:grid}
.q-echo{display:flex;gap:12px;align-items:flex-start;padding-bottom:16px;
  border-bottom:1px solid var(--line);margin-bottom:22px}
.q-mark{flex:0 0 26px;height:26px;display:grid;place-items:center;background:var(--ink);
  color:#f4efe4;font-size:13px;line-height:1;border-radius:2px;margin-top:3px}
.q-echo p{margin:0;font-size:23px;line-height:1.55;letter-spacing:.5px;font-weight:700}
#answer{font-size:16.5px;line-height:2.05;color:#232a26;white-space:pre-wrap;word-break:break-word}
#answer strong{font-weight:700;color:#101613}
#answer code{font-family:Consolas,"SFMono-Regular",monospace;font-size:.86em;padding:1px 5px;
  border-radius:2px;background:rgba(45,99,93,.08);color:var(--teal)}
#answer .cite{display:inline-block;margin:0 2px;padding:0 4px;border:1px solid rgba(181,64,44,.36);
  border-radius:2px;color:var(--cinnabar);font-family:Georgia,serif;font-size:10px;line-height:1.45;
  vertical-align:2px}
.loading{position:relative;padding:14px 0 18px;font-family:var(--sans);font-size:11px;
  letter-spacing:.14em;color:var(--muted)}
.loading::after{content:"";position:absolute;left:0;bottom:4px;height:1px;width:100%;
  background:linear-gradient(90deg,transparent,var(--cinnabar),transparent);
  animation:sweep 1.5s ease-in-out infinite}
@keyframes sweep{0%{transform:scaleX(.1);transform-origin:left}50%{transform:scaleX(1);
  transform-origin:left}51%{transform-origin:right}100%{transform:scaleX(.1);transform-origin:right}
  }
.errbox{padding:14px 16px;border:1px solid rgba(181,64,44,.32);background:rgba(181,64,44,.06);
  color:#8f2c1c;font-family:var(--sans);font-size:13px;line-height:1.7}

.sources .cap{display:flex;justify-content:space-between;align-items:baseline;color:var(--muted);
  border-bottom:1px solid var(--ink);padding-bottom:8px;margin-bottom:2px}
.sources .cap em{font-style:normal;font-family:Georgia,serif;font-size:10px;letter-spacing:.06em;
  color:var(--cinnabar)}
.hit{display:grid;grid-template-columns:22px minmax(0,1fr);gap:9px;padding:13px 0;
  border-bottom:1px solid var(--line);cursor:pointer}
.hit .num{font-family:Georgia,serif;font-size:11px;color:var(--cinnabar);padding-top:2px}
.hit .src{font-family:var(--sans);font-size:11px;line-height:1.55;color:var(--ink);
  margin-bottom:5px;word-break:break-word}
.hit .kb{display:inline-block;margin-left:5px;padding:0 5px;border:1px solid rgba(45,99,93,.35);
  border-radius:2px;color:var(--teal);font-size:9px;letter-spacing:.08em;vertical-align:1px}
.hit .txt{font-size:12.5px;line-height:1.78;color:#515a53;white-space:pre-wrap;display:-webkit-box;
  -webkit-line-clamp:4;-webkit-box-orient:vertical;overflow:hidden}
.hit .txt strong{color:#1b211e}
.hit .txt code{font-family:Consolas,"SFMono-Regular",monospace;font-size:.9em;padding:0 3px;
  border-radius:2px;background:rgba(45,99,93,.07);color:var(--teal)}
.hit.open .txt{display:block}
.hit:hover .src{color:var(--cinnabar)}
.muted{font-family:var(--sans);font-size:12px;color:var(--muted);line-height:1.8}

footer{position:relative;z-index:1;display:flex;justify-content:space-between;gap:16px;
  margin-top:26px;padding-top:14px;border-top:1px solid var(--line);font-family:var(--sans);
  font-size:10px;letter-spacing:.16em;color:rgba(27,33,30,.46)}

@media(max-width:960px){
  .page{grid-template-columns:1fr}
  .rail{padding:26px 24px 22px}
  .verse,.rail::after{display:none}
  .examples{margin-top:20px;display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:0 18px}
  .examples .cap{grid-column:1/-1}
  .meta{margin-top:18px;padding-top:12px}
  .status{margin-top:10px}
  .main{padding:26px 24px 20px}
  .result{grid-template-columns:1fr;gap:26px}
  .ripple{width:220px;height:220px;right:0}
  .quote{font-size:28px;letter-spacing:3px}
  textarea{font-size:21px}
}
</style>
</head>
<body>
<div class="page">
<aside class="rail">
  <div class="brand">
    <div class="seal">活<br>水</div>
    <div>
      <h1>问渠</h1>
      <div class="brand-sub">WENQU · LOCAL KNOWLEDGE</div>
    </div>
  </div>
  <p class="verse">问渠那得清如许<br>为有源头活水来<small>朱熹《观书有感》</small></p>
  <div class="examples">
    <div class="cap">可以这样问</div>
    <button class="ex"><i>01</i><span>这些示例讲了什么？</span></button>
    <button class="ex"><i>02</i><span>5G NR 的帧结构灵活在哪里？</span></button>
    <button class="ex"><i>03</i><span>循环前缀是用来解决什么问题的？</span></button>
  </div>
  <div class="meta">
    <div class="meta-row"><span>原文层</span><b id="m-total">—</b></div>
    <div class="meta-row"><span>知识层</span><b id="m-kb">—</b></div>
    <div class="meta-row"><span>本地模型</span><b id="m-model">—</b></div>
  </div>
  <div class="status"><span class="dot" id="dot"></span><span id="status">正在连接…</span></div>
</aside>
<main class="main">
  <svg class="flow" viewBox="0 0 900 1100" preserveAspectRatio="xMaxYMid slice"
       fill="none" aria-hidden="true">
    <g stroke="currentColor" stroke-width="1.1">
      <path d="M900 90C760 160 840 280 690 350S560 500 720 590 860 760 680 870 600 1000 700 1100"/>
      <path d="M900 190C780 240 830 340 710 410S600 550 740 640 840 790 700 890 660 1000 740 1100"/>
      <path d="M900 300C800 340 820 430 740 480S650 600 760 690 820 820 720 910"/>
      <path d="M900 420C820 460 810 520 770 560"/>
    </g>
  </svg>
  <div class="topline">
    <span>个人知识库 · 检索增强问答</span><span>LOCAL · PRIVATE · TRACEABLE</span>
  </div>
  <div class="ask">
    <div class="ask-label">发问</div>
    <textarea id="q" rows="2" placeholder="输入问题，例如：那个 bug 的根因是什么？"></textarea>
    <div class="ask-bar">
      <span class="hint">Ctrl + Enter 发送</span>
      <button class="send" id="go">发问 <span class="arr">↗</span></button>
    </div>
  </div>
  <div class="stage">
    <div class="empty" id="empty">
      <svg class="ripple" viewBox="0 0 360 360" aria-hidden="true">
        <circle cx="180" cy="180" r="34"/>
        <circle cx="180" cy="180" r="68"/>
        <circle cx="180" cy="180" r="104"/>
        <circle cx="180" cy="180" r="142"/>
      </svg>
      <p class="quote">问渠那得清如许<br>为有源头活水来</p>
      <p class="sub">从笔记里找答案 · 每句结论都有出处</p>
    </div>
    <div class="result" id="result">
      <div class="qa">
        <div class="q-echo"><span class="q-mark">问</span><p id="q-echo"></p></div>
        <div id="answer"></div>
      </div>
      <aside class="sources">
        <div class="cap"><span>出处</span><em id="hit-count"></em></div>
        <div id="hits"></div>
      </aside>
    </div>
  </div>
  <footer><span>问渠 · 本地运行</span><span>数据不出本机 · 检索增强问答</span></footer>
</main>
</div>
<script>
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g,
  c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = s => esc(s)
  .replace(/`([^`]+)`/g, '<code>$1</code>')
  .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
  .replace(/\[(\d+)\]/g, '<sup class="cite">$1</sup>')
  .replace(/^\s*\*\s+/gm, '· ');

fetch('/api/status').then(r => r.json()).then(s => {
  if (s.ready) {
    $('m-total').textContent = s.total + ' 块';
    $('m-kb').textContent = s.kb_total + ' 条';
    $('m-model').textContent = s.model;
    $('status').textContent = '本地就绪';
  } else {
    $('status').textContent = s.error || '后端未就绪';
    $('dot').classList.add('err');
  }
}).catch(e => { $('status').textContent = '状态读取失败'; $('dot').classList.add('err'); });

const q = $('q');
q.addEventListener('input', () => {
  q.style.height = 'auto';
  q.style.height = Math.max(82, q.scrollHeight) + 'px';
});
q.addEventListener('keydown', e => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) ask(); });
$('go').onclick = ask;
document.querySelectorAll('.ex').forEach(b => b.onclick = () => {
  q.value = b.querySelector('span').textContent;
  ask();
});

async function ask() {
  const text = q.value.trim();
  if (!text) return;
  q.value = '';
  q.style.height = '';
  $('go').disabled = true;
  $('go').textContent = '检索中…';
  $('empty').classList.add('hide');
  $('result').classList.add('show');
  $('q-echo').textContent = text;
  $('answer').innerHTML = '<div class="loading">正在检索并生成回答…</div>';
  $('hits').innerHTML = '<div class="loading">正在检索…</div>';
  $('hit-count').textContent = '';
  try {
    const r = await fetch('/api/ask', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({question: text, k: 5})
    });
    const d = await r.json();
    if (d.error) {
      $('answer').innerHTML = '<div class="errbox">' + esc(d.error) + '</div>';
      $('hits').innerHTML = '';
      return;
    }
    $('answer').innerHTML = fmt(d.answer || '（无回答）');
    $('hit-count').textContent = String(d.hits.length).padStart(2, '0');
    $('hits').innerHTML = d.hits.length
      ? d.hits.map((h, i) => `<div class="hit"><span class="num">${String(i + 1).padStart(2, '0')}</span>
          <div><div class="src">${esc(h.label)}${h.is_kb ? '<span class="kb">知识层</span>' : ''}</div>
          <div class="txt">${fmt(h.text)}</div></div></div>`).join('')
      : '<div class="muted">未检索到相关材料。</div>';
    document.querySelectorAll('.hit').forEach(el => el.onclick = () => el.classList.toggle('open'));
  } catch (e) {
    $('answer').innerHTML = '<div class="errbox">请求失败：' + esc(String(e)) + '</div>';
  } finally {
    $('go').disabled = false;
    $('go').innerHTML = '发问 <span class="arr">↗</span>';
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
            self._send(200, json.dumps(data, ensure_ascii=False).encode(),
                       "application/json; charset=utf-8")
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
