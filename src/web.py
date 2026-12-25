"""问渠图形前台 —— 平板二次元漫画风，标准库零新依赖。

用法：
    python src/web.py                 # 打开 http://127.0.0.1:8765
    python src/web.py --port 9000 --persist data/chroma-example

后端复用 cli.py 同一套：Chroma 双层库 + Ollama 嵌入/生成 + BM25 混合检索。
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
    except BaseException as e:  # ensure_service 会 SystemExit；页面要能打开并说明原因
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
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>问渠 · 翻自己的笔记</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f4f4f2;color:#111;
 font-family:"Comic Sans MS","Segoe Print","KaiTi","STKaiti",cursive,sans-serif;
 background-image:repeating-linear-gradient(45deg,transparent 0 14px,rgba(0,0,0,.035) 14px 15px)}
.wrap{max-width:1180px;margin:18px auto;padding:0 14px 28px}
.panel{position:relative;background:#fff;border:3px solid #111;
 border-radius:255px 15px 225px 15px/15px 225px 15px 255px;
 padding:22px 26px;margin:14px 0;box-shadow:5px 6px 0 #111}
.rivet{position:absolute;width:13px;height:13px;border:3px solid #111;border-radius:50%;background:#fff}
.r1{top:10px;left:12px}.r2{top:10px;right:12px}.r3{bottom:10px;left:12px}.r4{bottom:10px;right:12px}
.grid{display:grid;grid-template-columns:340px 1fr;gap:18px;align-items:start}
@media(max-width:820px){.grid{grid-template-columns:1fr}}
h1{font-size:64px;margin:2px 0 0;letter-spacing:6px;transform:rotate(-1.2deg)}
.sub{font-size:17px;margin:4px 0 10px;transform:rotate(-.5deg)}
.stamp{position:absolute;top:18px;right:34px;width:52px;height:52px;border:3px solid #c0271b;
 border-radius:50%;color:#c0271b;font-size:26px;display:flex;align-items:center;justify-content:center;
 transform:rotate(9deg);background:#fff}
.hatch{height:14px;border:3px solid #111;border-radius:12px 3px 12px 3px;
 background:repeating-linear-gradient(-45deg,#111 0 2px,#fff 2px 8px)}
.tag{display:inline-block;border:2.5px solid #111;background:#fff;padding:2px 12px;margin:3px 4px 3px 0;
 border-radius:125px 8px 115px 8px/8px 115px 8px 125px;font-size:15px;transform:rotate(-.6deg)}
button.tag{cursor:pointer;font-family:inherit}
button.tag:hover{background:#111;color:#fff}
textarea{width:100%;min-height:104px;border:3px solid #111;background:#fff;color:#111;
 border-radius:18px 4px 20px 4px/4px 20px 4px 18px;padding:12px;font-size:18px;font-family:inherit;resize:vertical}
.send{margin-top:12px;background:#111;color:#fff;border:3px solid #111;font-family:inherit;
 font-size:21px;padding:9px 34px;cursor:pointer;letter-spacing:4px;
 border-radius:225px 14px 255px 14px/14px 255px 14px 225px;box-shadow:4px 4px 0 #888}
.send:active{transform:translate(3px,3px);box-shadow:1px 1px 0 #888}
.send:disabled{opacity:.45}
.label{font-size:20px;margin:0 0 10px;transform:rotate(-.7deg)}
.label b{border-bottom:4px solid #111;padding-bottom:1px}
#answer{white-space:pre-wrap;font-size:18px;line-height:1.85;min-height:180px}
.hit{border:2.5px solid #111;border-radius:16px 4px 18px 4px/4px 18px 4px 16px;
 padding:12px 14px 12px 52px;margin:12px 0;position:relative;background:#fff}
.num{position:absolute;left:12px;top:12px;width:28px;height:28px;border:3px solid #111;border-radius:50%;
 display:flex;align-items:center;justify-content:center;font-size:15px;background:#fff}
.hit .src{font-size:14px;border-bottom:2px dashed #111;padding-bottom:5px;margin-bottom:7px}
.hit .txt{white-space:pre-wrap;font-size:15px;line-height:1.7;color:#222}
.err{border:3px dashed #111;padding:14px;font-size:16px;background:repeating-linear-gradient(-45deg,#fff 0 10px,#eee 10px 20px)}
.loading{font-size:26px;letter-spacing:3px;transform:rotate(-1deg)}
.small{font-size:14px;color:#333}
.slash{font-weight:bold;letter-spacing:2px}
</style></head><body><div class="wrap">

<div class="panel"><span class="rivet r1"></span><span class="rivet r2"></span><span class="rivet r3"></span><span class="rivet r4"></span>
<div class="stamp">问</div>
<h1>问渠</h1>
<p class="sub">先翻资料，再作答 —— 全本地，笔记不出本机。</p>
<div class="hatch"></div>
<p id="status" class="small">正在翻库…</p>
</div>

<div class="grid">
<div>
<div class="panel"><span class="rivet r1"></span><span class="rivet r2"></span><span class="rivet r3"></span><span class="rivet r4"></span>
<p class="label"><b>提问格</b> <span class="slash">///</span></p>
<textarea id="q" placeholder="问自己的笔记，比如：那个 bug 的根因是什么？"></textarea>
<button class="send" id="go">翻 一 翻</button>
<p class="small">示例小纸条：</p>
<button class="tag ex">这些示例讲了什么？</button>
<button class="tag ex">为什么不能事后补偿？</button>
<button class="tag ex">材料里写了哪些模型选型？</button>
</div>
<div class="panel"><span class="rivet r1"></span><span class="rivet r4"></span>
<p class="label"><b>小抄</b></p>
<p class="small">答案每个结论带 [n]，编号对右下格材料。<br>材料里没有，它会明说没有，不糊弄。</p>
</div>
</div>

<div>
<div class="panel"><span class="rivet r1"></span><span class="rivet r2"></span><span class="rivet r3"></span><span class="rivet r4"></span>
<p class="label"><b>回答格</b> <span class="slash">///</span></p>
<div id="answer">（还没问。左边写一句，点「翻一翻」。）</div>
</div>
<div class="panel"><span class="rivet r1"></span><span class="rivet r2"></span><span class="rivet r3"></span><span class="rivet r4"></span>
<p class="label"><b>材料出处格</b> <span class="slash">///</span></p>
<div id="hits"><p class="small">检索到的原文块会出现在这里，先看它凭什么答。</p></div>
</div>
</div>
</div>
<p class="small" style="text-align:center">问渠 · rag-notes —— 黑白线稿，粗描边，无渐变。</p>
</div>
<script>
const $=id=>document.getElementById(id);
fetch('/api/status').then(r=>r.json()).then(s=>{
  $('status').textContent=s.ready?`原文层 ${s.total} 块 · 知识层 ${s.kb_total} 条 · 模型 ${s.model}`:'⚠ '+s.error;
}).catch(e=>{$('status').textContent='⚠ 状态读取失败：'+e});
document.querySelectorAll('.ex').forEach(b=>b.onclick=()=>{$('q').value=b.textContent;ask()});
$('go').onclick=ask;
$('q').addEventListener('keydown',e=>{if(e.key==='Enter'&&(e.ctrlKey||e.metaKey))ask()});
async function ask(){
  const q=$('q').value.trim(); if(!q)return;
  $('go').disabled=true;
  $('answer').innerHTML='<span class="loading">翻翻翻… 沙沙沙…</span>';
  $('hits').innerHTML='<p class="small">正在检索材料…</p>';
  try{
    const r=await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({question:q,k:5})});
    const d=await r.json();
    if(d.error){$('answer').innerHTML='<div class="err">⚠ '+esc(d.error)+'</div>';$('hits').innerHTML='';return}
    $('answer').textContent=d.answer||'（空回答）';
    $('hits').innerHTML=d.hits.length?d.hits.map((h,i)=>
      `<div class="hit"><span class="num">${i+1}</span><div class="src">${esc(h.label)}${h.is_kb?' · 知识层':''}</div><div class="txt">${esc(h.text)}</div></div>`).join('')
      :'<p class="small">没检索到材料。</p>';
  }catch(e){$('answer').innerHTML='<div class="err">⚠ 请求失败：'+esc(String(e))+'</div>'}
  finally{$('go').disabled=false}
}
function esc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # 安静点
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
