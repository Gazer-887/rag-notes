"""检索层：问题 → top-k 原文块 → 带溯源引用的上下文。

## 为什么引用格式这么设计

答案里每条结论都要能**一眼核对回原文** —— 这是双层架构（`decisions/005`）的
核心承诺。格式取 Obsidian 双链：直接在 vault 里点开。

    [1] 来源：[[diary-26.09.12]] › 一、今天我到底问了什么 › Q1 · 我想做个 Agent 应用

`heading_path` 首段是日期章名（`2026-09-12 · …`），与文件名重复，去掉更短。
⚠️ **不能靠 `date` 字段反推文件名**：实测 `diary-26.09.12` 含 09-12 与 09-13
两个日期，反推会把 09-13 的块指到不存在的 `diary-26.09.13`。
**指错的引用比没有引用更坏** —— 用户点进去发现没有，还以为自己记错了。
⇒ 溯源字段只能是 `source_file`。

## 双层的 graceful 降级

知识层（`kb_entries`）是**可选加速层**，还没建时本模块照常工作 —— 只检索原文层。
用 `has_collection()` 判存在，而不是让调用方处理异常。

用法：
    from index import open_collection
    from retrieve import search

    col = open_collection("data/chroma")
    hits = search(col, embedder, "为什么不能事后补偿？", k=5)
    for h in hits:
        print(h.cite(), h.text[:40])
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import chromadb

from bm25 import BM25Index

_DATE_HEAD = re.compile(r"^\d{4}-\d{2}-\d{2}")
DEFAULT_K = 5


@dataclass
class Hit:
    """一条检索命中。`score` 越大越相似（Chroma 返回的是余弦距离，已转换）。"""

    chunk_id: str
    text: str
    meta: dict
    score: float

    @property
    def source_file(self) -> str:
        return self.meta.get("source_file") or ""

    @property
    def is_kb(self) -> bool:
        """知识层条目（`doc_type == kb_entry`）。"""
        return self.meta.get("doc_type") == "kb_entry"

    @property
    def origin_file(self) -> str:
        """**原文**文件名。知识层条目在另一个 vault，条目文件名不是原文位置。"""
        return self.meta.get("src_file") or self.source_file

    @property
    def trail(self) -> str:
        """可读的章节路径（去掉与文件名重复的首段日期）。"""
        parts = [p for p in (self.meta.get("heading_path") or "").split(" > ") if p.strip()]
        if parts and _DATE_HEAD.match(parts[0]):
            parts = parts[1:]
        return " › ".join(parts) if parts else "（文首）"

    def cite(self) -> str:
        """Obsidian 双链式引用。

        知识层条目是**另一个 vault 的文件**，双链过去看不到原文 ——
        所以知识层引用给「条目名 + 原文出处」两段，让用户知道去哪核对。
        """
        if self.is_kb:
            entry = Path(self.source_file).stem if self.source_file else "未知条目"
            origin = Path(self.origin_file).stem if self.origin_file else "?"
            return f"知识条目《{entry}》→ 原文 [[{origin}]] › {self.trail}"
        stem = Path(self.source_file).stem if self.source_file else "未知来源"
        return f"[[{stem}]] › {self.trail}"

    def label(self) -> str:
        """带日期的引用行（跨日期的那篇靠日期区分同日块）。"""
        d = self.meta.get("date") or ""
        src = self.origin_file or self.source_file
        return f"[[{Path(src).stem if src else '?'}]] · {d} › {self.trail}"


def has_collection(client, name: str) -> bool:
    """知识层是否已建。未建时检索照常降级到原文层。"""
    try:
        return any(c.name == name for c in client.list_collections())
    except Exception:
        return False


def search(
    collection,
    embedder,
    query: str,
    k: int = DEFAULT_K,
    where: dict | None = None,
) -> list[Hit]:
    """单层检索：返回按相似度降序的 top-k。

    `where` 走 Chroma 原生过滤（如 `{"source_project": "example"}`）。
    ⚠️ query 侧必须用 `embed_query`（拼 instruction 前缀），不能复用 passage 侧 ——
    否则召回会明显变差，见 `embed.py` 的设计说明。
    """
    got = collection.query(
        query_embeddings=[embedder.embed_query(query)],
        n_results=k,
        where=where or None,
        include=["documents", "metadatas", "distances"],
    )
    docs = (got.get("documents") or [[]])[0]
    metas = (got.get("metadatas") or [[]])[0]
    dists = (got.get("distances") or [[]])[0]
    ids = (got.get("ids") or [[]])[0]

    out: list[Hit] = []
    for cid, doc, meta, dist in zip(ids, docs, metas, dists):
        out.append(
            Hit(
                chunk_id=cid,
                text=doc or "",
                meta=dict(meta or {}),
                score=1.0 - float(dist),      # 余弦距离 → 相似度（越大越像）
            )
        )
    return out


def find_pinned(collection, keyword: str, *, where: dict | None = None) -> list[Hit]:
    """捞「常驻材料」：heading_path 含 `keyword` 的块。

    ## 为什么需要它（2026-10-02 实测）

    `DIARY/术语词典.md` 里有几个选型已被 `decisions/002` 修订（原样答会给出
    过时事实）。修订说明写成了文件里的独立章节 —— **实测召不回来**：
    问「什么是RAG」时 top-5 全是 RAG 定义本身，相似度 0.72~0.81，
    而那张修订表只有 0.4 上下，**永远进不了 top-k**。

    ⇒ 结论：**只放在独立章节里的修订信息等于不存在** —— 它得先被检索到才起作用，
    而它存在的意义恰恰是纠正那些**被检索到**的内容。
    唯一可靠做法：把它当**常驻材料**，无条件放在材料最前。
    """
    got = collection.get(where=where or None, include=["documents", "metadatas"])
    hits: list[Hit] = []
    for cid, doc, meta in zip(got["ids"], got["documents"], got["metadatas"]):
        meta = dict(meta or {})
        if keyword in (meta.get("heading_path") or ""):
            hits.append(Hit(chunk_id=cid, text=doc or "", meta=meta, score=1.0))
    return hits


def search_fused(
    client,
    embedder,
    query: str,
    *,
    k: int = DEFAULT_K,
    k_kb: int = 6,
    kb_name: str = "kb_entries",
    where: dict | None = None,
) -> list[Hit]:
    """**融合检索**（双层唯一正确的用法）：两层候选合并后按相似度统一重排。

    ## ⚠️ 为什么不能分层拼接（2026-10-02 实测踩坑）

    最初实现是「知识层 top-3 + 原文层 top-5」**直接拼接**，知识层硬占前排。
    实测**指标断崖式下降**：

    | 配置 | 文件级 top-1 | top-3 |
    |---|---:|---:|
    | 纯原文层 | 80.0% | 96.0% |
    | 分层拼接（错） | **40.0%** | **64.0%** |

    根因：知识层条目是**原文的子集且更短**，相似度天然低于完整段落；
    分层拼接等于**强行让最弱的候选占住最好的位置**。
    ⇒ 两层只能在**同一排序空间**里竞争（融合重排），不能分层。
    """
    hits: list[Hit] = []
    if has_collection(client, kb_name):
        hits += search(client.get_collection(kb_name), embedder, query, k=k_kb, where=where)
    hits += search(client.get_collection("source_chunks"), embedder, query, k=max(k, k_kb), where=where)
    hits.sort(key=lambda h: -h.score)
    return hits[:k]


def search_two_layer(
    client,
    embedder,
    query: str,
    *,
    k_source: int = DEFAULT_K,
    k_kb: int = 3,
    kb_name: str = "kb_entries",
    where: dict | None = None,
) -> tuple[list[Hit], list[Hit]]:
    """双层检索：知识层（若有）+ 原文层。

    返回 `(kb_hits, source_hits)`。
    知识层是**加速层不是必需层** —— 未建时返回空列表，问答仍走原文层。
    """
    kb_hits: list[Hit] = []
    if has_collection(client, kb_name):
        kb = client.get_collection(kb_name)
        kb_hits = search(kb, embedder, query, k=k_kb, where=where)

    src = client.get_collection("source_chunks")
    return kb_hits, search(src, embedder, query, k=k_source, where=where)


# ---------------------------------------------------------------- 混合检索（BM25 + 向量）

class HybridRetriever:
    """**BM25 + 向量**混合检索：四路 RRF 融合，同一排序空间竞争。

    ## 为什么是 RRF 而不是分数相加

    BM25 分（0~几十）与向量相似度（0~1）**量纲不同**。直接加权相加等于让
    某一方凭数值大小碾压另一方 —— 这与 `decisions/006` §7.3 记的「分层拼接」
    是同一条纪律的翻版：**拼接（无论分层还是分路）都是负优化，只有排名融合是正解**。
    RRF 只用排名，天然无量纲：`score = Σ 1/(rrf_k + rank)`，多路命中的候选累加。

    ## 四路

    | 路 | 来源 |
    |---|---|
    | 知识层向量 / 知识层 BM25 | `kb_entries`（未建时自动少两路，graceful 降级） |
    | 原文层向量 / 原文层 BM25 | `source_chunks` |

    ## 索引缓存

    BM25 索引首次查询时构建并缓存（key = 层名 + where 过滤条件），交互模式多轮复用。
    ⚠️ 缓存不过夜 —— 增量入库后应新建 retriever（或换 key），否则新块不在 BM25 索引里。

    用法：
        r = HybridRetriever(client, embedder)
        hits = r.search("CSP 是什么", k=5)
    """

    def __init__(self, client, embedder, *, kb_name: str = "kb_entries",
                 source_name: str = "source_chunks", rrf_k: int = 60, pool: int = 20,
                 kb_bm25: bool = False, expand_related: bool = True,
                 expand_neighbors: bool = False, neighbor_window: int = 1):
        self.client = client
        self.embedder = embedder
        self.kb_name = kb_name
        self.source_name = source_name
        self.rrf_k = rrf_k          # RRF 平滑常数，60 是原论文与工业界默认值
        self.pool = pool            # 每路取前多少名进融合锅（大于最终 k，给交叉留机会）
        # ⚠️ 2026-10-13 实测（scripts/diag_bm25.py）：kb 开 BM25 是**负增量**
        # （top-3 92%→84%）—— kb 条目是 verbatim **一句话短文档**，BM25 的短文档
        # 偏置让它们轻松挤占关键词路排名。关掉后 top-3 **96%**（比纯向量基线 +4pp）。
        # ⇒ 知识层只走向量，BM25 只服务原文层。
        self.kb_bm25 = kb_bm25
        # 一跳图扩展：命中 kb 条目后，把其 related 邻居填进剩余位置。
        # related 边由 `scripts/build_related.py` 用**向量近邻**算出（零幻觉），
        # 不是 LLM 抽的（decisions/006：模型生成关联同题一致率 0%）。
        # ⚠️ 邻居只填直接命中之后的位置，绝不挤占 —— 分层拼接的教训（006 §7.3）。
        # 是否默认开，以黄金集 A/B 数据为准（diag_bm25.py 一并验）。
        self.expand_related = expand_related
        # 章节内邻块扩展（PageIndex 雷达的轻量变体，decisions/004）：
        # 原文命中块之后附上同文件 ±window 的相邻块，供生成端了解上下文。
        # ⚠️ 邻块**不参与排序、不编号、不进判分序列** —— 只影响生成端材料。
        # 默认关（实验态）；是否开、是否默认开，以 diag_neighbors.py 的 A/B 数据为准。
        self.expand_neighbors = expand_neighbors
        self.neighbor_window = neighbor_window
        self._cache: dict[tuple, tuple[BM25Index, dict[str, Hit]]] = {}
        self._kb_lut: dict[str, Hit] | None = None
        self._src_lut_by_file: dict[str, dict[int, Hit]] | None = None

    def _bm25_for(self, name: str, where: dict | None) -> tuple[BM25Index, dict[str, Hit]]:
        """按 (层, where) 缓存 BM25 索引 + id→Hit 查找表。

        BM25 索引与向量检索**用同一个 where 过滤**（`collection.get` 原生支持），
        保证两路口径一致 —— 不过滤会让 BM25 把别的项目的块也排上来。
        """
        key = (name, tuple(sorted((where or {}).items())))
        if key not in self._cache:
            got = self.client.get_collection(name).get(
                where=where or None, include=["documents", "metadatas"])
            idx = BM25Index().build(got["ids"], got["documents"])
            lut = {cid: Hit(chunk_id=cid, text=doc or "", meta=dict(m or {}), score=0.0)
                   for cid, doc, m in zip(got["ids"], got["documents"], got["metadatas"])}
            self._cache[key] = (idx, lut)
        return self._cache[key]

    def _kb_lut_map(self) -> dict[str, Hit]:
        """kb 层「条目文件名 → Hit」全量查找表（懒构建，一跳扩展专用）。

        与 `_bm25_for` 的 lut 不同：那个只覆盖 where 过滤后的子集且服务于 BM25 路；
        这个覆盖 kb 全量 —— related 邻居可能在过滤范围外，按文件名精确定位。
        """
        if self._kb_lut is None:
            lut: dict[str, Hit] = {}
            if has_collection(self.client, self.kb_name):
                got = self.client.get_collection(self.kb_name).get(
                    include=["documents", "metadatas"])
                for cid, doc, m in zip(got["ids"], got["documents"], got["metadatas"]):
                    h = Hit(chunk_id=cid, text=doc or "", meta=dict(m or {}), score=0.0)
                    if h.source_file:
                        lut[h.source_file] = h
            self._kb_lut = lut
        return self._kb_lut

    def _expand_one_hop(self, direct: list[Hit], k: int) -> list[Hit]:
        """一跳扩展：kb 直接命中的 related 邻居填进 k 之内的剩余位置。

        三条纪律：
        1. 只从**会展示的**直接命中（direct[:k]）出发 —— 不展示的条目不做无用扩展
        2. 邻居只填直接命中之后，**绝不挤占**（分层拼接教训，decisions/006 §7.3）
        3. 去重 + 指向不存在条目时跳过（related 数据可能与实际条目不同步）
        """
        out = direct[:k]
        room = k - len(out)
        if room <= 0:
            return out
        lut = self._kb_lut_map()
        seen = {h.chunk_id for h in out}
        for h in out:
            if room <= 0:
                break
            if not h.is_kb:
                continue                      # 原文块没有 related 边
            for name in (h.meta.get("related") or "").split(","):
                if room <= 0:
                    break
                name = name.strip()
                if not name:
                    continue
                # related 值规范是「条目文件名（含 .md）」；容错裸名（自动补后缀再试），
                # 防将来有人手写 frontmatter 时漏后缀 —— 真实数据由 build_related.py 生成，
                # 一律带 .md
                nb = lut.get(name) or lut.get(f"{name}.md")
                if nb is None or nb.chunk_id in seen:
                    continue
                out.append(nb)
                seen.add(nb.chunk_id)
                room -= 1
        return out

    # ------------------------------------------------------------ 章节内邻块扩展

    def _src_block_lut(self) -> dict[str, dict[int, Hit]]:
        """原文层「文件 → {chunk_index: Hit}」全量查找表（懒构建，邻块扩展专用）。

        数据形态（2026-10-13 实测）：`chunk_index` 是**文件内 0 起连续整数**
        （每个文件独立编号），所以 ±window 的数值法查邻居是安全的。
        """
        if self._src_lut_by_file is None:
            lut: dict[str, dict[int, Hit]] = {}
            got = self.client.get_collection(self.source_name).get(
                include=["documents", "metadatas"])
            for cid, doc, m in zip(got["ids"], got["documents"], got["metadatas"]):
                meta = dict(m or {})
                ci = meta.get("chunk_index")
                if ci is None:
                    continue
                lut.setdefault(meta.get("source_file") or "", {})[int(ci)] = Hit(
                    chunk_id=cid, text=doc or "", meta=meta, score=0.0)
            self._src_lut_by_file = lut
        return self._src_lut_by_file

    def _neighbors_of(self, hit: Hit) -> list[Hit]:
        """`hit` 同文件 ±window 的相邻块（带 `ctx_of` 标记）。

        - 用 `source_file` 查原文全量表：kb 条目的 source_file 是**条目名**，
          查不到即天然跳过（kb 条目暂不做邻块扩展 —— 它没有原文内的位置编号）
        - 不设跨节护栏（跨 H3/H1 也取）：日记按序叙事，相邻即上下文；
          先跑数据，噪音大再收紧
        """
        lut = self._src_block_lut().get(hit.source_file)
        ci = hit.meta.get("chunk_index")
        if not lut or ci is None:
            return []
        out: list[Hit] = []
        for d in range(1, self.neighbor_window + 1):
            for step in (-d, d):
                nb = lut.get(int(ci) + step)
                if nb is None:
                    continue
                out.append(Hit(chunk_id=nb.chunk_id, text=nb.text,
                               meta={**nb.meta, "ctx_of": hit.chunk_id}, score=0.0))
        return out

    def _expand_neighbors(self, hits: list[Hit]) -> list[Hit]:
        """章节内邻块扩展：每个主块之后附上其邻块（一跳，不递归）。

        三条纪律（与图扩展同源）：
        1. 邻块**只出现在主块之后**，绝不挤占主块序列 —— 判分/编号只看主块
        2. 全局去重：已是主块、或已被别的块带进来的邻块，只出现一次
        3. 邻块带 `ctx_of` 标记 —— qa 层据此不编号、出处明细不列它
        """
        out: list[Hit] = []
        seen = {h.chunk_id for h in hits}
        for h in hits:
            out.append(h)
            for nb in self._neighbors_of(h):
                if nb.chunk_id in seen:
                    continue
                seen.add(nb.chunk_id)
                out.append(nb)
        return out

    def search(self, query: str, *, k: int = DEFAULT_K, where: dict | None = None) -> list[Hit]:
        rrf: dict[str, float] = {}
        hits_by_id: dict[str, Hit] = {}

        layers = ([self.kb_name] if has_collection(self.client, self.kb_name) else []) + [self.source_name]
        for name in layers:
            col = self.client.get_collection(name)
            # 向量路（query 侧走 embed_query，拼 instruction 前缀 —— 见 search() 的警告）
            for rank, h in enumerate(search(col, self.embedder, query, k=self.pool, where=where), 1):
                rrf[h.chunk_id] = rrf.get(h.chunk_id, 0.0) + 1.0 / (self.rrf_k + rank)
                hits_by_id[h.chunk_id] = h
            # BM25 路（`kb_bm25=False` 时知识层不开此路 —— kb 条目是一句话短文档，
            # BM25 的短文档偏置会让它们轻松挤占排名，见 scripts/diag_bm25.py 的诊断）
            if name == self.kb_name and not self.kb_bm25:
                continue
            idx, lut = self._bm25_for(name, where)
            for rank, (cid, _s) in enumerate(idx.search(query, self.pool), 1):
                rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)
                hits_by_id.setdefault(cid, lut[cid])

        direct = [Hit(chunk_id=cid, text=hits_by_id[cid].text, meta=hits_by_id[cid].meta, score=s)
                  for cid, s in sorted(rrf.items(), key=lambda x: -x[1])]
        if not direct:
            return []
        final = self._expand_one_hop(direct, k) if self.expand_related else direct[:k]
        if self.expand_neighbors:
            final = self._expand_neighbors(final)
        return final