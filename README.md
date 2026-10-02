# rag-notes

基于 RAG(检索增强生成)的私人笔记本地问答系统——把个人 Markdown 笔记变成「先翻资料、再作答」的开卷问答助手。

## 特性

- **全本地架构**:Ollama 推理 + 本地 embedding + Chroma 向量库,笔记数据不出本机
- **双层知识库**:知识层(条目,一问即知)+ 原文层(原文切块,溯源/复盘);知识与日期解耦
- **中文优先**:生成 `qwen3.5:4b`(备选 `qwen3.5:2b`),检索 `qwen3-embedding:0.6b`
- **引用溯源**:答案附带笔记出处,可回查原文
- **可成长**:增量入库,新笔记直接追加,不必全量重建

## 架构

```
离线建库(双层)
  原文层  Markdown → 清洗切块 → embedding(qwen3-embedding:0.6b)→ Chroma[source_chunks]
  知识层  原文 → LLM 抽候选 → 人工审核 → 知识条目 → embedding → Chroma[kb_entries]

在线问答
  问题 → 检索知识层 top-k → 标签 / 一跳图扩展 → 拼 prompt → qwen3.5:4b → 答案 + 溯源原文
```

## 快速开始(第一期施工中)

```bash
# 环境:conda env ai_env + Ollama 已装
pip install -r requirements.txt
ollama pull qwen3-embedding:0.6b   # 检索端
ollama pull qwen3.5:4b             # 生成端(显存紧张可退 qwen3.5:2b)
```

**增量入库** —— 新增笔记不必重算全库(实测:1000+ 块时,新增一篇从约 55s 降到约 2s):

```bash
# 首次/全量
python src/index.py <语料目录> data/chroma --project <项目名>

# 增量:只对库里没有的块算 embedding,未变的直接跳过
python src/index.py <新增的那篇.md> data/chroma --project <项目名> --incremental

# 源文件删了或改写了:清掉孤儿块(只在传全量语料时用)
python src/index.py <语料目录> data/chroma --project <项目名> --incremental --prune
```

依赖说明见 `requirements.txt`;使用文档见 `docs/`(**建设中**,随第一期收尾补齐)。

## 模型选型速览

| 位置 | 模型 | 体积 | 备注 |
|---|---|---|---|
| 生成 | `qwen3.5:4b` | 2.7GB(实测,2026-10-02) | **主推**(`src/llm.py` 默认);备选 `qwen3.5:2b`,抽取准确率明显更低 |
| 检索 | `qwen3-embedding:0.6b` | 0.6GB | 1024 维;query 侧需自拼 instruction 前缀 |

**模型许可与代码许可相互独立**:本项目代码采用 MIT;`qwen3.5` 为 Apache-2.0;`qwen3-embedding` 为通义商用许可(非 Apache/MIT),商用前请自行确认条款。

## 隐私约定

真笔记仅在本机检索与推理;不接云端 API、不进任何 git 仓库与交付物。
