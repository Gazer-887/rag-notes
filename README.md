# rag-notes

基于 RAG(检索增强生成)的私人笔记本地问答系统——把个人 Markdown 笔记变成「先翻资料、再作答」的开卷问答助手。

## 特性

- **全本地架构**:Ollama 推理 + 本地 embedding + Chroma 向量库,笔记数据不出本机
- **中文优先**:生成 MiniCPM5-2B,检索 bge-m3(中文第一梯队);备选模型见下
- **引用溯源**:答案附带笔记出处,可回查原文
- **学习导向**:从裸写最小闭环起步,逐步叠加工程件(混合检索 / 重排 / 评估)

## 架构

```
离线建库:Markdown → 清洗切块 → embedding(bge-m3)→ Chroma
在线问答:问题 → embedding → 检索 top-k → 拼 prompt → MiniCPM5-2B → 答案 + 出处
```

## 快速开始(第一期施工中)

```bash
# 环境:conda env ai_env + Ollama 已装
pip install -r requirements.txt
ollama list   # 盘点本地模型(生成 MiniCPM5-2B / 对照组待确认)
```

依赖与选型说明见 `requirements.txt` 与 `docs/`。

## 模型选型速览(2026-09 定案)

| 位置 | 模型 | 体积 | 备注 |
|---|---|---|---|
| 生成(主推) | MiniCPM5-2B(Q4_K_M) | 1.56GB | 第三方榜 4B 以下开源第一;64K ctx 实测稳定 |
| 生成(对照) | qwen3.5:4b | 3.4GB | 评估期 A/B |
| 生成(陪练) | Spark X2.5-4B | ~2.5GB | 讯飞词元星火,百万窗口(本项目用不上) |
| 检索 | bge-m3 | 1.2GB | 定死;换 embedding = 重建索引 |

## 隐私约定

真笔记仅在本机检索与推理;不接云端 API、不进任何交付物。开发与演示一律使用合成测试语料。
