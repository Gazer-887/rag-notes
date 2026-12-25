"""配置解耦：杯子（代码）与饮料（语料）分离。

读取项目根目录的 wenqu.config.json（不存在则用内置默认）。
换语料只需改配置里的 corpus_dir / persist_dir / project，或把笔记放进 corpus_dir，
不用改代码。命令行参数优先级高于配置文件。

示例（复现包默认指向脱敏合成示例语料）：
{
  "corpus_dir": "resources/synth_corpus",
  "persist_dir": "data/chroma-example",
  "project": "example",
  "model": "qwen3.5:4b",
  "embed_model": "qwen3-embedding:0.6b",
  "base_url": "http://127.0.0.1:11434",
  "port": 8765
}
自用时把 corpus_dir 改成自己的 Markdown 笔记目录、persist_dir 改成 data/chroma 即可。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = Path(os.environ.get("WENQU_CONFIG", ROOT / "wenqu.config.json"))

DEFAULTS = {
    "corpus_dir": "resources/synth_corpus",
    "persist_dir": "data/chroma-example",
    "project": "example",
    "model": None,
    "embed_model": "qwen3-embedding:0.6b",
    "base_url": "http://127.0.0.1:11434",
    "port": 8765,
}


def load_config() -> dict:
    cfg = dict(DEFAULTS)
    if CONFIG_PATH.is_file():
        try:
            data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                cfg.update({k: v for k, v in data.items() if k in DEFAULTS and v is not None})
        except (OSError, json.JSONDecodeError) as e:
            print(f"⚠ 配置文件 {CONFIG_PATH} 读取失败（{e}），使用默认配置")
    return cfg
