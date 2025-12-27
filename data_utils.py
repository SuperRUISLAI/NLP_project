# -*- coding: utf-8 -*-
"""
数据读取、清洗、分词、词表构建、Dataset/Collate
- 支持字段 zh/en 或 src/tgt
- 中文：优先 jieba，没装则退化为字级
- 英文：正则分词（不依赖 nltk）
"""

import json
import re
from collections import Counter
from dataclasses import dataclass
from typing import List, Dict, Tuple

import torch
from torch.utils.data import Dataset

_illegal_re = re.compile(r"[\u0000-\u001f]")  # 控制字符

def clean_text(s: str) -> str:
    """去控制字符、首尾空格、压缩多空格"""
    s = _illegal_re.sub("", s)
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s

def tokenize_zh(s: str) -> List[str]:
    """中文分词：jieba 优先；失败则逐字切分"""
    s = clean_text(s)
    try:
        import jieba
        return [t for t in jieba.lcut(s) if t.strip()]
    except Exception:
        return [ch for ch in s if ch.strip()]

_word_re = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+|[^\w\s]")

def tokenize_en(s: str) -> List[str]:
    """英文分词：单词/数字/标点拆分"""
    s = clean_text(s).lower()
    return _word_re.findall(s)

SPECIAL_TOKENS = {
    "pad": "<pad>",
    "unk": "<unk>",
    "bos": "<bos>",
    "eos": "<eos>",
}

@dataclass
class Vocab:
    stoi: Dict[str, int]
    itos: List[str]

    @property
    def pad_id(self): return self.stoi[SPECIAL_TOKENS["pad"]]
    @property
    def unk_id(self): return self.stoi[SPECIAL_TOKENS["unk"]]
    @property
    def bos_id(self): return self.stoi[SPECIAL_TOKENS["bos"]]
    @property
    def eos_id(self): return self.stoi[SPECIAL_TOKENS["eos"]]

    def encode(self, tokens: List[str]) -> List[int]:
        return [self.stoi.get(t, self.unk_id) for t in tokens]

    def decode(self, ids, stop_at_eos: bool = True) -> List[str]:
        """支持 ids 是 list[int] 或 torch.Tensor"""
        out = []
        for i in ids:
            idx = int(i)
            tok = self.itos[idx]
            if stop_at_eos and tok == SPECIAL_TOKENS["eos"]:
                break
            out.append(tok)
        return out

def build_vocab(token_seqs: List[List[str]], min_freq: int = 2, max_size: int = 50000) -> Vocab:
    """
    构建词表
    - min_freq: 过滤低频词
    - max_size: 限制词表大小
    """
    counter = Counter()
    for seq in token_seqs:
        counter.update(seq)

    itos = [SPECIAL_TOKENS["pad"], SPECIAL_TOKENS["unk"], SPECIAL_TOKENS["bos"], SPECIAL_TOKENS["eos"]]
    for token, freq in counter.most_common():
        if freq < min_freq:
            continue
        if token in itos:
            continue
        itos.append(token)
        if len(itos) >= max_size:
            break

    stoi = {tok: i for i, tok in enumerate(itos)}
    return Vocab(stoi=stoi, itos=itos)

def read_jsonl(path: str) -> List[Dict]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data

def _get_fields(ex: Dict) -> Tuple[str, str]:
    """兼容字段：zh/en 或 src/tgt"""
    zh = ex.get("zh", ex.get("src"))
    en = ex.get("en", ex.get("tgt"))
    if zh is None or en is None:
        raise KeyError(f"样本字段不包含 zh/en 或 src/tgt：{ex.keys()}")
    return zh, en

class ZhEnDataset(Dataset):
    """输出 (src_ids, tgt_ids)，均含 <bos>/<eos>"""
    def __init__(self, jsonl_path: str, src_vocab: Vocab, tgt_vocab: Vocab, max_len: int = 100):
        self.samples = read_jsonl(jsonl_path)
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        ex = self.samples[idx]
        zh_text, en_text = _get_fields(ex)

        zh = tokenize_zh(zh_text)[: self.max_len]
        en = tokenize_en(en_text)[: self.max_len]

        src_ids = [self.src_vocab.bos_id] + self.src_vocab.encode(zh) + [self.src_vocab.eos_id]
        tgt_ids = [self.tgt_vocab.bos_id] + self.tgt_vocab.encode(en) + [self.tgt_vocab.eos_id]

        return torch.tensor(src_ids, dtype=torch.long), torch.tensor(tgt_ids, dtype=torch.long)

def collate_fn(batch: List[Tuple[torch.Tensor, torch.Tensor]], pad_id_src: int, pad_id_tgt: int):
    """padding -> (src_pad, src_lens, tgt_pad, tgt_lens)"""
    srcs, tgts = zip(*batch)
    src_lens = torch.tensor([len(x) for x in srcs], dtype=torch.long)
    tgt_lens = torch.tensor([len(x) for x in tgts], dtype=torch.long)

    max_s = int(src_lens.max().item())
    max_t = int(tgt_lens.max().item())

    src_pad = torch.full((len(batch), max_s), pad_id_src, dtype=torch.long)
    tgt_pad = torch.full((len(batch), max_t), pad_id_tgt, dtype=torch.long)

    for i, (s, t) in enumerate(zip(srcs, tgts)):
        src_pad[i, : len(s)] = s
        tgt_pad[i, : len(t)] = t

    return src_pad, src_lens, tgt_pad, tgt_lens
