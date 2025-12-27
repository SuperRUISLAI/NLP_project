# -*- coding: utf-8 -*-
"""
inference.py
====================================
一键推理（翻译）脚本：中文 -> 英文

【你作业要求的 one-click inference 脚本】
- 可以直接给助教运行：python inference.py --ckpt xxx.pt --text "你好"

本脚本支持两种 checkpoint（很重要）：
1) best checkpoint（强烈推荐）：
   runs/best_rnn.pt 或 runs/best_transformer.pt
   里面包含：
   {
     "family": "RNN"/"Transformer",
     "config": cfg,
     "model": best_state_dict,
     "src_vocab": src_vocab,
     "tgt_vocab": tgt_vocab
   }

2) run checkpoint（你截图那一堆 runs/checkpoints/*.pt）：
   这是每个组合断点文件，常见结构：
   {
     "epoch": ep,
     "model_state": ...,
     "opt_state": ...,
     "best_bleu": ...,
     "best_state": ...,
     "config": cfg
   }
   注意：它一般不包含 vocab，所以推理时需要“重建 vocab”。
   本脚本会：
   - 默认用 train_100k.jsonl 重建 vocab（与你训练一致）
   - 并缓存到 runs/vocabs.pt，避免每次都重建

【解码方式】
- greedy：每步选最大概率 token
- beam：保留 topK 候选（RNN / Transformer 都支持）

使用示例：
1) 单句翻译（自动找 best ckpt）
   python inference.py --text "今天天气很好。"

2) 指定 best ckpt
   python inference.py --ckpt runs/best_transformer.pt --text "我喜欢自然语言处理。"

3) 指定 run checkpoint（你截图的那种）
   python inference.py --ckpt runs/checkpoints/TR_absolute_LayerNorm_Small_bs32_lr0.0003.pt --text "你好"

4) 批量（每行一句中文）
   python inference.py --ckpt runs/best_rnn.pt --input zh.txt --output pred.txt

5) 批量 jsonl（每行一个 json，字段 zh 或 src）
   python inference.py --ckpt runs/best_transformer.pt --jsonl test.jsonl --jsonl_key zh --output pred.txt

6) 使用 beam search
   python inference.py --text "你好" --decode beam --beam_size 5
"""

import os
import json
import argparse
from typing import List, Tuple, Optional

import torch

# =========================
# 你项目里的模块（已存在）
# =========================
from data_utils import (
    tokenize_zh, tokenize_en,  # 你预处理用的分词函数
    read_jsonl, build_vocab,    # 用于重建 vocab（run ckpt 需要）
)
from models import EncoderRNN, DecoderRNN, Attention, Seq2SeqRNN, TransformerNMT


# ============================================================
# 0) 让脚本从任何目录运行都能找到 runs/ 和数据
# ============================================================
ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)


# ============================================================
# 1) 自动挑选一个默认 checkpoint
# ============================================================
def pick_default_ckpt() -> str:
    """
    优先使用 best_transformer / best_rnn。
    如果都没有，就从 runs/checkpoints 里随便挑一个（按名字排序取第一个）。
    """
    cand = ["runs/best_transformer.pt", "runs/best_rnn.pt"]
    for p in cand:
        if os.path.exists(p):
            return p

    ckpt_dir = "runs/checkpoints"
    if os.path.isdir(ckpt_dir):
        pts = [os.path.join(ckpt_dir, f) for f in os.listdir(ckpt_dir) if f.endswith(".pt")]
        pts.sort()
        if pts:
            return pts[0]

    raise FileNotFoundError("找不到任何 ckpt，请用 --ckpt 指定，或确认 runs/ 下存在 pt 文件。")


# ============================================================
# 2) 安全加载 ckpt（解决 PyTorch 2.6+ weights_only 默认 True 的问题）
# ============================================================
def load_ckpt(path: str, device: torch.device) -> dict:
    """
    PyTorch 2.6+ 默认 torch.load(weights_only=True) 会限制反序列化，
    而你的 ckpt 可能包含自定义类（Vocab），会报错。

    这里明确 weights_only=False。
    ⚠️ 前提：ckpt 是你自己训练产生的可信文件。
    """
    return torch.load(path, map_location=device, weights_only=False)


# ============================================================
# 3) 重建 vocab（run ckpt 需要）
# ============================================================
def build_or_load_vocabs(
    train_path: str = "train_100k.jsonl",
    min_freq: int = 2,
    max_size: int = 40000,
    cache_path: str = "runs/vocabs.pt",
):
    """
    如果 run checkpoint 没有保存 src_vocab/tgt_vocab，就必须重建。
    为了避免每次都重建（会慢），我们缓存到 runs/vocabs.pt。
    """
    os.makedirs("runs", exist_ok=True)

    if os.path.exists(cache_path):
        try:
            pack = torch.load(cache_path, map_location="cpu", weights_only=False)
            if "src_vocab" in pack and "tgt_vocab" in pack:
                return pack["src_vocab"], pack["tgt_vocab"]
        except Exception:
            pass  # 缓存坏了就重新建

    # ---- 重新构建 vocab：与你 run_all_experiments 一致 ----
    train = read_jsonl(train_path)
    zh_tokens, en_tokens = [], []
    for x in train:
        zh = x.get("zh", x.get("src"))
        en = x.get("en", x.get("tgt"))
        if zh is None or en is None:
            continue
        zh_tokens.append(tokenize_zh(zh))
        en_tokens.append(tokenize_en(en))

    src_vocab = build_vocab(zh_tokens, min_freq=min_freq, max_size=max_size)
    tgt_vocab = build_vocab(en_tokens, min_freq=min_freq, max_size=max_size)

    torch.save({"src_vocab": src_vocab, "tgt_vocab": tgt_vocab}, cache_path)
    return src_vocab, tgt_vocab


# ============================================================
# 4) 从 ckpt 里拿到：family / config / state_dict / vocabs
# ============================================================
def parse_ckpt_and_prepare(
    ckpt_path: str,
    device: torch.device,
    train_path_for_vocab: str = "train_100k.jsonl",
):
    """
    兼容两种 ckpt：
    - best ckpt：含 family/config/model/src_vocab/tgt_vocab
    - run ckpt：含 config/model_state/best_state 但通常不含 vocab
    """
    ckpt = load_ckpt(ckpt_path, device=device)

    # ---- 判断是不是 best ckpt ----
    is_best = ("family" in ckpt) and ("model" in ckpt) and ("src_vocab" in ckpt) and ("tgt_vocab" in ckpt)

    if is_best:
        family = ckpt["family"]
        cfg = ckpt["config"]
        state_dict = ckpt["model"]
        src_vocab = ckpt["src_vocab"]
        tgt_vocab = ckpt["tgt_vocab"]
        return family, cfg, state_dict, src_vocab, tgt_vocab

    # ---- 否则当作 run ckpt（断点文件） ----
    cfg = ckpt.get("config", {})
    # 训练时我们保存了 model_state 和 best_state，推理优先使用 best_state（更好）
    state_dict = ckpt.get("best_state", None) or ckpt.get("model_state", None)
    if state_dict is None:
        raise KeyError("run checkpoint 里没找到 best_state / model_state，无法推理。")

    # run ckpt 没有 family，就从 run_name 推断
    run_name = cfg.get("run_name", "")
    if run_name.startswith("RNN_"):
        family = "RNN"
    elif run_name.startswith("TR_"):
        family = "Transformer"
    else:
        # 实在推不出来就让用户自己检查
        raise ValueError("无法从 run_name 推断 family，请用 best ckpt 或检查 config。")

    # run ckpt 往往没有 vocab，因此我们重建（并缓存）
    src_vocab, tgt_vocab = build_or_load_vocabs(train_path=train_path_for_vocab)

    return family, cfg, state_dict, src_vocab, tgt_vocab


# ============================================================
# 5) 根据 family + cfg 搭建模型并加载权重
# ============================================================
def build_model(
    family: str,
    cfg: dict,
    src_vocab,
    tgt_vocab,
    state_dict: dict,
    device: torch.device,
):
    """
    必须用“和训练时完全一致”的结构参数来构建模型，否则 load_state_dict 会报错。
    """
    if family == "RNN":
        enc = EncoderRNN(
            len(src_vocab.itos),
            cfg.get("emb_dim", 256),
            cfg.get("hid_dim", 512),
            num_layers=2,
            rnn_type=cfg["rnn_type"],            # gru / lstm
            dropout=cfg.get("dropout", 0.2),
            pad_id=src_vocab.pad_id,
        )
        dec = DecoderRNN(
            len(tgt_vocab.itos),
            cfg.get("emb_dim", 256),
            cfg.get("hid_dim", 512),
            num_layers=2,
            rnn_type=cfg["rnn_type"],
            dropout=cfg.get("dropout", 0.2),
            pad_id=tgt_vocab.pad_id,
        )
        attn = Attention(cfg.get("hid_dim", 512), attn_type=cfg["attn_type"])  # dot/general/additive
        model = Seq2SeqRNN(enc, dec, attn, pad_id_src=src_vocab.pad_id).to(device)

    elif family == "Transformer":
        model = TransformerNMT(
            src_vocab_size=len(src_vocab.itos),
            tgt_vocab_size=len(tgt_vocab.itos),
            d_model=cfg["d_model"],
            num_heads=cfg["num_heads"],
            num_layers=cfg["num_layers"],
            d_ff=cfg.get("d_ff", 4 * cfg["d_model"]),
            dropout=cfg.get("dropout", 0.1),
            max_len=256,
            pad_id_src=src_vocab.pad_id,
            pad_id_tgt=tgt_vocab.pad_id,
            pos_type=cfg["pos_type"],
            norm_type=cfg["norm_type"],
        ).to(device)

    else:
        raise ValueError(f"未知 family：{family}")

    model.load_state_dict(state_dict)
    model.eval()
    return model


# ============================================================
# 6) 中文句子 -> src_ids/src_lens
# ============================================================
def encode_src(text_zh: str, src_vocab) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    - 用 tokenize_zh 做中文分词
    - token -> id（OOV 用 unk）
    - 加 bos/eos（如果你的 vocab 有的话）
    """
    tokens = tokenize_zh(text_zh)

    stoi = getattr(src_vocab, "stoi", None)
    if stoi is None:
        raise AttributeError("src_vocab 缺少 .stoi，请检查你的 Vocab 实现。")

    unk_id = getattr(src_vocab, "unk_id", stoi.get("<unk>", 0))
    bos_id = getattr(src_vocab, "bos_id", stoi.get("<bos>", None))
    eos_id = getattr(src_vocab, "eos_id", stoi.get("<eos>", None))

    ids = [stoi.get(tok, unk_id) for tok in tokens]

    # 与训练保持一致：有 bos/eos 就加上
    if bos_id is not None:
        ids = [bos_id] + ids
    if eos_id is not None:
        ids = ids + [eos_id]

    src_ids = torch.tensor([ids], dtype=torch.long)           # (1, L)
    src_lens = torch.tensor([len(ids)], dtype=torch.long)     # (1,)
    return src_ids, src_lens


# ============================================================
# 7) 输出 ids -> 英文字符串（基本去 pad/bos，到 eos 截断）
# ============================================================
def detok_en(tokens: List[str]) -> str:
    """
    简单英文 detokenize：
    - 先空格拼接
    - 再修一些常见标点前空格（",", ".", "!", "?" 等）
    """
    s = " ".join(tokens)
    # 常见标点：把 " ," 变成 ","
    for p in [",", ".", "!", "?", ":", ";", "%", ")", "]", "}"]:
        s = s.replace(" " + p, p)
    for p in ["(", "[", "{"]:
        s = s.replace(p + " ", p)
    s = s.replace(" n't", "n't")
    s = s.replace(" 's", "'s")
    s = s.replace(" 're", "'re")
    s = s.replace(" 'm", "'m")
    s = s.replace(" 've", "'ve")
    s = s.replace(" 'd", "'d")
    s = s.strip()
    return s


def ids_to_text(ids: List[int], tgt_vocab) -> str:
    itos = tgt_vocab.itos
    pad_id = getattr(tgt_vocab, "pad_id", None)
    bos_id = getattr(tgt_vocab, "bos_id", None)
    eos_id = getattr(tgt_vocab, "eos_id", None)

    toks = []
    for i in ids:
        if eos_id is not None and i == eos_id:
            break
        if pad_id is not None and i == pad_id:
            continue
        if bos_id is not None and i == bos_id:
            continue
        if 0 <= i < len(itos):
            toks.append(itos[i])

    return detok_en(toks)


# ============================================================
# 8) Transformer greedy / beam
# ============================================================
@torch.no_grad()
def transformer_greedy(model, src_ids, bos_id, eos_id, max_len=120):
    ys = torch.tensor([[bos_id]], dtype=torch.long, device=src_ids.device)
    for _ in range(max_len):
        logits = model(src_ids, ys)  # (1, t, V)
        nxt = int(torch.argmax(logits[:, -1, :], dim=-1).item())
        ys = torch.cat([ys, torch.tensor([[nxt]], device=src_ids.device)], dim=1)
        if nxt == eos_id:
            break
    return ys.squeeze(0).tolist()


@torch.no_grad()
def transformer_beam(model, src_ids, bos_id, eos_id, beam_size=5, max_len=120, length_penalty=0.7):
    # beam 元素：(tokens, logprob, ended)
    beams = [([bos_id], 0.0, False)]

    for _ in range(max_len):
        new_beams = []
        all_ended = True

        for tokens, score, ended in beams:
            if ended:
                new_beams.append((tokens, score, True))
                continue

            all_ended = False
            ys = torch.tensor([tokens], dtype=torch.long, device=src_ids.device)
            logits = model(src_ids, ys)
            logp = torch.log_softmax(logits[:, -1, :], dim=-1).squeeze(0)

            topk = torch.topk(logp, k=beam_size)
            for lp, idx in zip(topk.values.tolist(), topk.indices.tolist()):
                ntoks = tokens + [int(idx)]
                nscore = score + float(lp)
                nended = (int(idx) == eos_id)
                new_beams.append((ntoks, nscore, nended))

        # 长度惩罚：避免 beam 偏好很短的句子
        def norm_score(toks, sc):
            L = max(1, len(toks))
            return sc / (L ** length_penalty) if length_penalty > 0 else sc

        new_beams.sort(key=lambda x: norm_score(x[0], x[1]), reverse=True)
        beams = new_beams[:beam_size]

        if all_ended:
            break

    best = max(beams, key=lambda x: x[1])
    return best[0]


# ============================================================
# 9) RNN greedy / beam（通用但会慢一点：靠“反复 forward 得到下一步分布”）
# ============================================================
@torch.no_grad()
def rnn_next_logp(model, src_ids, src_lens, prefix_ids: List[int], eos_id: int):
    """
    给定当前已生成 prefix（包含 bos），计算“下一步 token 的 log-prob 分布”。

    做法：
    - 构造一个 tgt_in = prefix + [eos]（占位，让 forward 至少跑到最后一步）
    - teacher_forcing_ratio=0，表示不用真实 token 强制，模型按自身预测走
    - forward 返回 logits (1, T-1, V)，取最后一个时间步 logits -> log_softmax
    """
    tgt_in = torch.tensor([prefix_ids + [eos_id]], dtype=torch.long, device=src_ids.device)
    logits = model(src_ids, src_lens, tgt_in, teacher_forcing_ratio=0.0)  # (1, t, V)
    last = logits[:, -1, :].squeeze(0)  # (V,)
    logp = torch.log_softmax(last, dim=-1)
    return logp


@torch.no_grad()
def rnn_greedy(model, src_ids, src_lens, bos_id, eos_id, max_len=120):
    out = [bos_id]
    for _ in range(max_len):
        logp = rnn_next_logp(model, src_ids, src_lens, out, eos_id)
        nxt = int(torch.argmax(logp).item())
        out.append(nxt)
        if nxt == eos_id:
            break
    return out


@torch.no_grad()
def rnn_beam(model, src_ids, src_lens, bos_id, eos_id, beam_size=5, max_len=120, length_penalty=0.7):
    # beam 元素：(tokens, logprob, ended)
    beams = [([bos_id], 0.0, False)]

    for _ in range(max_len):
        new_beams = []
        all_ended = True

        for tokens, score, ended in beams:
            if ended:
                new_beams.append((tokens, score, True))
                continue

            all_ended = False
            logp = rnn_next_logp(model, src_ids, src_lens, tokens, eos_id)

            topk = torch.topk(logp, k=beam_size)
            for lp, idx in zip(topk.values.tolist(), topk.indices.tolist()):
                ntoks = tokens + [int(idx)]
                nscore = score + float(lp)
                nended = (int(idx) == eos_id)
                new_beams.append((ntoks, nscore, nended))

        def norm_score(toks, sc):
            L = max(1, len(toks))
            return sc / (L ** length_penalty) if length_penalty > 0 else sc

        new_beams.sort(key=lambda x: norm_score(x[0], x[1]), reverse=True)
        beams = new_beams[:beam_size]

        if all_ended:
            break

    best = max(beams, key=lambda x: x[1])
    return best[0]


# ============================================================
# 10) 统一翻译接口（不管 RNN 还是 Transformer）
# ============================================================
@torch.no_grad()
def translate_one(
    model,
    family: str,
    text_zh: str,
    src_vocab,
    tgt_vocab,
    device: torch.device,
    decode: str = "beam",
    beam_size: int = 5,
    max_len: int = 120,
):
    # 编码
    src_ids, src_lens = encode_src(text_zh, src_vocab)
    src_ids = src_ids.to(device)
    src_lens = src_lens.to(device)

    bos_id = getattr(tgt_vocab, "bos_id", None)
    eos_id = getattr(tgt_vocab, "eos_id", None)
    if bos_id is None or eos_id is None:
        raise ValueError("tgt_vocab 必须包含 bos_id / eos_id 才能推理。")

    # 解码
    if family == "Transformer":
        if decode == "greedy":
            out_ids = transformer_greedy(model, src_ids, bos_id, eos_id, max_len=max_len)
        else:
            out_ids = transformer_beam(model, src_ids, bos_id, eos_id, beam_size=beam_size, max_len=max_len)
    else:  # RNN
        if decode == "greedy":
            out_ids = rnn_greedy(model, src_ids, src_lens, bos_id, eos_id, max_len=max_len)
        else:
            out_ids = rnn_beam(model, src_ids, src_lens, bos_id, eos_id, beam_size=beam_size, max_len=max_len)

    return ids_to_text(out_ids, tgt_vocab)


# ============================================================
# 11) IO：读文本行 / 写文本行 / 读 jsonl
# ============================================================
def read_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [ln.rstrip("\n") for ln in f]


def write_lines(path: str, lines: List[str]):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for ln in lines:
            f.write(ln + "\n")


def read_jsonl_texts(path: str, key: str = "zh") -> List[str]:
    """
    jsonl 每行一个 json，例如：
    {"zh": "...", "en": "..."} 或 {"src": "...", "tgt": "..."}
    这里 key 默认 zh，如果没找到，就尝试 src。
    """
    texts = []
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            obj = json.loads(ln)
            t = obj.get(key, None)
            if t is None:
                # 兼容 src
                t = obj.get("src", None)
            if t is None:
                t = ""
            texts.append(t)
    return texts


# ============================================================
# 12) main：命令行入口（one-click）
# ============================================================
def main():
    parser = argparse.ArgumentParser("Zh->En Inference Script")

    parser.add_argument("--ckpt", type=str, default=None, help="checkpoint 路径（.pt）")
    parser.add_argument("--text", type=str, default=None, help="输入一条中文句子")

    # 批量模式：纯文本（每行一句中文）
    parser.add_argument("--input", type=str, default=None, help="输入文件：每行一个中文句子")
    parser.add_argument("--output", type=str, default=None, help="输出文件：每行一个翻译结果")

    # 批量模式：jsonl
    parser.add_argument("--jsonl", type=str, default=None, help="输入 jsonl 文件（每行一个 json）")
    parser.add_argument("--jsonl_key", type=str, default="zh", help="jsonl 里中文字段名，默认 zh（也会 fallback 到 src）")

    parser.add_argument("--decode", type=str, default="beam", choices=["greedy", "beam"], help="解码方式")
    parser.add_argument("--beam_size", type=int, default=5, help="beam search 的 beam size")
    parser.add_argument("--max_len", type=int, default=120, help="最大生成长度（token 数）")

    parser.add_argument("--cpu", action="store_true", help="强制使用 CPU")
    parser.add_argument("--dump_info", action="store_true", help="打印 ckpt/config 信息并退出")

    # run ckpt 重建 vocab 需要训练集路径（一般你就是 train_100k.jsonl）
    parser.add_argument("--train_path_for_vocab", type=str, default="train_100k.jsonl",
                        help="当 ckpt 不含 vocab 时，用该文件重建 vocab（并缓存 runs/vocabs.pt）")

    args = parser.parse_args()

    device = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))

    ckpt_path = args.ckpt or pick_default_ckpt()

    # 解析 ckpt，拿到 family/cfg/state_dict/vocabs
    family, cfg, state_dict, src_vocab, tgt_vocab = parse_ckpt_and_prepare(
        ckpt_path, device=device, train_path_for_vocab=args.train_path_for_vocab
    )

    # 构建模型并加载权重
    model = build_model(family, cfg, src_vocab, tgt_vocab, state_dict, device=device)

    # 打印信息（可选）
    if args.dump_info:
        info = {
            "ckpt": ckpt_path,
            "family": family,
            "run_name": cfg.get("run_name", ""),
            "device": str(device),
            "config": cfg,
        }
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return

    # -------- 单句模式 --------
    if args.text is not None:
        pred = translate_one(
            model=model,
            family=family,
            text_zh=args.text,
            src_vocab=src_vocab,
            tgt_vocab=tgt_vocab,
            device=device,
            decode=args.decode,
            beam_size=args.beam_size,
            max_len=args.max_len,
        )
        print(pred)
        return

    # -------- 批量文本模式 --------
    if args.input is not None:
        lines = read_lines(args.input)
        preds = []
        for ln in lines:
            if not ln.strip():
                preds.append("")
                continue
            preds.append(
                translate_one(
                    model, family, ln, src_vocab, tgt_vocab, device,
                    decode=args.decode, beam_size=args.beam_size, max_len=args.max_len
                )
            )

        if args.output:
            write_lines(args.output, preds)
            print(f"已保存到：{args.output}")
        else:
            for p in preds:
                print(p)
        return

    # -------- 批量 jsonl 模式 --------
    if args.jsonl is not None:
        texts = read_jsonl_texts(args.jsonl, key=args.jsonl_key)
        preds = []
        for t in texts:
            preds.append(
                translate_one(
                    model, family, t, src_vocab, tgt_vocab, device,
                    decode=args.decode, beam_size=args.beam_size, max_len=args.max_len
                )
            )

        if args.output:
            write_lines(args.output, preds)
            print(f"已保存到：{args.output}")
        else:
            for p in preds:
                print(p)
        return

    # 如果你啥都没传
    raise SystemExit("请提供 --text 或 --input 或 --jsonl")


if __name__ == "__main__":
    main()
