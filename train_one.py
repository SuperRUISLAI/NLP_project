# -*- coding: utf-8 -*-
"""
train_one.py

训练一个配置（RNN 或 Transformer）并记录：
- 模型结构：params, size_mb
- 训练效率：epoch_time_s, tok_per_sec, peak_mem_mb
- 翻译性能：BLEU(greedy/beam)
- 可扩展性：按句长分桶 BLEU
- 实用权衡：推理延迟/吞吐（greedy vs beam5）

【断点续训】
- 每个 run_name 单独保存 checkpoint 到 runs/checkpoints/{run_name}.pt
- 重新运行时自动加载 checkpoint，从未完成的 epoch 接着训练

【Transformer 加速（你要求：中间评估用 full valid）】
- 不再每个 epoch 都跑 beam BLEU / 分桶 / speed
- 每隔 eval_every 个 epoch（以及最后一轮）才在 full valid 上评估
- 每隔 speed_every 个 epoch（以及最后一轮）才测速
"""

import os, csv, time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

try:
    from tqdm import tqdm
except Exception:
    def tqdm(x, **kwargs):
        return x

from data_utils import ZhEnDataset, collate_fn
from models import EncoderRNN, DecoderRNN, Attention, Seq2SeqRNN, TransformerNMT
from eval_utils import eval_bleu, eval_bleu_by_length, measure_inference_speed
from perf_utils import (
    count_nonpad_tokens, model_num_params, model_size_mb,
    reset_gpu_peak_mem, gpu_peak_mem_mb
)

# =======================
# 1) CSV 追加写入
# =======================
def _append_csv(path: str, row: dict, header: list):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new_file = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
        if new_file:
            w.writeheader()
        w.writerow(row)

# =======================
# 2) Checkpoint 工具函数
# =======================
def _ensure_dir(p: str):
    if p and (not os.path.exists(p)):
        os.makedirs(p, exist_ok=True)

def _save_run_ckpt(path: str, payload: dict):
    _ensure_dir(os.path.dirname(path))
    torch.save(payload, path)

def _load_run_ckpt(path: str, device):
    if (path is None) or (not os.path.exists(path)):
        return None
    return torch.load(path, map_location=device)

def _get_ckpt_path(cfg: dict, ckpt_dir: str):
    return os.path.join(ckpt_dir, f"{cfg['run_name']}.pt")

# =======================
# 3) RNN：保持你当前版本（不改）
# =======================
def train_eval_rnn(
    cfg, src_vocab, tgt_vocab, train_path, valid_path, device, log_csv,
    resume_path=None, ckpt_dir="runs/checkpoints"
):
    emb_dim = cfg.get("emb_dim", 256)
    hid_dim = cfg.get("hid_dim", 512)
    num_layers = 2
    dropout = cfg.get("dropout", 0.2)
    batch_size = cfg.get("batch_size", 64)
    lr = cfg.get("lr", 3e-4)
    epochs = cfg.get("epochs", 3)
    grad_clip = cfg.get("grad_clip", 1.0)

    rnn_type = cfg["rnn_type"]
    attn_type = cfg["attn_type"]
    tf_ratio  = cfg["teacher_forcing_ratio"]

    train_ds = ZhEnDataset(train_path, src_vocab, tgt_vocab, max_len=80)
    valid_ds = ZhEnDataset(valid_path, src_vocab, tgt_vocab, max_len=80)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        collate_fn=lambda b: collate_fn(b, src_vocab.pad_id, tgt_vocab.pad_id)
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=1, shuffle=False,
        collate_fn=lambda b: collate_fn(b, src_vocab.pad_id, tgt_vocab.pad_id)
    )

    enc = EncoderRNN(len(src_vocab.itos), emb_dim, hid_dim, num_layers=num_layers,
                     rnn_type=rnn_type, dropout=dropout, pad_id=src_vocab.pad_id)
    dec = DecoderRNN(len(tgt_vocab.itos), emb_dim, hid_dim, num_layers=num_layers,
                     rnn_type=rnn_type, dropout=dropout, pad_id=tgt_vocab.pad_id)
    attn = Attention(hid_dim, attn_type=attn_type)

    model = Seq2SeqRNN(enc, dec, attn, pad_id_src=src_vocab.pad_id).to(device)

    params = model_num_params(model)
    size_mb = model_size_mb(model)

    crit = nn.CrossEntropyLoss(ignore_index=tgt_vocab.pad_id)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    start_epoch = 1
    best_bleu = -1.0
    best_state = None

    if resume_path is None:
        resume_path = _get_ckpt_path(cfg, ckpt_dir)

    ckpt = _load_run_ckpt(resume_path, device=device)
    if ckpt is not None:
        try:
            model.load_state_dict(ckpt["model_state"])
            opt.load_state_dict(ckpt["opt_state"])
            start_epoch = int(ckpt["epoch"]) + 1
            best_bleu = float(ckpt.get("best_bleu", -1.0))
            best_state = ckpt.get("best_state", None)
            print(f"[RESUME] {cfg['run_name']} 从 epoch {start_epoch} 继续（已完成 epoch={ckpt['epoch']}）")
        except Exception as e:
            print(f"[WARN] {cfg['run_name']} checkpoint 加载失败，改为从头训练。原因：{e}")
            start_epoch = 1
            best_bleu = -1.0
            best_state = None

    for ep in range(start_epoch, epochs + 1):
        model.train()
        reset_gpu_peak_mem()

        t0 = time.time()
        total_loss = 0.0
        total_tokens = 0
        step_time = 0.0

        pbar = tqdm(train_loader, desc=f"[RNN {rnn_type}/{attn_type}/TF{tf_ratio}] ep{ep}", leave=False)
        for src_ids, src_lens, tgt_ids, tgt_lens in pbar:
            src_ids = src_ids.to(device)
            src_lens = src_lens.to(device)
            tgt_ids = tgt_ids.to(device)

            opt.zero_grad()
            st = time.time()

            logits = model(src_ids, src_lens, tgt_ids, teacher_forcing_ratio=tf_ratio)
            gold = tgt_ids[:, 1:]

            loss = crit(logits.reshape(-1, logits.size(-1)), gold.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()

            step_time += (time.time() - st)
            total_loss += float(loss.item())
            total_tokens += count_nonpad_tokens(gold, tgt_vocab.pad_id)

        epoch_time = time.time() - t0
        tok_s = total_tokens / max(1e-9, step_time)
        peak_mem = gpu_peak_mem_mb()
        train_loss = total_loss / max(1, len(train_loader))

        bleu_g = eval_bleu(model, valid_loader, tgt_vocab, device, "greedy")
        bleu_b = eval_bleu(model, valid_loader, tgt_vocab, device, "beam", beam_size=5)
        bins = eval_bleu_by_length(model, valid_loader, tgt_vocab, device, "beam", beam_size=5)

        g_ms, g_sps = measure_inference_speed(model, valid_loader, tgt_vocab, device, "greedy", max_sent=200)
        b_ms, b_sps = measure_inference_speed(model, valid_loader, tgt_vocab, device, "beam", beam_size=5, max_sent=200)

        row = {
            "family": "RNN",
            "run_name": cfg["run_name"],
            "epoch": ep,
            "train_loss": round(train_loss, 6),
            "epoch_time_s": round(epoch_time, 3),
            "tok_per_sec": round(tok_s, 3),
            "peak_mem_mb": round(peak_mem, 3),

            "bleu_greedy": round(bleu_g, 3),
            "bleu_beam": round(bleu_b, 3),
            "bleu_len_0_20": round(bins.get("0-20", 0.0), 3),
            "bleu_len_21_40": round(bins.get("21-40", 0.0), 3),
            "bleu_len_41_1000": round(bins.get("41-1000", 0.0), 3),

            "infer_greedy_ms": round(g_ms, 3),
            "infer_greedy_sps": round(g_sps, 3),
            "infer_beam5_ms": round(b_ms, 3),
            "infer_beam5_sps": round(b_sps, 3),

            "params": params,
            "size_mb": round(size_mb, 3),

            "rnn_type": rnn_type,
            "attn_type": attn_type,
            "teacher_forcing_ratio": tf_ratio,

            "pos_type": "",
            "norm_type": "",
            "batch_size": batch_size,
            "lr": lr,
            "d_model": "",
            "num_layers": "",
            "num_heads": "",
            "train_set": train_path,
        }
        _append_csv(log_csv, row, header=list(row.keys()))

        if bleu_b > best_bleu:
            best_bleu = bleu_b
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        ckpt_path = _get_ckpt_path(cfg, ckpt_dir)
        _save_run_ckpt(ckpt_path, {
            "epoch": ep,
            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "opt_state": opt.state_dict(),
            "best_bleu": float(best_bleu),
            "best_state": best_state,
            "config": cfg,
        })

    return best_bleu, best_state, (params, size_mb)

# =======================
# 4) Transformer：中间评估 full valid，但降频（你要的）
# =======================
def train_eval_transformer(
    cfg, src_vocab, tgt_vocab, train_path, valid_path, device, log_csv,
    resume_path=None, ckpt_dir="runs/checkpoints"
):
    batch_size = cfg["batch_size"]
    lr = cfg["lr"]
    d_model = cfg["d_model"]
    num_layers = cfg["num_layers"]
    num_heads = cfg["num_heads"]
    d_ff = cfg.get("d_ff", 4 * d_model)
    dropout = cfg.get("dropout", 0.1)
    epochs = cfg.get("epochs", 3)

    pos_type = cfg["pos_type"]
    norm_type = cfg["norm_type"]

    # ✅ 降频参数（关键）
    eval_every = int(cfg.get("eval_every", 5))      # 每隔 N 个 epoch 才评估一次 full valid
    speed_every = int(cfg.get("speed_every", 10))   # 每隔 N 个 epoch 才测速
    speed_max_sent = int(cfg.get("speed_max_sent", 50))
    beam_size = int(cfg.get("beam_size", 5))

    # ✅ DataLoader 加速（可选）
    num_workers = int(cfg.get("num_workers", 2))
    pin_memory = bool(cfg.get("pin_memory", True))

    train_ds = ZhEnDataset(train_path, src_vocab, tgt_vocab, max_len=80)
    valid_ds = ZhEnDataset(valid_path, src_vocab, tgt_vocab, max_len=80)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        collate_fn=lambda b: collate_fn(b, src_vocab.pad_id, tgt_vocab.pad_id)
    )

    # ✅ full valid（你要求）
    valid_loader = DataLoader(
        valid_ds, batch_size=1, shuffle=False,
        num_workers=0,
        collate_fn=lambda b: collate_fn(b, src_vocab.pad_id, tgt_vocab.pad_id)
    )

    model = TransformerNMT(
        src_vocab_size=len(src_vocab.itos),
        tgt_vocab_size=len(tgt_vocab.itos),
        d_model=d_model, num_heads=num_heads, num_layers=num_layers, d_ff=d_ff,
        dropout=dropout, max_len=256,
        pad_id_src=src_vocab.pad_id, pad_id_tgt=tgt_vocab.pad_id,
        pos_type=pos_type, norm_type=norm_type
    ).to(device)

    params = model_num_params(model)
    size_mb = model_size_mb(model)

    crit = nn.CrossEntropyLoss(ignore_index=tgt_vocab.pad_id)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    # ===== 断点续训 =====
    start_epoch = 1
    best_bleu = -1.0
    best_state = None

    if resume_path is None:
        resume_path = _get_ckpt_path(cfg, ckpt_dir)

    ckpt = _load_run_ckpt(resume_path, device=device)
    if ckpt is not None:
        try:
            model.load_state_dict(ckpt["model_state"])
            opt.load_state_dict(ckpt["opt_state"])
            start_epoch = int(ckpt["epoch"]) + 1
            best_bleu = float(ckpt.get("best_bleu", -1.0))
            best_state = ckpt.get("best_state", None)
            print(f"[RESUME] {cfg['run_name']} 从 epoch {start_epoch} 继续（已完成 epoch={ckpt['epoch']}）")
        except Exception as e:
            print(f"[WARN] {cfg['run_name']} checkpoint 加载失败，改为从头训练。原因：{e}")
            start_epoch = 1
            best_bleu = -1.0
            best_state = None

    # ===== 正式训练 =====
    for ep in range(start_epoch, epochs + 1):
        model.train()
        reset_gpu_peak_mem()

        t0 = time.time()
        total_loss = 0.0
        total_tokens = 0
        step_time = 0.0

        pbar = tqdm(train_loader, desc=f"[TR {pos_type}/{norm_type}/d{d_model}] ep{ep}", leave=False)
        for src_ids, src_lens, tgt_ids, tgt_lens in pbar:
            src_ids = src_ids.to(device, non_blocking=True)
            tgt_ids = tgt_ids.to(device, non_blocking=True)

            opt.zero_grad()
            st = time.time()

            logits = model(src_ids, tgt_ids[:, :-1])
            gold = tgt_ids[:, 1:]
            loss = crit(logits.reshape(-1, logits.size(-1)), gold.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            step_time += (time.time() - st)
            total_loss += float(loss.item())
            total_tokens += count_nonpad_tokens(gold, tgt_vocab.pad_id)

        epoch_time = time.time() - t0
        tok_s = total_tokens / max(1e-9, step_time)
        peak_mem = gpu_peak_mem_mb()
        train_loss = total_loss / max(1, len(train_loader))

        # ✅ 只在某些 epoch 做 full valid 评估（你要 full，但不能每轮都做）
        do_eval = (ep % max(1, eval_every) == 0) or (ep == epochs)
        do_speed = do_eval and ((ep % max(1, speed_every) == 0) or (ep == epochs))

        if do_eval:
            bleu_g = eval_bleu(model, valid_loader, tgt_vocab, device, "greedy")
            bleu_b = eval_bleu(model, valid_loader, tgt_vocab, device, "beam", beam_size=beam_size)
            bins = eval_bleu_by_length(model, valid_loader, tgt_vocab, device, "beam", beam_size=beam_size)
        else:
            bleu_g, bleu_b, bins = float("nan"), float("nan"), {}

        if do_speed:
            g_ms, g_sps = measure_inference_speed(model, valid_loader, tgt_vocab, device, "greedy", max_sent=speed_max_sent)
            b_ms, b_sps = measure_inference_speed(model, valid_loader, tgt_vocab, device, "beam", beam_size=beam_size, max_sent=speed_max_sent)
        else:
            g_ms = g_sps = b_ms = b_sps = float("nan")

        row = {
            "family": "Transformer",
            "run_name": cfg["run_name"],
            "epoch": ep,
            "train_loss": round(train_loss, 6),
            "epoch_time_s": round(epoch_time, 3),
            "tok_per_sec": round(tok_s, 3),
            "peak_mem_mb": round(peak_mem, 3),

            "bleu_greedy": round(bleu_g, 3) if bleu_g == bleu_g else float("nan"),
            "bleu_beam": round(bleu_b, 3) if bleu_b == bleu_b else float("nan"),
            "bleu_len_0_20": round(bins.get("0-20", 0.0), 3) if do_eval else float("nan"),
            "bleu_len_21_40": round(bins.get("21-40", 0.0), 3) if do_eval else float("nan"),
            "bleu_len_41_1000": round(bins.get("41-1000", 0.0), 3) if do_eval else float("nan"),

            "infer_greedy_ms": round(g_ms, 3) if g_ms == g_ms else float("nan"),
            "infer_greedy_sps": round(g_sps, 3) if g_sps == g_sps else float("nan"),
            "infer_beam5_ms": round(b_ms, 3) if b_ms == b_ms else float("nan"),
            "infer_beam5_sps": round(b_sps, 3) if b_sps == b_sps else float("nan"),

            "params": params,
            "size_mb": round(size_mb, 3),

            "rnn_type": "",
            "attn_type": "",
            "teacher_forcing_ratio": "",
            "pos_type": pos_type,
            "norm_type": norm_type,
            "batch_size": batch_size,
            "lr": lr,
            "d_model": d_model,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "train_set": train_path,
        }
        _append_csv(log_csv, row, header=list(row.keys()))

        # 只在评估轮更新 best（beam BLEU）
        if do_eval and (bleu_b == bleu_b) and (float(bleu_b) > best_bleu):
            best_bleu = float(bleu_b)
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        # 每个 epoch 都存断点
        ckpt_path = _get_ckpt_path(cfg, ckpt_dir)
        _save_run_ckpt(ckpt_path, {
            "epoch": ep,
            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "opt_state": opt.state_dict(),
            "best_bleu": float(best_bleu),
            "best_state": best_state,
            "config": cfg,
        })

    return best_bleu, best_state, (params, size_mb)
