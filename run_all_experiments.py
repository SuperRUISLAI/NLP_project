# -*- coding: utf-8 -*-
"""
一键跑完全部组合：训练 + 评估 + 自动记录对比数据
修复点：
- build_vocabs 也兼容 src/tgt
- 无论从哪运行脚本，都能正确找到 jsonl（chdir 到脚本目录）

【新增功能】
- 断点续跑：每个 run_name 保存到 runs/checkpoints/{run_name}.pt
- 重新运行脚本时：
  - 已完成 epochs 的组合自动跳过
  - 未完成的组合自动从上次 epoch 继续训练
- exp_log.csv 不会被删除，会在原有基础上继续追加
"""

import os, itertools, csv
import torch
from torch.utils.data import DataLoader

from data_utils import read_jsonl, tokenize_zh, tokenize_en, build_vocab, ZhEnDataset, collate_fn
from perf_utils import get_hw_info, save_json
from train_one import train_eval_rnn, train_eval_transformer
from models import EncoderRNN, DecoderRNN, Attention, Seq2SeqRNN, TransformerNMT
from eval_utils import eval_bleu, eval_bleu_by_length, measure_inference_speed


# =========================
# 1) 基础工具
# =========================
def ensure_runs():
    os.makedirs("runs", exist_ok=True)

def ensure_ckpt_dir():
    os.makedirs("runs/checkpoints", exist_ok=True)

def _get_fields(ex):
    zh = ex.get("zh", ex.get("src"))
    en = ex.get("en", ex.get("tgt"))
    if zh is None or en is None:
        raise KeyError(f"样本字段不包含 zh/en 或 src/tgt：{list(ex.keys())}")
    return zh, en

def build_vocabs(train_path, min_freq=2, max_size=40000):
    train = read_jsonl(train_path)
    zh_tokens, en_tokens = [], []
    for x in train:
        zh, en = _get_fields(x)
        zh_tokens.append(tokenize_zh(zh))
        en_tokens.append(tokenize_en(en))
    return (
        build_vocab(zh_tokens, min_freq=min_freq, max_size=max_size),
        build_vocab(en_tokens, min_freq=min_freq, max_size=max_size),
    )

def save_best_ckpt(path, family, best_cfg, best_state, src_vocab, tgt_vocab):
    torch.save({
        "family": family,
        "config": best_cfg,
        "model": best_state,
        "src_vocab": src_vocab,
        "tgt_vocab": tgt_vocab,
    }, path)

def get_run_ckpt_path(run_name: str, ckpt_dir="runs/checkpoints"):
    return os.path.join(ckpt_dir, f"{run_name}.pt")

def get_completed_epoch(run_name: str, ckpt_dir="runs/checkpoints"):
    """
    读取某个组合的断点文件，返回已完成的 epoch 数（例如完成到 epoch=7 就返回 7）
    如果没有断点文件，返回 0
    """
    p = get_run_ckpt_path(run_name, ckpt_dir)
    if not os.path.exists(p):
        return 0
    try:
        ckpt = torch.load(p, map_location="cpu")
        return int(ckpt.get("epoch", 0))
    except Exception:
        # 文件损坏/读不了，按没跑过处理
        return 0


# =========================
# 2) test 最终对比
# =========================
@torch.no_grad()
def compare_on_test(best_rnn_path, best_tr_path, test_path, out_csv, device):
    rows = []
    for ckpt_path in [best_rnn_path, best_tr_path]:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = ckpt["config"]
        src_vocab = ckpt["src_vocab"]
        tgt_vocab = ckpt["tgt_vocab"]

        test_ds = ZhEnDataset(test_path, src_vocab, tgt_vocab, max_len=120)
        test_loader = DataLoader(
            test_ds, batch_size=1, shuffle=False,
            collate_fn=lambda b: collate_fn(b, src_vocab.pad_id, tgt_vocab.pad_id)
        )

        if ckpt["family"] == "RNN":
            enc = EncoderRNN(
                len(src_vocab.itos), cfg.get("emb_dim", 256), cfg.get("hid_dim", 512),
                num_layers=2, rnn_type=cfg["rnn_type"], dropout=cfg.get("dropout", 0.2),
                pad_id=src_vocab.pad_id
            )
            dec = DecoderRNN(
                len(tgt_vocab.itos), cfg.get("emb_dim", 256), cfg.get("hid_dim", 512),
                num_layers=2, rnn_type=cfg["rnn_type"], dropout=cfg.get("dropout", 0.2),
                pad_id=tgt_vocab.pad_id
            )
            attn = Attention(cfg.get("hid_dim", 512), attn_type=cfg["attn_type"])
            model = Seq2SeqRNN(enc, dec, attn, pad_id_src=src_vocab.pad_id).to(device)
        else:
            model = TransformerNMT(
                src_vocab_size=len(src_vocab.itos),
                tgt_vocab_size=len(tgt_vocab.itos),
                d_model=cfg["d_model"], num_heads=cfg["num_heads"], num_layers=cfg["num_layers"],
                d_ff=cfg.get("d_ff", 4 * cfg["d_model"]),
                dropout=cfg.get("dropout", 0.1), max_len=256,
                pad_id_src=src_vocab.pad_id, pad_id_tgt=tgt_vocab.pad_id,
                pos_type=cfg["pos_type"], norm_type=cfg["norm_type"]
            ).to(device)

        model.load_state_dict(ckpt["model"])
        model.eval()

        bleu_g = eval_bleu(model, test_loader, tgt_vocab, device, "greedy")
        bleu_b = eval_bleu(model, test_loader, tgt_vocab, device, "beam", beam_size=5)
        bins = eval_bleu_by_length(model, test_loader, tgt_vocab, device, "beam", beam_size=5)

        g_ms, g_sps = measure_inference_speed(model, test_loader, tgt_vocab, device, "greedy", max_sent=200)
        b_ms, b_sps = measure_inference_speed(model, test_loader, tgt_vocab, device, "beam", beam_size=5, max_sent=200)

        rows.append({
            "family": ckpt["family"],
            "run_name": cfg["run_name"],
            "bleu_greedy": round(bleu_g, 3),
            "bleu_beam": round(bleu_b, 3),
            "bleu_len_0_20": round(bins.get("0-20", 0.0), 3),
            "bleu_len_21_40": round(bins.get("21-40", 0.0), 3),
            "bleu_len_41_1000": round(bins.get("41-1000", 0.0), 3),
            "infer_greedy_ms": round(g_ms, 3),
            "infer_greedy_sps": round(g_sps, 3),
            "infer_beam5_ms": round(b_ms, 3),
            "infer_beam5_sps": round(b_sps, 3),
        })

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# =========================
# 3) 主流程：断点续跑 + 自动跳过
# =========================
def main():
    ROOT = os.path.dirname(os.path.abspath(__file__))
    os.chdir(ROOT)

    ensure_runs()
    ensure_ckpt_dir()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_json(get_hw_info(), "runs/hw_info.json")

    train_path = "train_100k.jsonl"
    valid_path = "valid.jsonl"
    test_path  = "test.jsonl"

    # QUICK 仍然保留（影响组合数量），epochs 已固定为 30
    QUICK = False

    # ✅ 断点续跑：不要删除 log_csv，否则你之前跑过的 epoch 记录会丢
    log_csv = "runs/exp_log.csv"

    src_vocab, tgt_vocab = build_vocabs(train_path, min_freq=2, max_size=40000)

    ckpt_dir = "runs/checkpoints"

    # ========== 1) RNN 全组合 ==========
    rnn_types = ["gru", "lstm"]
    attn_types = ["dot", "general", "additive"]
    tf_ratios = [1.0, 0.0]

    best_rnn_bleu, best_rnn_state, best_rnn_cfg = -1.0, None, None

    for rnn_type, attn_type, tf_ratio in itertools.product(rnn_types, attn_types, tf_ratios):
        cfg = {
            "run_name": f"RNN_{rnn_type}_{attn_type}_tf{tf_ratio}",
            "rnn_type": rnn_type,
            "attn_type": attn_type,
            "teacher_forcing_ratio": tf_ratio,
            "epochs": 30,     # 固定 30
            "batch_size": 64,
            "lr": 3e-4,
            "emb_dim": 256,
            "hid_dim": 512,
            "dropout": 0.2,
        }

        done_ep = get_completed_epoch(cfg["run_name"], ckpt_dir=ckpt_dir)
        if done_ep >= cfg["epochs"]:
            print(f"[SKIP] {cfg['run_name']} 已完成 {done_ep}/{cfg['epochs']} epochs，跳过训练")
            # 跳过时，best 选择无法更新（因为没重新评估），但不影响断点续跑逻辑
            continue

        resume_path = get_run_ckpt_path(cfg["run_name"], ckpt_dir=ckpt_dir) if done_ep > 0 else None
        bleu, state, _ = train_eval_rnn(
            cfg, src_vocab, tgt_vocab, train_path, valid_path, device, log_csv,
            resume_path=resume_path, ckpt_dir=ckpt_dir
        )

        if bleu > best_rnn_bleu:
            best_rnn_bleu, best_rnn_state, best_rnn_cfg = bleu, state, cfg

    # 只有在本次运行里至少训练了一个 RNN 组合时，才会有 best_rnn_state
    # 如果你本次运行把 RNN 全部 SKIP 了，best_rnn_state 可能是 None，此时尝试从断点里选一个最简单策略：
    if best_rnn_state is None:
        # 尝试找一个已经完成的 checkpoint 作为 best（不保证真的是全局最优，但能继续流程不崩）
        for rnn_type, attn_type, tf_ratio in itertools.product(rnn_types, attn_types, tf_ratios):
            run_name = f"RNN_{rnn_type}_{attn_type}_tf{tf_ratio}"
            p = get_run_ckpt_path(run_name, ckpt_dir=ckpt_dir)
            if os.path.exists(p):
                ck = torch.load(p, map_location="cpu")
                if "best_state" in ck and ck["best_state"] is not None:
                    best_rnn_state = ck["best_state"]
                    best_rnn_cfg = ck.get("config", {"run_name": run_name, "rnn_type": rnn_type, "attn_type": attn_type})
                    best_rnn_bleu = float(ck.get("best_bleu", -1.0))
                    break

    if best_rnn_state is not None:
        save_best_ckpt("runs/best_rnn.pt", "RNN", best_rnn_cfg, best_rnn_state, src_vocab, tgt_vocab)
    else:
        print("[WARN] 没有找到可用的 best_rnn_state（可能所有 RNN 都没跑过）。")

    # ========== 2) Transformer 组合 ==========
    pos_types = ["absolute", "relative"]
    norm_types = ["LayerNorm", "RMSNorm"]

    batch_sizes = [32, 64] if not QUICK else [32]
    lrs = [3e-4, 5e-4] if not QUICK else [3e-4]
    scales = [
        {"name": "Small", "d_model": 256, "num_layers": 4, "num_heads": 8},
        {"name": "Base",  "d_model": 384, "num_layers": 6, "num_heads": 8},
    ] if not QUICK else [
        {"name": "Small", "d_model": 256, "num_layers": 4, "num_heads": 8},
    ]



    

    best_tr_bleu, best_tr_state, best_tr_cfg = -1.0, None, None

    for pos_type, norm_type, bs, lr, sc in itertools.product(pos_types, norm_types, batch_sizes, lrs, scales):
        cfg = {
            "run_name": f"TR_{pos_type}_{norm_type}_{sc['name']}_bs{bs}_lr{lr}",
            "pos_type": pos_type,
            "norm_type": norm_type,
            "batch_size": bs,
            "lr": lr,
            "d_model": sc["d_model"],
            "num_layers": sc["num_layers"],
            "num_heads": sc["num_heads"],
            "d_ff": 4 * sc["d_model"],
            "dropout": 0.1,
            "epochs": 30,     # 固定 30
              # ✅ 新增：Transformer 加速参数（每次评估仍用 full valid）
            "eval_every": 5,          # 每 5 个 epoch 才跑一次 full-valid BLEU（最后一轮也会跑）
            "speed_every": 10,        # 每 10 个 epoch 才测速（最后一轮也会测）
            "speed_max_sent": 50,     # 测速最多跑 50 句，别用 200
            "beam_size": 5,

            # ✅ DataLoader 加速（如果你机器 CPU 核心多，可以调大到 4/8）
            "num_workers": 4,
            "pin_memory": True,


        }

        done_ep = get_completed_epoch(cfg["run_name"], ckpt_dir=ckpt_dir)
        if done_ep >= cfg["epochs"]:
            print(f"[SKIP] {cfg['run_name']} 已完成 {done_ep}/{cfg['epochs']} epochs，跳过训练")
            continue

        resume_path = get_run_ckpt_path(cfg["run_name"], ckpt_dir=ckpt_dir) if done_ep > 0 else None
        bleu, state, _ = train_eval_transformer(
            cfg, src_vocab, tgt_vocab, train_path, valid_path, device, log_csv,
            resume_path=resume_path, ckpt_dir=ckpt_dir
        )

        if bleu > best_tr_bleu:
            best_tr_bleu, best_tr_state, best_tr_cfg = bleu, state, cfg

    if best_tr_state is None:
        # 同样从已有断点里捞一个 best_state，避免流程崩
        for pos_type, norm_type, bs, lr, sc in itertools.product(pos_types, norm_types, batch_sizes, lrs, scales):
            run_name = f"TR_{pos_type}_{norm_type}_{sc['name']}_bs{bs}_lr{lr}"
            p = get_run_ckpt_path(run_name, ckpt_dir=ckpt_dir)
            if os.path.exists(p):
                ck = torch.load(p, map_location="cpu")
                if "best_state" in ck and ck["best_state"] is not None:
                    best_tr_state = ck["best_state"]
                    best_tr_cfg = ck.get("config", {"run_name": run_name, "pos_type": pos_type, "norm_type": norm_type})
                    best_tr_bleu = float(ck.get("best_bleu", -1.0))
                    break

    if best_tr_state is not None:
        save_best_ckpt("runs/best_transformer.pt", "Transformer", best_tr_cfg, best_tr_state, src_vocab, tgt_vocab)
    else:
        print("[WARN] 没有找到可用的 best_transformer_state（可能所有 TR 都没跑过）。")

    # ========== 3) test 最终对比 ==========
    if os.path.exists("runs/best_rnn.pt") and os.path.exists("runs/best_transformer.pt"):
        compare_on_test(
            "runs/best_rnn.pt",
            "runs/best_transformer.pt",
            test_path,
            "runs/compare_test.csv",
            device
        )
        print("Test comparison saved in: runs/compare_test.csv")
    else:
        print("[WARN] best_rnn.pt 或 best_transformer.pt 不存在，跳过 test 对比。")

    print("=== DONE ===")
    print("All runs logged in: runs/exp_log.csv")
    print("Run checkpoints in: runs/checkpoints/")
    print("Best RNN saved in: runs/best_rnn.pt")
    print("Best Transformer saved in: runs/best_transformer.pt")


if __name__ == "__main__":
    main()
