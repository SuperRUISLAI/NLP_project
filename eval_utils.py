# -*- coding: utf-8 -*-
"""
评估工具（修复隐含 bug：支持 batch>1，不再只算每 batch 第一条）
- greedy / beam 解码
- BLEU(greedy/beam)
- 按源句长度分桶 BLEU（长句能力）
- 推理延迟 / 吞吐

说明：
- decode 本身按“单句”实现（batch=1），但评估时会逐条切片调用，保证正确。
"""

import time
import torch
import torch.nn.functional as F
from typing import Dict, List, Tuple
from bleu import corpus_bleu

def greedy_decode_stepwise(step_fn, bos_id, eos_id, max_len, device):
    tokens = [bos_id]
    for _ in range(max_len):
        prev = torch.tensor([tokens], dtype=torch.long, device=device)
        logits = step_fn(prev)  # (1,V)
        nxt = int(torch.argmax(logits, dim=-1).item())
        tokens.append(nxt)
        if nxt == eos_id:
            break
    return tokens

def beam_search_decode(step_fn, bos_id, eos_id, max_len, beam_size, len_penalty, device):
    beams = [([bos_id], 0.0, False)]
    for _ in range(max_len):
        new_beams = []
        all_ended = True
        for tokens, logp, ended in beams:
            if ended:
                new_beams.append((tokens, logp, True))
                continue
            all_ended = False
            prev = torch.tensor([tokens], dtype=torch.long, device=device)
            logits = step_fn(prev)
            lp = F.log_softmax(logits, dim=-1).squeeze(0)
            topk_lp, topk_id = torch.topk(lp, k=beam_size)
            for add_lp, tid in zip(topk_lp.tolist(), topk_id.tolist()):
                new_beams.append((tokens + [tid], logp + add_lp, tid == eos_id))
        if all_ended:
            break

        def score(item):
            tokens, logp, _ = item
            L = max(1, len(tokens))
            return logp / (L ** len_penalty)

        new_beams.sort(key=score, reverse=True)
        beams = new_beams[:beam_size]

    beams.sort(key=lambda x: x[1] / (max(1, len(x[0])) ** len_penalty), reverse=True)
    return beams[0][0]

@torch.no_grad()
def translate_one(model, src_ids, src_lens, tgt_vocab, device, decode_mode="greedy", beam_size=5):
    """
    翻译单条样本（src_ids:(1,S), src_lens:(1,)）
    """
    model.eval()
    bos_id, eos_id = tgt_vocab.bos_id, tgt_vocab.eos_id

    # RNN
    if hasattr(model, "greedy_decode") and hasattr(model, "beam_search_decode"):
        if decode_mode == "greedy":
            out_ids = model.greedy_decode(src_ids, src_lens, bos_id=bos_id, eos_id=eos_id, max_len=80)
        else:
            out_ids = model.beam_search_decode(src_ids, src_lens, bos_id=bos_id, eos_id=eos_id,
                                               max_len=80, beam_size=beam_size, len_penalty=0.6)
    else:
        # Transformer：step-wise 仅支持 batch=1
        if src_ids.size(0) != 1:
            raise ValueError("Transformer step-wise 解码仅支持 batch=1（评估端会逐条切片调用）。")

        step_fn = model.make_step_fn(src_ids, bos_id=bos_id)
        if decode_mode == "greedy":
            out_ids = greedy_decode_stepwise(step_fn, bos_id, eos_id, 80, device)
        else:
            out_ids = beam_search_decode(step_fn, bos_id, eos_id, 80, beam_size, 0.6, device)

    hyp = []
    for t in out_ids[1:]:
        tok = tgt_vocab.itos[int(t)]
        if tok == "<eos>":
            break
        hyp.append(tok)
    return hyp

def _extract_refs_from_batch(tgt_ids, tgt_vocab):
    refs = []
    for b in range(tgt_ids.size(0)):
        ref = []
        for t in tgt_ids[b].tolist()[1:]:
            tok = tgt_vocab.itos[t]
            if tok in ("<eos>", "<pad>"):
                break
            ref.append(tok)
        refs.append(ref)
    return refs

@torch.no_grad()
def eval_bleu(model, loader, tgt_vocab, device, decode_mode="greedy", beam_size=5) -> float:
    refs, hyps = [], []
    for src_ids, src_lens, tgt_ids, tgt_lens in loader:
        src_ids = src_ids.to(device)
        src_lens = src_lens.to(device)
        batch_refs = _extract_refs_from_batch(tgt_ids, tgt_vocab)

        for b in range(src_ids.size(0)):
            hyp = translate_one(model, src_ids[b:b+1], src_lens[b:b+1], tgt_vocab, device, decode_mode, beam_size)
            refs.append(batch_refs[b])
            hyps.append(hyp)

    return corpus_bleu(refs, hyps)

@torch.no_grad()
def eval_bleu_by_length(model, loader, tgt_vocab, device, decode_mode="greedy", beam_size=5,
                        bins: List[Tuple[int, int]] = [(0, 20), (21, 40), (41, 1000)]) -> Dict[str, float]:
    bucket = {f"{a}-{b}": ([], []) for a, b in bins}

    for src_ids, src_lens, tgt_ids, tgt_lens in loader:
        src_ids = src_ids.to(device)
        src_lens = src_lens.to(device)
        batch_refs = _extract_refs_from_batch(tgt_ids, tgt_vocab)

        for b in range(src_ids.size(0)):
            src_len = int(src_lens[b].item())
            hyp = translate_one(model, src_ids[b:b+1], src_lens[b:b+1], tgt_vocab, device, decode_mode, beam_size)

            for a, bb in bins:
                if a <= src_len <= bb:
                    key = f"{a}-{bb}"
                    bucket[key][0].append(batch_refs[b])
                    bucket[key][1].append(hyp)
                    break

    out = {}
    for k, (r, h) in bucket.items():
        out[k] = corpus_bleu(r, h) if len(r) else 0.0
    return out

@torch.no_grad()
def measure_inference_speed(model, loader, tgt_vocab, device, decode_mode="greedy", beam_size=5, max_sent=200):
    model.eval()
    t0 = time.time()
    n = 0
    for src_ids, src_lens, tgt_ids, tgt_lens in loader:
        src_ids = src_ids.to(device)
        src_lens = src_lens.to(device)

        for b in range(src_ids.size(0)):
            _ = translate_one(model, src_ids[b:b+1], src_lens[b:b+1], tgt_vocab, device, decode_mode, beam_size)
            n += 1
            if n >= max_sent:
                break

        if n >= max_sent:
            break

    dt = time.time() - t0
    return 1000.0 * dt / max(1, n), n / max(1e-9, dt)
