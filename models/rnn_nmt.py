# -*- coding: utf-8 -*-
"""
RNN NMT（Encoder-Decoder + Attention）
满足作业要求：
- GRU/LSTM 可切换（2层单向）
- Attention: dot / general / additive
- 训练：teacher forcing vs free running（ratio=1.0 vs 0.0）
- 解码：greedy vs beam

隐含 bug 防护：
- greedy_decode / beam_search_decode 明确只支持 batch=1（评估端逐条切片）
- beam search 为每条 beam 拷贝 hidden state，避免分支共享导致算错
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class EncoderRNN(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim, num_layers=2, rnn_type="gru", dropout=0.1, pad_id=0):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        self.rnn_type = rnn_type.lower()
        if self.rnn_type == "gru":
            self.rnn = nn.GRU(emb_dim, hid_dim, num_layers=num_layers, batch_first=True,
                              dropout=dropout if num_layers > 1 else 0.0)
        elif self.rnn_type == "lstm":
            self.rnn = nn.LSTM(emb_dim, hid_dim, num_layers=num_layers, batch_first=True,
                               dropout=dropout if num_layers > 1 else 0.0)
        else:
            raise ValueError("rnn_type must be gru/lstm")

    def forward(self, src_ids, src_lens):
        emb = self.emb(src_ids)
        packed = nn.utils.rnn.pack_padded_sequence(emb, src_lens.cpu(), batch_first=True, enforce_sorted=False)
        out_p, state = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out_p, batch_first=True)
        return out, state

class Attention(nn.Module):
    def __init__(self, hid_dim, attn_type="dot"):
        super().__init__()
        self.attn_type = attn_type
        if attn_type == "general":
            self.W = nn.Linear(hid_dim, hid_dim, bias=False)
        elif attn_type == "additive":
            self.W_t = nn.Linear(hid_dim, hid_dim, bias=False)
            self.W_s = nn.Linear(hid_dim, hid_dim, bias=False)
            self.v = nn.Linear(hid_dim, 1, bias=False)
        elif attn_type == "dot":
            pass
        else:
            raise ValueError("attn_type must be dot/general/additive")

    def forward(self, dec_h_t, enc_out, src_mask):
        if self.attn_type == "dot":
            scores = torch.bmm(enc_out, dec_h_t.unsqueeze(-1)).squeeze(-1)
        elif self.attn_type == "general":
            scores = torch.bmm(self.W(enc_out), dec_h_t.unsqueeze(-1)).squeeze(-1)
        else:
            t = self.W_t(dec_h_t).unsqueeze(1)
            s = self.W_s(enc_out)
            scores = self.v(torch.tanh(t + s)).squeeze(-1)

        scores = scores.masked_fill(src_mask == 0, float("-inf"))
        attn_w = torch.softmax(scores, dim=-1)
        ctx = torch.bmm(attn_w.unsqueeze(1), enc_out).squeeze(1)
        return ctx, attn_w

class DecoderRNN(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim, num_layers=2, rnn_type="gru", dropout=0.1, pad_id=0):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        self.rnn_type = rnn_type.lower()
        rnn_in = emb_dim + hid_dim
        if self.rnn_type == "gru":
            self.rnn = nn.GRU(rnn_in, hid_dim, num_layers=num_layers, batch_first=True,
                              dropout=dropout if num_layers > 1 else 0.0)
        elif self.rnn_type == "lstm":
            self.rnn = nn.LSTM(rnn_in, hid_dim, num_layers=num_layers, batch_first=True,
                               dropout=dropout if num_layers > 1 else 0.0)
        else:
            raise ValueError("rnn_type must be gru/lstm")
        self.out = nn.Linear(hid_dim + hid_dim, vocab_size)

    def forward_step(self, prev_y, state, enc_out, src_mask, attn: Attention):
        emb = self.emb(prev_y).unsqueeze(1)
        if isinstance(state, tuple):
            h, c = state
            dec_h_t = h[-1]
        else:
            dec_h_t = state[-1]

        ctx, attn_w = attn(dec_h_t, enc_out, src_mask)
        rnn_in = torch.cat([emb, ctx.unsqueeze(1)], dim=-1)
        out, new_state = self.rnn(rnn_in, state)
        dec_h = out.squeeze(1)
        logits = self.out(torch.cat([dec_h, ctx], dim=-1))
        return logits, new_state, attn_w

def _clone_state(state):
    """beam search：每条 beam 都要独立 state"""
    if isinstance(state, tuple):
        return (state[0].clone(), state[1].clone())
    return state.clone()

class Seq2SeqRNN(nn.Module):
    def __init__(self, encoder: EncoderRNN, decoder: DecoderRNN, attn: Attention, pad_id_src: int):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.attn = attn
        self.pad_id_src = pad_id_src

    def forward(self, src_ids, src_lens, tgt_ids, teacher_forcing_ratio=1.0):
        B, T = tgt_ids.shape
        enc_out, state = self.encoder(src_ids, src_lens)
        src_mask = (src_ids != self.pad_id_src).long()

        prev_y = tgt_ids[:, 0]
        logits_list = []
        for t in range(1, T):
            logits, state, _ = self.decoder.forward_step(prev_y, state, enc_out, src_mask, self.attn)
            logits_list.append(logits.unsqueeze(1))
            use_tf = (torch.rand(1, device=src_ids.device).item() < teacher_forcing_ratio)
            prev_y = tgt_ids[:, t] if use_tf else torch.argmax(logits, dim=-1)

        return torch.cat(logits_list, dim=1)

    @torch.no_grad()
    def greedy_decode(self, src_ids, src_lens, bos_id: int, eos_id: int, max_len=80):
        if src_ids.size(0) != 1:
            raise ValueError("RNN greedy_decode 仅支持 batch=1（评估端会逐条切片调用）。")

        enc_out, state = self.encoder(src_ids, src_lens)
        src_mask = (src_ids != self.pad_id_src).long()
        tokens = [bos_id]
        prev_y = torch.tensor([bos_id], device=src_ids.device)

        for _ in range(max_len):
            logits, state, _ = self.decoder.forward_step(prev_y, state, enc_out, src_mask, self.attn)
            nxt = int(torch.argmax(logits, dim=-1).item())
            tokens.append(nxt)
            if nxt == eos_id:
                break
            prev_y = torch.tensor([nxt], device=src_ids.device)

        return tokens

    @torch.no_grad()
    def beam_search_decode(self, src_ids, src_lens, bos_id: int, eos_id: int, max_len=80, beam_size=5, len_penalty=0.6):
        if src_ids.size(0) != 1:
            raise ValueError("RNN beam_search_decode 仅支持 batch=1（评估端会逐条切片调用）。")

        enc_out, enc_state = self.encoder(src_ids, src_lens)
        src_mask = (src_ids != self.pad_id_src).long()

        beams = [([bos_id], 0.0, False, _clone_state(enc_state))]

        for _ in range(max_len):
            new_beams = []
            all_ended = True

            for tokens, logp, ended, state in beams:
                if ended:
                    new_beams.append((tokens, logp, True, state))
                    continue
                all_ended = False

                prev_y = torch.tensor([tokens[-1]], device=src_ids.device)
                logits, new_state, _ = self.decoder.forward_step(prev_y, state, enc_out, src_mask, self.attn)
                lp = F.log_softmax(logits, dim=-1).squeeze(0)
                topk_lp, topk_id = torch.topk(lp, k=beam_size)

                for add_lp, tid in zip(topk_lp.tolist(), topk_id.tolist()):
                    new_beams.append((tokens + [tid], logp + add_lp, tid == eos_id, _clone_state(new_state)))

            if all_ended:
                break

            def score(item):
                tokens, logp, _, _ = item
                return logp / (max(1, len(tokens)) ** len_penalty)

            new_beams.sort(key=score, reverse=True)
            beams = new_beams[:beam_size]

        beams.sort(key=lambda x: x[1] / (max(1, len(x[0])) ** len_penalty), reverse=True)
        return beams[0][0]
