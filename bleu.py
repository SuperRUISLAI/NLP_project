# -*- coding: utf-8 -*-
"""
最简 BLEU-4（返回 0~100）
"""

import math
from collections import Counter

def _ngram_counts(tokens, n):
    return Counter([tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)])

def corpus_bleu(refs, hyps, max_n=4, smooth=1):
    clipped = [0] * max_n
    total = [0] * max_n
    ref_len_sum = 0
    hyp_len_sum = 0

    for ref, hyp in zip(refs, hyps):
        ref_len_sum += len(ref)
        hyp_len_sum += len(hyp)
        for n in range(1, max_n + 1):
            ref_c = _ngram_counts(ref, n)
            hyp_c = _ngram_counts(hyp, n)
            total[n - 1] += max(0, len(hyp) - n + 1)
            for ng, c in hyp_c.items():
                clipped[n - 1] += min(c, ref_c.get(ng, 0))

    precisions = []
    for n in range(max_n):
        precisions.append((clipped[n] + smooth) / (total[n] + smooth))

    if hyp_len_sum == 0:
        return 0.0

    bp = 1.0 if hyp_len_sum > ref_len_sum else math.exp(1 - ref_len_sum / max(1, hyp_len_sum))
    score = bp * math.exp(sum(math.log(p) for p in precisions) / max_n)
    return 100.0 * score
