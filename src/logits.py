def summarize_logits(rows):
    """Record greedy choices and numerical margins for a [positions, vocab] tensor."""
    best_ids = rows.argmax(dim=-1).tolist()
    top_values, top_ids = rows.topk(2, dim=-1)
    return [
        {
            "argmax": best,
            "top2_ids": ids,
            "top2_logits": values,
            "top2_margin": values[0] - values[1],
        }
        for best, ids, values in zip(
            best_ids, top_ids.tolist(), top_values.float().tolist(), strict=True
        )
    ]
