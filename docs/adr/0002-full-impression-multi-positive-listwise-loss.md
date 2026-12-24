# Default to Full-Impression Multi-Positive Listwise Loss Without Negative Sampling

For listwise ranking training (`loss_type=listwise`), we default to computing softmax cross-entropy over all observed candidates in each **Impression**, using the normalized multi-positive target distribution $q_i = y_i / \sum_j y_j$, rather than standard MIND `1-pos + K-neg` negative sampling.

## Considered Options

- **Fixed-$K$ negative sampling (e.g., `1 pos + 4 neg` per click, as in NRMS/NAML)**: Lowers per-step GPU memory and speeds up fine-tuning, but introduces sampling variance, drops up to 98% of observed negatives in long impressions (up to 295 candidates), and overweights multi-click impressions (27.48% of `development`) unless reweighted.
- **Full-impression multi-positive soft-target Cross-Entropy**: Weights every **Impression** strictly equally (matching AUC/MRR/nDCG evaluation), eliminates negative-sampling noise across small-sample (15%) runs, and handles multi-click impressions natively.

## Consequences

- Training uses batch-level unique-news deduplication so long impressions remain tractable on 32G/48G GPUs.
- An explicit optional `train_max_negatives` config knob is retained solely as a documented memory safety valve if large-LLM LoRA training exceeds VRAM limits.
