# Keep LoRA Text Input Identical to Precomputed News Embeddings

When fine-tuning `all-MiniLM-L6-v2` with LoRA (`lora_minilm`), we feed the exact same plain text format used to generate `data/embedding/news_embedding.npy` (`title.strip() + " " + abstract.strip()`), and deliberately omit `[category]` / `[subcategory]` prefixes from the transformer prompt. Category and subcategory signals are instead injected exclusively through the structured fusion layer (`news_fusion.py`).

## Considered Options

- **Prepend `[category] [subcategory]` to transformer input text**: Gives the text encoder direct prompt-level category context, but breaks experimental equivalence between `frozen_minilm` (`r = 0`, using `news_embedding.npy`) and `lora_minilm` (`r > 0`), confounding input-format changes with low-rank weight adaptation.
- **Exact text parity (`title + " " + abstract`)**: Ensures `lora_minilm(r = 0)` is mathematically equivalent to `frozen_minilm`, isolating the true effect of LoRA rank $r$ on task-specific text representation adaptation.

## Consequences

- `r = 0` vs `r ∈ {2, 4, 8, 16, 32}` forms a clean single-variable curve under fixed structured features.
- Stronger LLM backbones (`M7-llm`) also default to the same plain text rule for comparability unless explicitly tested as a separate prompt ablation.
