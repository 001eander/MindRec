"""Offline news embedding precomputation for frozen LLM / instruction-format ablations."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.data.loaders import (  # noqa: E402
    SUPPORTED_TEXT_FORMATS,
    format_news_text_by_mode,
    load_news,
)
from src.models.text_encoder import TextEncoder  # noqa: E402
from src.train import resolve_device_and_precision  # noqa: E402


@torch.no_grad()
def precompute_news_embeddings(
    *,
    data_dir: Path | str,
    source: str,
    output_dir: Path | str,
    backbone: str = "lora_llm",
    model_name_or_path: str = "models_cache/Qwen3-Embedding-0.6B",
    text_format: str = "plain",
    max_seq_length: int = 192,
    batch_size: int = 128,
    precision: str = "auto",
    allow_final_holdout: bool = False,
) -> Path:
    """Precompute L2-normalized news embeddings and save in `news_embedding.npy` + index TSV format."""
    t0 = time.perf_counter()
    if text_format not in SUPPORTED_TEXT_FORMATS:
        raise ValueError(f"Unsupported text_format: {text_format!r}")

    allow_dev = source == "dev" and allow_final_holdout
    news_df = load_news(data_dir, source=source, allow_final_holdout=allow_dev)
    news_df = news_df.drop_duplicates(subset=["news_id"], keep="first").reset_index(drop=True)

    news_ids = news_df["news_id"].tolist()
    texts = [
        format_news_text_by_mode(
            t,
            a,
            category=c,
            subcategory=sc,
            title_entities_raw=te,
            abstract_entities_raw=ae,
            text_format=text_format,
        )
        for t, a, c, sc, te, ae in zip(
            news_df["title"].tolist(),
            news_df["abstract"].tolist(),
            news_df["category"].tolist(),
            news_df["subcategory"].tolist(),
            news_df["title_entities"].tolist(),
            news_df["abstract_entities"].tolist(),
            strict=True,
        )
    ]

    device, amp_dtype, precision_label = resolve_device_and_precision(precision)
    use_amp = device.type == "cuda" and amp_dtype != torch.float32

    encoder = TextEncoder(
        backbone=backbone,
        lora_rank=0,
        model_name_or_path=model_name_or_path,
        model_revision=None,
        max_seq_length=max_seq_length,
        local_files_only=True,
        gradient_checkpointing=False,
    ).to(device)
    encoder.eval()

    # Sort by character length to minimize padding waste, then unsort back to exact row order
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    sorted_texts = [texts[i] for i in order]

    n_news = len(sorted_texts)
    embs = np.zeros((n_news, encoder.output_dim), dtype=np.float32)

    for start in range(0, n_news, batch_size):
        end = min(start + batch_size, n_news)
        sub_texts = sorted_texts[start:end]
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            chunk = encoder.encode_texts_chunk(sub_texts, device=device)
        chunk_np = chunk.detach().cpu().float().numpy()
        for local_i, orig_idx in enumerate(order[start:end]):
            embs[orig_idx] = chunk_np[local_i]
        if (start // batch_size) % 100 == 0 or end == n_news:
            elapsed = time.perf_counter() - t0
            print(
                f"[precompute {source}/{text_format}] {end}/{n_news} ({elapsed:.1f}s)", flush=True
            )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    np.save(out_path / "news_embedding.npy", embs)

    hashes = [hashlib.sha256(txt.encode("utf-8")).hexdigest() for txt in texts]
    index_df = pd.DataFrame(
        {
            "row": list(range(n_news)),
            "news_id": news_ids,
            "text_sha256": hashes,
        }
    )
    index_df.to_csv(out_path / "news_embedding_index.tsv", sep="\t", index=False)

    metadata = {
        "source": source,
        "backbone": backbone,
        "model_name_or_path": model_name_or_path,
        "text_format": text_format,
        "max_seq_length": max_seq_length,
        "hidden_dim": encoder.output_dim,
        "num_news": n_news,
        "precision": precision_label,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (out_path / "embedding_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(
        f"Saved {embs.shape} embeddings to {out_path} in {metadata['elapsed_seconds']}s", flush=True
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute offline news embeddings.")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--source", type=str, default="train", choices=["train", "dev"])
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument(
        "--backbone", type=str, default="lora_llm", choices=["lora_llm", "lora_minilm"]
    )
    parser.add_argument(
        "--model-name-or-path", type=str, default="models_cache/Qwen3-Embedding-0.6B"
    )
    parser.add_argument(
        "--text-format",
        type=str,
        default="plain",
        choices=sorted(SUPPORTED_TEXT_FORMATS),
    )
    parser.add_argument("--max-seq-length", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--precision", type=str, default="auto")
    parser.add_argument(
        "--allow-final-holdout",
        action="store_true",
        help="Explicitly allow reading MINDsmall/dev/news.tsv (Post-Holdout final evaluation only).",
    )
    args = parser.parse_args()

    precompute_news_embeddings(
        data_dir=args.data_dir,
        source=args.source,
        output_dir=args.output_dir,
        backbone=args.backbone,
        model_name_or_path=args.model_name_or_path,
        text_format=args.text_format,
        max_seq_length=args.max_seq_length,
        batch_size=args.batch_size,
        precision=args.precision,
        allow_final_holdout=args.allow_final_holdout,
    )


if __name__ == "__main__":
    main()
