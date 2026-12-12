"""Run a small, independent text batch using a local vLLM model."""

import argparse
import json
import sys
from pathlib import Path

from warmbatch import plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="local model directory with a chat template")
    parser.add_argument(
        "--cache-tokens",
        type=int,
        help="override the simulated token budget only, leaving the engine allocation unchanged",
    )
    args = parser.parse_args()
    from vllm import LLM, SamplingParams

    # Small settings for a four-row example. Use your real engine settings in production.
    engine = LLM(
        model=str(args.model),
        enable_prefix_caching=True,
        block_size=16,
        enforce_eager=True,
        max_model_len=1024,
        max_num_seqs=4,
    )
    capacity = args.cache_tokens
    if capacity is None:
        # The vLLM 0.28.0 text-only layout reserves a null block.
        blocks = engine.llm_engine.vllm_config.cache_config.num_gpu_blocks
        if not blocks:
            raise RuntimeError("supply --cache-tokens for engines without a reported block budget")
        capacity = (blocks - 1) * 16
    tokenizer = engine.get_tokenizer()
    with Path(__file__).with_name("chat.jsonl").open(encoding="utf-8") as f:
        batch = [json.loads(line) for line in f]
    texts = [
        tokenizer.apply_chat_template(
            row["body"]["messages"], tokenize=False, add_generation_prompt=True
        )
        for row in batch
    ]
    ids = [tokenizer.encode(text, add_special_tokens=False) for text in texts]
    p = plan(ids, cache_tokens=capacity)
    print(
        f"Modeled capacity {capacity} tokens, saved {p.saved_tokens}, order {p.order}",
        file=sys.stderr,
    )
    jobs = [{"prompt_token_ids": row} for row in ids]
    sampling = SamplingParams(temperature=0, max_tokens=16)
    outputs = p.restore(engine.generate(p.apply(jobs), sampling, use_tqdm=False))
    for request, prompt, result in zip(batch, ids, outputs, strict=True):
        if list(result.prompt_token_ids) != prompt:
            raise RuntimeError("response does not match the expected input")
        print(json.dumps({"custom_id": request["custom_id"], "answer": result.outputs[0].text}))


if __name__ == "__main__":
    main()
