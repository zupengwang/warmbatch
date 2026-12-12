"""Run a small, independent text batch using a local vLLM model."""

import argparse
import json
from pathlib import Path

from warmbatch import plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="local model directory with a chat template")
    parser.add_argument(
        "--cache-tokens", type=int, required=True, help="modeled budget per replica"
    )
    args = parser.parse_args()
    from vllm import LLM, SamplingParams

    engine = LLM(model=str(args.model), enable_prefix_caching=True, block_size=16)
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
    p = plan(ids, cache_tokens=args.cache_tokens)
    jobs = [{"prompt_token_ids": row} for row in ids]
    sampling = SamplingParams(temperature=0, max_tokens=16)
    outputs = p.restore(engine.generate(p.apply(jobs), sampling, use_tqdm=False))
    for request, result in zip(batch, outputs, strict=True):
        print(json.dumps({"custom_id": request["custom_id"], "answer": result.outputs[0].text}))


if __name__ == "__main__":
    main()
