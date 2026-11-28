"""Run one deep vision question through AirLLM Qwen3-VL-8B."""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

from PIL import Image

from brain.airllm_qwen3vl import AirLLMQwen3VL
from brain.llm import vram_snapshot


def sample_vram(stop: threading.Event, result: dict) -> None:
    peak = 0
    while not stop.is_set():
        used = vram_snapshot().get("used_mb")
        if used:
            peak = max(peak, int(used))
        time.sleep(0.5)
    result["peak_vram_mb"] = peak


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AirLLM Qwen3-VL deep vision")
    parser.add_argument("--image", required=True)
    parser.add_argument("--question", default="Describe this image in detail.")
    parser.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--model-path", default=r"D:\HuggingFace\Qwen3-VL-8B-Instruct")
    parser.add_argument("--shards", default=r"D:\airllm-shards\qwen3-vl-8b")
    parser.add_argument("--compression", choices=["none", "4bit", "8bit"], default="none")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--max-image-side", type=int, default=512)
    parser.add_argument("--clean-memory", action="store_true")
    args = parser.parse_args(argv)

    image = Image.open(args.image).convert("RGB")
    longest = max(image.size)
    if longest > args.max_image_side:
        scale = args.max_image_side / longest
        image = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))))
    image_path = Path(args.shards) / "input.jpg"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(image_path, quality=90)

    compression = None if args.compression == "none" else args.compression
    started = time.perf_counter()
    model = AirLLMQwen3VL(
        args.model_path,
        max_seq_len=args.max_seq_len,
        layer_shards_saving_path=args.shards,
        compression=compression,
        load_resident=True,
        clean_memory_per_layer=args.clean_memory,
    )
    load_seconds = time.perf_counter() - started
    processor = __import__("transformers").AutoProcessor.from_pretrained(args.model_path)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(image_path)},
                {"type": "text", "text": args.question},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {key: value.to(model.device) if hasattr(value, "to") else value for key, value in inputs.items()}
    prompt_tokens = int(inputs["input_ids"].shape[-1])

    vram_result: dict = {}
    stop = threading.Event()
    sampler = threading.Thread(target=sample_vram, args=(stop, vram_result), daemon=True)
    sampler.start()
    started = time.perf_counter()
    try:
        output = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
        generate_seconds = time.perf_counter() - started
    finally:
        stop.set()
        sampler.join(timeout=2.0)
    new_tokens = output[0][inputs["input_ids"].shape[-1] :]
    text = processor.decode(new_tokens, skip_special_tokens=True)
    print(
        json.dumps(
            {
                "text": text.strip(),
                "load_seconds": round(load_seconds, 2),
                "generate_seconds": round(generate_seconds, 2),
                "new_tokens": int(len(new_tokens)),
                "prompt_tokens": prompt_tokens,
                "seconds_per_token": round(generate_seconds / max(len(new_tokens), 1), 2),
                "peak_vram_mb": vram_result.get("peak_vram_mb"),
                "compression": args.compression,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
