"""Time SmolVLM captions on one inspection image. Run from the repository root."""

import argparse
import hashlib
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import psutil
import torch
import transformers
from huggingface_hub import snapshot_download
from PIL import Image

from captioning.model import CaptioningLoader, generate_caption_text
from src.config import MemorySection, ModelSection

MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"
REVISION = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"
ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "case-studies/ice-cream/glaze-sample.png"
PROMPT = (
    "Describe the coating of this ice cream bar in one short sentence. "
    "Mention the location of any exposed filling. If unsure, say unsure."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=EXAMPLE)
    parser.add_argument("--model-dir", type=Path, help="Local snapshot of the SmolVLM model")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--memory-mib", type=int, default=3072)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.runs, args.threads, args.memory_mib) < 1:
        parser.error("--runs, --threads and --memory-mib must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment")

    with Image.open(args.image) as source:
        image = source.convert("RGB")
    checkpoint = args.model_dir or snapshot_download(
        MODEL_ID,
        revision=REVISION,
        allow_patterns=["*.json", "*.txt", "model.safetensors"],
        ignore_patterns=["onnx/*"],
        cache_dir=ROOT / ".cache/models",
    )
    weights = Path(checkpoint) / "model.safetensors"
    with weights.open("rb") as stream:
        checksum = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    torch.set_num_threads(args.threads)
    model = ModelSection(
        name=str(checkpoint),
        type="vlm-captioning",
        precision=args.precision,
        device=args.device,
        seed=42,
        cache_dir=ROOT / ".cache/models",
    )
    memory = MemorySection(
        memory_budget_mb=args.memory_mib, device_total_mb=psutil.virtual_memory().total // (1024**2)
    )
    loader = CaptioningLoader(model, memory)

    def sync():
        if args.device == "cuda":
            torch.cuda.synchronize()

    try:
        start = time.perf_counter()
        loader.load()
        sync()
        load_s = time.perf_counter() - start
        device = str(next(loader.model.parameters()).device)
        if device.split(":")[0] != args.device:
            raise RuntimeError(f"Unexpected model device: {device}")
        # One complete generation to warm caches before recording samples.
        print(f"Model loaded on {device}. Warming up…", file=sys.stderr, flush=True)
        generate_caption_text(loader, image, PROMPT, max_new_tokens=32)
        sync()
        samples = []
        for index in range(args.runs):
            print(f"Generation {index + 1}/{args.runs}", file=sys.stderr, flush=True)
            start = time.perf_counter()
            caption = generate_caption_text(loader, image, PROMPT, max_new_tokens=32)
            sync()
            elapsed_ms = (time.perf_counter() - start) * 1000
            if not caption:
                raise RuntimeError("The model generated an empty caption")
            samples.append({"latency_ms": round(elapsed_ms, 2), "caption": caption})
        report = {
            "image": args.image.name,
            "image_sha256": hashlib.sha256(args.image.read_bytes()).hexdigest(),
            "width": image.width,
            "height": image.height,
            "model_source": "local snapshot" if args.model_dir else MODEL_ID,
            "revision": None if args.model_dir else REVISION,
            "weights_sha256": checksum.hexdigest(),
            "prompt": PROMPT,
            "max_new_tokens": 32,
            "seed": 42,
            "device": device,
            "processor": torch.cuda.get_device_name()
            if args.device == "cuda"
            else platform.processor(),
            "precision": str(next(loader.model.parameters()).dtype),
            "threads": args.threads,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "warmup_runs": 1,
            "load_s": round(load_s, 3),
            "rss_after_runs_mib": round(psutil.Process().memory_info().rss / 1024**2, 1),
            "median_ms": statistics.median(row["latency_ms"] for row in samples),
            "samples": samples,
        }
    finally:
        loader.unload()
    result = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
