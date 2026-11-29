#!/usr/bin/env python3
"""
Cross-Platform Benchmark Runner for LiquidAI LFM3-Omni-2B
Focused on llama.cpp / GGML (GPU & CPU execution).
"""

import os
import time
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional

try:
    from lfm3_inference_engines.engines.llamacpp_engine import LlamaCppInferenceEngine
except ImportError:
    from engines.llamacpp_engine import LlamaCppInferenceEngine

ENGINE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ENGINE_DIR.parent


def format_row(cols, widths):
    return " | ".join(f"{str(c):<{w}}" for c, w in zip(cols, widths))


def print_table(headers: List[str], rows: List[List[Any]]):
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))

    separator = "-+-".join("-" * w for w in widths)
    print(format_row(headers, widths))
    print(separator)
    for row in rows:
        print(format_row(row, widths))


class UnifiedBenchmarkRunner:
    def __init__(self, output_dir: Optional[str] = None):
        self.output_dir = str(output_dir or (ENGINE_DIR / "results"))
        os.makedirs(self.output_dir, exist_ok=True)
        self.results: List[Dict[str, Any]] = []

    def log_result(self, engine: str, device: str, precision: str, prefill_tps: float, decode_tps: float, latency: float, notes: str = ""):
        entry = {
            "engine": engine,
            "device": device,
            "precision": precision,
            "prefill_tokens_per_sec": round(prefill_tps, 2) if prefill_tps else 0.0,
            "decode_tokens_per_sec": round(decode_tps, 2) if decode_tps else 0.0,
            "latency_sec": round(latency, 3) if latency else 0.0,
            "notes": notes,
            "timestamp": time.time()
        }
        self.results.append(entry)
        return entry

    def generate_report(self, filename: str = "benchmark_summary.json"):
        json_path = os.path.join(self.output_dir, filename)
        with open(json_path, "w") as f:
            json.dump(self.results, f, indent=2)

        md_path = os.path.join(self.output_dir, "benchmark_report.md")
        with open(md_path, "w") as f:
            f.write("# Empirical Performance Benchmark: LiquidAI LFM3-Omni-2B (llama.cpp)\n\n")
            f.write("| Rank | Engine | Target Device | Precision | Prefill (T/s) | Decode (T/s) | Latency (s) | Notes |\n")
            f.write("| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |\n")
            for rank, r in enumerate(sorted(self.results, key=lambda x: x["decode_tokens_per_sec"], reverse=True), start=1):
                f.write(f"| **#{rank}** | {r['engine']} | {r['device']} | {r['precision']} | {r['prefill_tokens_per_sec']:.1f} | **{r['decode_tokens_per_sec']:.1f}** | {r['latency_sec']:.2f}s | {r['notes']} |\n")
            f.write("\n")

        headers = ["Rank", "Engine", "Target Device", "Precision", "Prefill (T/s)", "Decode (T/s)", "Latency (s)", "Notes"]
        rows = []
        for rank, r in enumerate(sorted(self.results, key=lambda x: x["decode_tokens_per_sec"], reverse=True), start=1):
            rows.append([
                f"#{rank}",
                r["engine"],
                r["device"],
                r["precision"],
                f"{r['prefill_tokens_per_sec']:.1f}",
                f"{r['decode_tokens_per_sec']:.1f}",
                f"{r['latency_sec']:.2f}",
                r["notes"]
            ])

        print("\n" + "=" * 90)
        print("          LIQUIDAI LFM3-OMNI-2B LLAMA.CPP BENCHMARK SUMMARY")
        print("=" * 90)
        print_table(headers, rows)
        print("=" * 90 + "\n")
        print(f"[INFO] Summary written to: {json_path}")
        print(f"[INFO] Markdown report written to: {md_path}\n")


def run_full_evaluation(
    model_path: str,
    prompt: str,
    max_tokens: int,
    runs: int,
    dry_run: bool = False,
    mmproj_path: Optional[str] = None,
    output_dir: Optional[str] = None,
):
    runner = UnifiedBenchmarkRunner(output_dir=output_dir or str(ENGINE_DIR / "results"))

    # 1. llama.cpp GPU Offload
    print("\n>>> [1/2] Benchmarking llama.cpp on GPU...")
    llama_gpu = LlamaCppInferenceEngine(dry_run=bool(dry_run))
    llama_gpu.load(model_path, n_gpu_layers=99, mmproj_path=mmproj_path or None)
    res_llama_gpu = llama_gpu.benchmark(prompt, num_runs=runs, max_new_tokens=max_tokens)
    runner.log_result(
        engine="llama.cpp / GGML",
        device=llama_gpu.device_name,
        precision=llama_gpu.precision,
        prefill_tps=res_llama_gpu["summary"]["prefill_tokens_per_sec"]["mean"],
        decode_tps=res_llama_gpu["summary"]["decode_tokens_per_sec"]["mean"],
        latency=res_llama_gpu["summary"]["total_latency_sec"]["mean"],
        notes="Hardware GPU offload"
    )

    # 2. llama.cpp CPU
    print("\n>>> [2/2] Benchmarking llama.cpp on CPU...")
    llama_cpu = LlamaCppInferenceEngine(dry_run=bool(dry_run))
    llama_cpu.load(model_path, n_gpu_layers=0, mmproj_path=mmproj_path or None)
    res_llama_cpu = llama_cpu.benchmark(prompt, num_runs=runs, max_new_tokens=max_tokens)
    runner.log_result(
        engine="llama.cpp / GGML",
        device=llama_cpu.device_name,
        precision=llama_cpu.precision,
        prefill_tps=res_llama_cpu["summary"]["prefill_tokens_per_sec"]["mean"],
        decode_tps=res_llama_cpu["summary"]["decode_tokens_per_sec"]["mean"],
        latency=res_llama_cpu["summary"]["total_latency_sec"]["mean"],
        notes="Multi-threaded CPU execution"
    )

    runner.generate_report()


def main():
    default_models_dir = PROJECT_ROOT / "models" / "LFM3-Omni-2B-GGUF"
    parser = argparse.ArgumentParser(description="llama.cpp Benchmark Runner for LiquidAI LFM3-Omni-2B")
    parser.add_argument("--model-path", default=str(default_models_dir), help="Path to Omni GGUF model file or folder")
    parser.add_argument(
        "--mmproj",
        default=str(default_models_dir / "mmproj-LFM3-Omni-2B-Q4_K_M.gguf"),
        help="Path to multimodal projector",
    )
    parser.add_argument("--output-dir", default=str(ENGINE_DIR / "results"), help="Output directory for JSON/Markdown reports")
    parser.add_argument("--prompt", default="Describe this scene and summarize the audio.", help="Benchmark prompt")
    parser.add_argument("--max-tokens", type=int, default=64, help="Tokens to generate")
    parser.add_argument("--runs", type=int, default=3, help="Benchmark iterations")
    parser.add_argument("--dry-run", action="store_true", help="Execute simulation mode")
    args = parser.parse_args()

    run_full_evaluation(
        model_path=args.model_path,
        prompt=args.prompt,
        max_tokens=args.max_tokens,
        runs=args.runs,
        dry_run=args.dry_run,
        mmproj_path=args.mmproj,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
