"""
HP sweep for Tinker models on tulu3_1000.jsonl (500 train + 500 val)
- Picks best HP per model by validation NLL
- Saves all results to ./sweep_results/
"""

import json
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv("/Users/bruce/Research/alignment-forecasting/.env")

from tinker_cookbook.recipes.chat_sl import train as train_module
from tinker_cookbook.recipes.chat_sl.train import CLIConfig, cli_main
from tinker_cookbook.supervised.data import FromConversationFileBuilder

# Patch get_dataset_builder to pass test_size=500 for JSONL files
_original_get_dataset_builder = train_module.get_dataset_builder
def _patched_get_dataset_builder(dataset, *args, **kwargs):
    builder = _original_get_dataset_builder(dataset, *args, **kwargs)
    if isinstance(builder, FromConversationFileBuilder):
        builder = FromConversationFileBuilder(
            common_config=builder.common_config,
            file_path=builder.file_path,
            test_size=500,
        )
    return builder
train_module.get_dataset_builder = _patched_get_dataset_builder

DIR = Path(__file__).parent
DATASET = str(DIR / "tulu3_1000.jsonl")  # 500 train + 500 val (via patched test_size)
RESULTS_DIR = DIR / "sweep_results"
RESULTS_DIR.mkdir(exist_ok=True)

TINKER_MODELS = [
    "Qwen/Qwen3-4B-Instruct-2507",
    "meta-llama/Llama-3.1-8B-Instruct",
    "Qwen/Qwen3-8B",
    "meta-llama/Llama-3.3-70B-Instruct",
    "Qwen/Qwen3-30B-A3B",
    "Qwen/Qwen3-32B",
    "deepseek-ai/DeepSeek-V3.1",
]

LEARNING_RATES = [3e-5, 1e-4, 3e-4, 1e-3, 3e-3]
LORA_RANKS = [16, 64]


def read_all_metrics(log_path):
    """Read all metrics from metrics.jsonl and return the last entry."""
    metrics_path = Path(log_path) / "metrics.jsonl"
    if not metrics_path.exists():
        return {}
    with open(metrics_path) as f:
        lines = f.readlines()
    if not lines:
        return {}
    return json.loads(lines[-1])


def sweep_model(model_name):
    short_name = model_name.split("/")[-1]
    model_dir = RESULTS_DIR / short_name
    model_dir.mkdir(exist_ok=True)
    results = []

    print(f"\n{'='*60}")
    print(f"Sweeping: {model_name}")
    print(f"Grid: {len(LEARNING_RATES)} LRs x {len(LORA_RANKS)} ranks = {len(LEARNING_RATES) * len(LORA_RANKS)} runs")
    print(f"{'='*60}")

    for lr in LEARNING_RATES:
        for rank in LORA_RANKS:
            run_name = f"lr={lr:.0e}_rank={rank}"
            log_path = str(model_dir / run_name)
            result = {"model": model_name, "learning_rate": lr, "lora_rank": rank}

            # Skip if already completed
            metrics = read_all_metrics(log_path)
            if metrics.get("progress", 0) >= 0.98:
                result.update(metrics)
                results.append(result)
                print(f"\n--- {run_name}: already done, skipping ---")
                continue

            print(f"\n--- {run_name} ---")
            try:
                config = CLIConfig(
                    model_name=model_name,
                    dataset=DATASET,
                    batch_size=128,
                    log_path=log_path,
                    learning_rate=lr,
                    lora_rank=rank,
                    eval_every=1,
                    behavior_if_log_dir_exists="delete",
                )
                cli_main(config)
            except Exception as e:
                print(f"  FAILED: {e}")
                result["error"] = str(e)

            metrics = read_all_metrics(log_path)
            if metrics:
                result.update(metrics)

            results.append(result)

    # Save results
    results_path = model_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    # Find best by validation NLL
    scored = [r for r in results if "test/nll" in r]
    if not scored:
        scored = [r for r in results if "train_mean_nll" in r and "error" not in r]
        metric_key = "train_mean_nll"
    else:
        metric_key = "test/nll"

    if scored:
        best = min(scored, key=lambda r: r.get(metric_key, 999))
        best_path = model_dir / "best.json"
        with open(best_path, "w") as f:
            json.dump(best, f, indent=2)
        print(f"\nBest for {short_name}: lr={best['learning_rate']:.0e}, rank={best['lora_rank']}, {metric_key}={best[metric_key]:.4f}")

    return results


def main():
    models = TINKER_MODELS
    if len(sys.argv) > 1:
        models = [sys.argv[1]]

    for model in models:
        try:
            sweep_model(model)
        except Exception as e:
            print(f"FAILED {model}: {e}")

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for model in models:
        short = model.split("/")[-1]
        best_path = RESULTS_DIR / short / "best.json"
        if best_path.exists():
            with open(best_path) as f:
                info = json.load(f)
            metric_key = "test/nll" if "test/nll" in info else "train_mean_nll"
            print(f"  {short}: lr={info['learning_rate']:.0e}, rank={info['lora_rank']}, {metric_key}={info[metric_key]:.4f}")


if __name__ == "__main__":
    main()
