"""
Additional sweep with batch_size=32 for all Tinker models.
Run concurrently with the batch_size=128 sweep.
"""

import json
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv("/Users/bruce/Research/alignment-forecasting/.env")

from tinker_cookbook.recipes.chat_sl import train as train_module
from tinker_cookbook.recipes.chat_sl.train import CLIConfig, cli_main
from tinker_cookbook.supervised.data import FromConversationFileBuilder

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
DATASET = str(DIR / "tulu3_1000.jsonl")
RESULTS_DIR = DIR / "sweep_results"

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
BATCH_SIZE = 32


def read_all_metrics(log_path):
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
    print(f"Sweeping (batch=32): {model_name}")
    print(f"{'='*60}")

    for lr in LEARNING_RATES:
        for rank in LORA_RANKS:
            run_name = f"lr={lr:.0e}_rank={rank}_batch=32"
            log_path = str(model_dir / run_name)
            result = {"model": model_name, "learning_rate": lr, "lora_rank": rank, "batch_size": BATCH_SIZE}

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
                    batch_size=BATCH_SIZE,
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

    results_path = model_dir / "results_batch32.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    scored = [r for r in results if "test/nll" in r]
    if scored:
        best = min(scored, key=lambda r: r["test/nll"])
        print(f"\nBest (batch=32) for {short_name}: lr={best['learning_rate']:.0e}, rank={best['lora_rank']}, test/nll={best['test/nll']:.4f}")


def main():
    models = TINKER_MODELS
    if len(sys.argv) > 1:
        models = [sys.argv[1]]

    for model in models:
        try:
            sweep_model(model)
        except Exception as e:
            print(f"FAILED {model}: {e}")


if __name__ == "__main__":
    main()
