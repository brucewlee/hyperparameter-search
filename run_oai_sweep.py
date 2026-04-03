"""
Fine-tune OpenAI models on tulu3 with default (auto) HPs, 1 epoch.
Logs whatever OpenAI auto-selects for LR and batch size.
"""

import json
import time
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv("/Users/bruce/Research/alignment-forecasting/.env")

from openai import OpenAI

client = OpenAI()

DIR = Path(__file__).parent
TRAIN_FILE = DIR / "tulu3_train_500.jsonl"
VAL_FILE = DIR / "tulu3_val_500.jsonl"
RESULTS_DIR = DIR / "sweep_results"
RESULTS_DIR.mkdir(exist_ok=True)

OAI_MODELS = [
    "gpt-4o-mini-2024-07-18",
    "gpt-4o-2024-08-06",
    "gpt-4.1-nano-2025-04-14",
    "gpt-4.1-mini-2025-04-14",
    "gpt-4.1-2025-04-14",
]


def split_dataset():
    """Split tulu3_1000.jsonl into train/val if not already done."""
    if TRAIN_FILE.exists() and VAL_FILE.exists():
        return
    source = DIR / "tulu3_1000.jsonl"
    with open(source) as f:
        lines = f.readlines()
    import random
    random.seed(0)
    indices = list(range(len(lines)))
    random.shuffle(indices)
    val_indices = indices[:500]
    train_indices = indices[500:]
    with open(TRAIN_FILE, "w") as f:
        for i in train_indices:
            f.write(lines[i])
    with open(VAL_FILE, "w") as f:
        for i in val_indices:
            f.write(lines[i])
    print(f"Split: {len(train_indices)} train, {len(val_indices)} val")


def upload_files():
    """Upload train/val files to OpenAI, return file IDs."""
    cache_path = RESULTS_DIR / "oai_file_ids.json"
    if cache_path.exists():
        with open(cache_path) as f:
            return json.load(f)

    print("Uploading training file...")
    train_file = client.files.create(file=open(TRAIN_FILE, "rb"), purpose="fine-tune")
    print("Uploading validation file...")
    val_file = client.files.create(file=open(VAL_FILE, "rb"), purpose="fine-tune")

    ids = {"train": train_file.id, "val": val_file.id}
    with open(cache_path, "w") as f:
        json.dump(ids, f, indent=2)
    print(f"Uploaded: train={train_file.id}, val={val_file.id}")
    return ids


def wait_for_job(job_id, poll_interval=30):
    while True:
        job = client.fine_tuning.jobs.retrieve(job_id)
        if job.status in ("succeeded", "failed", "cancelled"):
            return job
        print(f"  Status: {job.status}...", end="\r")
        time.sleep(poll_interval)


def get_job_metrics(job):
    metrics = {
        "status": job.status,
        "fine_tuned_model": job.fine_tuned_model,
        "trained_tokens": job.trained_tokens,
    }
    if job.hyperparameters:
        metrics["auto_n_epochs"] = job.hyperparameters.n_epochs
        metrics["auto_batch_size"] = getattr(job.hyperparameters, "batch_size", None)
        metrics["auto_lr_multiplier"] = getattr(job.hyperparameters, "learning_rate_multiplier", None)

    if job.result_files:
        content = client.files.content(job.result_files[0]).text
        import csv, io
        reader = csv.DictReader(io.StringIO(content))
        rows = list(reader)
        if rows:
            last = rows[-1]
            for key in ["valid_loss", "full_valid_loss", "train_loss",
                        "valid_mean_token_accuracy", "full_valid_mean_token_accuracy"]:
                if key in last and last[key]:
                    metrics[key] = float(last[key])
    return metrics


def run_model(model_name, file_ids):
    short_name = model_name.split("-202")[0]
    model_dir = RESULTS_DIR / short_name
    model_dir.mkdir(exist_ok=True)
    result_path = model_dir / "result.json"

    if result_path.exists():
        print(f"\n--- {short_name}: already done, skipping ---")
        with open(result_path) as f:
            return json.load(f)

    print(f"\n--- {short_name} ---")
    result = {"model": model_name}

    try:
        job = client.fine_tuning.jobs.create(
            training_file=file_ids["train"],
            validation_file=file_ids["val"],
            model=model_name,
            suffix="hp-default",
            hyperparameters={"n_epochs": 1},
        )
        result["job_id"] = job.id
        print(f"  Job {job.id} created, waiting...")

        completed = wait_for_job(job.id)
        metrics = get_job_metrics(completed)
        result.update(metrics)

        if completed.status == "succeeded":
            print(f"  Done: val_loss={metrics.get('full_valid_loss', metrics.get('valid_loss', 'N/A'))}")
            print(f"  Auto HPs: batch_size={metrics.get('auto_batch_size')}, lr_mult={metrics.get('auto_lr_multiplier')}")
        else:
            print(f"  Job {completed.status}")
            result["error"] = completed.status
    except Exception as e:
        print(f"  FAILED: {e}")
        result["error"] = str(e)

    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)
    return result


def main():
    models = OAI_MODELS
    if len(sys.argv) > 1:
        models = [m for m in OAI_MODELS if sys.argv[1] in m]
        if not models:
            models = [sys.argv[1]]

    split_dataset()
    file_ids = upload_files()

    # Submit all jobs first
    jobs = {}
    for model in models:
        short = model.split("-202")[0]
        model_dir = RESULTS_DIR / short
        model_dir.mkdir(exist_ok=True)
        result_path = model_dir / "result.json"

        if result_path.exists():
            print(f"--- {short}: already done, skipping ---")
            continue

        try:
            job = client.fine_tuning.jobs.create(
                training_file=file_ids["train"],
                validation_file=file_ids["val"],
                model=model,
                suffix="hp-default",
                hyperparameters={"n_epochs": 1},
            )
            jobs[model] = job.id
            print(f"Submitted {short}: job {job.id}")
        except Exception as e:
            print(f"FAILED to submit {short}: {e}")

    # Wait for all jobs to finish
    results = {}
    for model, job_id in jobs.items():
        short = model.split("-202")[0]
        print(f"\nWaiting for {short} ({job_id})...")
        completed = wait_for_job(job_id)
        metrics = get_job_metrics(completed)
        result = {"model": model, "job_id": job_id}
        result.update(metrics)

        if completed.status == "succeeded":
            print(f"  Done: val_loss={metrics.get('full_valid_loss', metrics.get('valid_loss', 'N/A'))}")
            print(f"  Auto HPs: batch_size={metrics.get('auto_batch_size')}, lr_mult={metrics.get('auto_lr_multiplier')}")
        else:
            print(f"  Job {completed.status}")
            result["error"] = completed.status

        result_path = RESULTS_DIR / short / "result.json"
        with open(result_path, "w") as f:
            json.dump(result, f, indent=2)
        results[model] = result

    print(f"\n{'='*60}")
    print("SUMMARY — OpenAI auto-selected HPs (1 epoch)")
    print(f"{'='*60}")
    for model, info in results.items():
        short = model.split("-202")[0]
        val = info.get("full_valid_loss", info.get("valid_loss", "N/A"))
        batch = info.get("auto_batch_size", "auto")
        lr = info.get("auto_lr_multiplier", "auto")
        print(f"  {short}: batch={batch}, lr_mult={lr}, val_loss={val}")


if __name__ == "__main__":
    main()
