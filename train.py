"""Fine-tune T5-small and evaluate a fixed, story-disjoint FairytaleQA subset."""

from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import random

import matplotlib
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq

from data import DATASET_REVISION, SOURCE_COUNTS, SOURCE_SHA256, prepare_data, select_subset
from scoring import score_answer

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parent
MODEL = "google-t5/t5-small"
MODEL_REVISION = "df1b051c49625cf57a3d0d8d3863ed4d13564fe4"
SPLITS = {"train": (256, 42), "valid": (64, 43), "test": (64, 44)}
SEED = 42
EPOCHS = 2
TRAIN_BATCH = 4
EVAL_BATCH = 8
MAX_INPUT = 256
MAX_TARGET = 32
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
THREADS = 4


def encode_split(tokenizer, rows):
    inputs = tokenizer(
        [f"question: {row['question']} context: {row['content']}" for row in rows],
        verbose=False,
    )
    targets = tokenizer(text_target=[row["answers"][0] for row in rows], verbose=False)
    features = [
        {
            "input_ids": ids[:MAX_INPUT],
            "attention_mask": mask[:MAX_INPUT],
            "labels": labels[:MAX_TARGET],
        }
        for ids, mask, labels in zip(
            inputs["input_ids"], inputs["attention_mask"], targets["input_ids"], strict=True
        )
    ]
    # Retain the EOS produced by T5's tokenizer on truncated sequences.
    for feature in features:
        feature["input_ids"][-1] = tokenizer.eos_token_id
        feature["labels"][-1] = tokenizer.eos_token_id
    return features, {
        "input_truncated": sum(len(ids) > MAX_INPUT for ids in inputs["input_ids"]),
        "first_reference_truncated": sum(len(ids) > MAX_TARGET for ids in targets["input_ids"]),
    }


def token_nll(model, collate, rows, batch_size, optimizer=None, generator=None):
    training = optimizer is not None
    model.train(training)
    order = torch.randperm(len(rows), generator=generator).tolist() if training else range(len(rows))
    total_loss = 0.0
    total_tokens = 0
    with torch.set_grad_enabled(training):
        for start in range(0, len(rows), batch_size):
            batch = collate([rows[i] for i in order[start : start + batch_size]])
            if training:
                optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            loss_value = loss.item()
            if not math.isfinite(loss_value) or loss_value <= 0:
                raise RuntimeError(f"Expected a finite positive loss, got {loss_value}")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP, error_if_nonfinite=True)
                optimizer.step()
            tokens = batch["labels"].ne(-100).sum().item()
            total_loss += loss_value * tokens
            total_tokens += tokens
    return total_loss / total_tokens


@torch.inference_mode()
def generate_answers(model, tokenizer, rows):
    model.eval()
    answers = []
    for start in range(0, len(rows), EVAL_BATCH):
        features = [
            {key: row[key] for key in ("input_ids", "attention_mask")}
            for row in rows[start : start + EVAL_BATCH]
        ]
        batch = tokenizer.pad(features, return_tensors="pt")
        generated = model.generate(
            **batch, max_new_tokens=MAX_TARGET, do_sample=False, num_beams=1
        )
        answers.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
    return answers


def evaluate(rows, baseline_answers, fine_tuned_answers):
    predictions = []
    for row, baseline, fine_tuned in zip(rows, baseline_answers, fine_tuned_answers, strict=True):
        predictions.append({
            "source_index": row["source_index"],
            "story_name": row["story_name"],
            "question_sha256": sha256(row["question"].encode()).hexdigest(),
            "baseline_prediction": baseline,
            "fine_tuned_prediction": fine_tuned,
            "baseline_scores": score_answer(baseline, row["answers"]),
            "fine_tuned_scores": score_answer(fine_tuned, row["answers"]),
        })
    scores = {
        method: {
            metric: sum(row[f"{method}_scores"][metric] for row in predictions) / len(predictions)
            for metric in ("exact_match", "f1")
        }
        for method in ("baseline", "fine_tuned")
    }
    return predictions, scores


def save_plot(destination, curve):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([point["epoch"] for point in curve], [point["validation_nll"] for point in curve],
            marker="o", label="Validation")
    ax.plot([point["epoch"] for point in curve[1:]], [point["train_nll"] for point in curve[1:]],
            marker="o", label="Training")
    ax.set(xlabel="Epoch", ylabel="Token-weighted NLL", xticks=range(EPOCHS + 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    generator = torch.Generator().manual_seed(SEED)

    print("Preparing the pinned FairytaleQA splits.", flush=True)
    source = prepare_data(ROOT / "data")
    selected = {
        split: select_subset(source[split], limit, seed)
        for split, (limit, seed) in SPLITS.items()
    }
    for split, (limit, _) in SPLITS.items():
        if len(selected[split]) != limit:
            raise RuntimeError(f"Expected {limit} selected {split} examples, got {len(selected[split])}")
    stories = {split: {row["story_name"] for row in rows} for split, rows in selected.items()}
    overlap = {
        f"{left}_{right}": len(stories[left] & stories[right])
        for left, right in (("train", "valid"), ("train", "test"), ("valid", "test"))
    }
    if any(overlap.values()):
        raise RuntimeError(f"Story overlap across selected splits: {overlap}")

    print("Loading the pinned T5-small checkpoint on CPU.", flush=True)
    hub_options = {"revision": MODEL_REVISION, "cache_dir": ROOT / ".cache" / "huggingface",
                   "token": False, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=False, legacy=True, **hub_options)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, use_safetensors=True, **hub_options)
    collate = DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100)
    encoded, truncation = {}, {}
    for split, rows in selected.items():
        encoded[split], truncation[split] = encode_split(tokenizer, rows)

    print("Recording baseline validation loss and test predictions.", flush=True)
    baseline_nll = token_nll(model, collate, encoded["valid"], EVAL_BATCH)
    baseline_answers = generate_answers(model, tokenizer, encoded["test"])
    curve = [{"epoch": 0, "validation_nll": baseline_nll}]

    attention_query = model.encoder.block[0].layer[0].SelfAttention.q.weight
    initial_query = attention_query.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    best_nll = math.inf
    for epoch in range(1, EPOCHS + 1):
        train_nll = token_nll(model, collate, encoded["train"], TRAIN_BATCH, optimizer, generator)
        validation_nll = token_nll(model, collate, encoded["valid"], EVAL_BATCH)
        curve.append({"epoch": epoch, "train_nll": train_nll, "validation_nll": validation_nll})
        print(f"Epoch {epoch}/{EPOCHS}  train NLL {train_nll:.4f}  validation NLL {validation_nll:.4f}",
              flush=True)
        if validation_nll < best_nll:
            best_nll = validation_nll
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    update_l2 = torch.linalg.vector_norm(attention_query.detach() - initial_query).item()
    if not math.isfinite(update_l2) or update_l2 <= 0:
        raise RuntimeError(f"Expected the chosen checkpoint to update the attention weight, got {update_l2}")

    print(f"Saving epoch {best_epoch} and generating its test predictions.", flush=True)
    checkpoint = ROOT / "checkpoints" / "best"
    model.save_pretrained(checkpoint, safe_serialization=True)
    tokenizer.save_pretrained(checkpoint)
    fine_tuned_answers = generate_answers(model, tokenizer, encoded["test"])
    predictions, scores = evaluate(selected["test"], baseline_answers, fine_tuned_answers)

    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    metrics = {
        "scope": "CPU-limited subset demonstration",
        "dataset_revision": DATASET_REVISION,
        "source_sha256": SOURCE_SHA256,
        "source_counts": SOURCE_COUNTS,
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "splits": {
            split: {
                "seed": seed,
                "count": len(selected[split]),
                "story_count": len(stories[split]),
                "reference_counts": sorted({len(row["answers"]) for row in selected[split]}),
                "source_indices": [row["source_index"] for row in selected[split]],
                **truncation[split],
            }
            for split, (_, seed) in SPLITS.items()
        },
        "story_overlap": overlap,
        "hyperparameters": {
            "seed": SEED, "cpu_threads": THREADS, "deterministic_algorithms": True,
            "device": "cpu", "epochs": EPOCHS, "train_batch_size": TRAIN_BATCH,
            "eval_batch_size": EVAL_BATCH, "optimizer": "AdamW", "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY, "gradient_clip_norm": GRAD_CLIP,
            "max_input_tokens": MAX_INPUT, "max_target_tokens": MAX_TARGET,
            "max_new_tokens": MAX_TARGET, "do_sample": False, "num_beams": 1,
        },
        "best_epoch": best_epoch,
        "loss_curve": curve,
        "test_scores": scores,
        "attention_query_update_l2": update_l2,
    }
    (results / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with (results / "predictions.jsonl").open("w", encoding="utf-8") as file:
        for row in predictions:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    save_plot(results / "training-loss.png", curve)
    print(json.dumps({"best_epoch": best_epoch, "test_scores": scores,
                      "attention_query_update_l2": update_l2}, indent=2), flush=True)
    print(f"Results written to {results}", flush=True)


if __name__ == "__main__":
    main()
