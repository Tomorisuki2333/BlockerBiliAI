#!/usr/bin/env python3
"""
Fine-tunes a compact Chinese encoder (BAAI/bge-small-zh-v1.5, ~24M params) on CUDA to classify
Bilibili "鱼八股" / AI-generated comments vs genuine human comments, exports FP32 ONNX,
quantizes linear layers to INT8 (~24 MB), verifies accuracy & CPU latency with ONNX Runtime,
and packages `yubagu_onnx_v1.zip` ready for 1-click import into 「屏蔽鱼八股」.
"""
import datetime
import json
import math
import os
import random
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

BASE_MODEL = os.environ.get("YUBAGU_BASE_MODEL", "BAAI/bge-small-zh-v1.5")
MAX_LEN = 192
BATCH_SIZE = 32
EPOCHS = 4
LR = 3e-5
WEIGHT_DECAY = 0.02
LABEL_SMOOTHING = 0.05
SEED = 20261218

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
BUILD_DIR = ROOT / "out"
RELEASE_ZIP = ROOT.parent / "release" / "yubagu_onnx_v1.zip"


def format_input(author: str, message: str) -> str:
    clean_author = (author or "").strip()
    clean_body = (message or "").strip()
    return f"账号：{clean_author}\n{clean_body}" if clean_author else clean_body


class CommentDataset(Dataset):
    def __init__(self, rows, tokenizer, is_train=False):
        rng = random.Random(SEED + (1 if is_train else 2))
        self.texts = []
        for r in rows:
            author = r.get("author", "")
            if is_train:
                # Prevent shortcut learning on author names (especially real samples filtered by fish-like names)
                if r.get("subtype") == "custom_real" or rng.random() < 0.8:
                    author = ""
            self.texts.append(format_input(author, r["message"]))
        self.labels = [int(r["label"]) for r in rows]
        self.subtypes = [r.get("subtype", "") for r in rows]
        self.enc = tokenizer(
            self.texts,
            truncation=True,
            max_length=MAX_LEN,
            padding=True,
            return_tensors="pt"
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {
            "input_ids": self.enc["input_ids"][idx],
            "attention_mask": self.enc["attention_mask"][idx],
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }
        if "token_type_ids" in self.enc:
            item["token_type_ids"] = self.enc["token_type_ids"][idx]
        return item


def load_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate_torch(model, loader, device):
    model.eval()
    tp = fp = tn = fn = 0
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits
            preds = logits.argmax(dim=-1)
            tp += int(((preds == 1) & (labels == 1)).sum())
            fp += int(((preds == 1) & (labels == 0)).sum())
            tn += int(((preds == 0) & (labels == 0)).sum())
            fn += int(((preds == 0) & (labels == 1)).sum())
    total = max(1, tp + fp + tn + fn)
    acc = (tp + tn) / total
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {"acc": acc, "prec": prec, "rec": rec, "f1": f1, "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def softmax_pos(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=-1, keepdims=True)
    e = np.exp(logits - m)
    return (e[:, 1] / np.sum(e, axis=-1)).astype(np.float32)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"Base encoder: {BASE_MODEL}")

    train_rows = load_jsonl(DATA_DIR / "train.jsonl")
    val_rows = load_jsonl(DATA_DIR / "val.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=2)
    model.to(device)

    train_ds = CommentDataset(train_rows, tokenizer, is_train=True)
    val_ds = CommentDataset(val_rows, tokenizer, is_train=False)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    best_f1 = -1.0
    best_state = None
    t_start = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            logits = model(**batch).logits
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += loss.item()

        metrics = evaluate_torch(model, val_loader, device)
        print(
            f"Epoch {epoch}/{EPOCHS} | loss={running_loss / len(train_loader):.4f} "
            f"| val_acc={metrics['acc']:.4f} prec={metrics['prec']:.4f} "
            f"rec={metrics['rec']:.4f} f1={metrics['f1']:.4f} (fp={metrics['fp']}, fn={metrics['fn']})"
        )
        if metrics["f1"] >= best_f1:
            best_f1 = metrics["f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    print(f"Training completed in {time.time() - t_start:.1f}s (best_val_f1={best_f1:.4f})")
    model.load_state_dict(best_state)
    model.eval().cpu()

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    fp32_path = BUILD_DIR / "model_fp32.onnx"
    int8_path = BUILD_DIR / "model_int8.onnx"
    vocab_path = BUILD_DIR / "vocab.txt"

    # Save vocab.txt deterministically ordered by token ID (works across transformers v4 & v5)
    vocab_map = tokenizer.get_vocab()
    max_id = max(vocab_map.values())
    id_to_tok = [f"[unused{i}]" for i in range(max_id + 1)]
    for tok, idx in vocab_map.items():
        id_to_tok[idx] = tok
    vocab_path.write_text("\n".join(id_to_tok) + "\n", encoding="utf-8")
    assert vocab_path.is_file(), f"vocab.txt not exported to {vocab_path}"

    # Export ONNX (opset 17, legacy dynamo=False path for rock-solid Android ORT compatibility)
    dummy = tokenizer(
        ["账号：测试\n这是一条测试评论"],
        return_tensors="pt",
        max_length=32,
        padding="max_length",
        truncation=True
    )
    input_names = ["input_ids", "attention_mask"]
    dummy_args = (dummy["input_ids"], dummy["attention_mask"])
    dynamic_axes = {
        "input_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
        "logits": {0: "batch"}
    }
    if "token_type_ids" in dummy:
        input_names.append("token_type_ids")
        dummy_args = dummy_args + (dummy["token_type_ids"],)
        dynamic_axes["token_type_ids"] = {0: "batch", 1: "seq"}

    export_kwargs = dict(
        input_names=input_names,
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(model, dummy_args, str(fp32_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy_args, str(fp32_path), **export_kwargs)

    # Ensure single self-contained ONNX file (inline external data if any)
    onnx_model = onnx.load(str(fp32_path))
    onnx.save_model(onnx_model, str(fp32_path), save_as_external_data=False)

    # Dynamic UINT8 quantization of MatMul / Gemm / Gather (compresses 41MB FP32 embedding table -> ~10MB)
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm", "Gather"]
    )

    fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
    int8_mb = int8_path.stat().st_size / (1024 * 1024)
    print(f"Exported ONNX: FP32={fp32_mb:.2f} MB -> INT8={int8_mb:.2f} MB")

    # Verify INT8 ONNX model accuracy & latency on CPU
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(int8_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    sess_inputs = {i.name for i in sess.get_inputs()}

    val_texts = [format_input(r.get("author", ""), r["message"]) for r in val_rows]
    val_labels = np.array([int(r["label"]) for r in val_rows])
    all_probs = []
    t_inf0 = time.time()
    for i in range(0, len(val_texts), 32):
        chunk = val_texts[i:i + 32]
        enc = tokenizer(chunk, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="np")
        feed = {k: enc[k].astype(np.int64) for k in enc if k in sess_inputs}
        logits = sess.run(["logits"], feed)[0]
        all_probs.append(softmax_pos(logits))
    inf_ms_per_item = (time.time() - t_inf0) * 1000.0 / len(val_texts)
    probs = np.concatenate(all_probs)
    preds = (probs >= 0.65).astype(int)

    tp = int(((preds == 1) & (val_labels == 1)).sum())
    fp = int(((preds == 1) & (val_labels == 0)).sum())
    tn = int(((preds == 0) & (val_labels == 0)).sum())
    fn = int(((preds == 0) & (val_labels == 1)).sum())
    acc = (tp + tn) / len(val_labels)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    hard_neg_mask = np.array([r.get("subtype") == "human_hard_long" for r in val_rows])
    hard_neg_fp = int((preds[hard_neg_mask] == 1).sum())
    hard_neg_total = int(hard_neg_mask.sum())

    print(
        f"INT8 ONNX Val @0.65 | acc={acc:.4f} prec={prec:.4f} rec={rec:.4f} f1={f1:.4f} "
        f"| hard_neg_fp={hard_neg_fp}/{hard_neg_total} | cpu_latency={inf_ms_per_item:.2f} ms/comment"
    )

    # Sanity probe on hand-crafted unseen real-world cases
    probes = [
        ("bili_4829103", "看完深有感触，这其实不是简单的内耗，而是当代人渴望情绪价值的体现——看似佛系，实则清醒。你怎么看？", 1),
        ("温暖随笔", "其实很多人都在忙碌中忘了慢下来，多一份理解与温柔，世界或许就会变得不一样。", 1),
        ("大肥鱼一号", "主人今天也要开心呀，本鲸给你点赞啦！", 1),
        ("普通路人", "04:20那里笑死我了 说白了其实就是导演偷懒——不过后面转折还是挺舒服的", 0),
        ("修电脑的老王", "内存超频别盲目拉频率，6000C30同步模式比7200分频延迟低多了，跑完TM5零报错再日常用。", 0),
        ("厨房小白", "清蒸鲈鱼一定要水开再放进去蒸8分钟，关火焖两分钟，倒掉盘里的汤再淋热油。", 0),
    ]
    print("--- Unseen Sanity Probes ---")
    for author, msg, expected in probes:
        enc = tokenizer([format_input(author, msg)], truncation=True, max_length=MAX_LEN, return_tensors="np")
        feed = {k: enc[k].astype(np.int64) for k in enc if k in sess_inputs}
        p = float(softmax_pos(sess.run(["logits"], feed)[0])[0])
        print(f"  expected={expected} prob={p:.3f} | {author}: {msg[:38]}...")

    # Package 1-click importable ZIP for 「屏蔽鱼八股」
    meta = {
        "name": "yubagu-bge-small-zh-int8",
        "version": "1.0",
        "backbone": BASE_MODEL,
        "quantization": "INT8 dynamic (MatMul/Gemm)",
        "max_length": MAX_LEN,
        "val_f1": round(f1, 4),
        "val_acc": round(acc, 4),
        "hard_neg_fp": f"{hard_neg_fp}/{hard_neg_total}",
        "built_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    }
    meta_path = BUILD_DIR / "meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    RELEASE_ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(RELEASE_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.write(int8_path, arcname="model_int8.onnx")
        zf.write(vocab_path, arcname="vocab.txt")
        zf.write(meta_path, arcname="meta.json")

    zip_mb = RELEASE_ZIP.stat().st_size / (1024 * 1024)
    print(f"Packaged mobile model bundle: {RELEASE_ZIP} ({zip_mb:.2f} MB)")


if __name__ == "__main__":
    main()
