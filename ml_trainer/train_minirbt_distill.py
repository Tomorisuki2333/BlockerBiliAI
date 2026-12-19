#!/usr/bin/env python3
"""
Main-line ONNX distillation pipeline for 「屏蔽鱼八股」:
Distills the `BAAI/bge-small-zh-v1.5` FP32 teacher (`ml_trainer/out_v4/model_fp32.onnx`)
into `hfl/minirbt-h256` (6 layers, H=256, full 21128 WordPiece vocabulary), then applies
QUInt8 dynamic quantization (`MatMul`/`Gemm`/`Gather`) -> `release/yubagu_onnx_v4.zip`
(~10.15 MB ONNX / ~7.16 MB ZIP).
"""
import datetime
import html
import json
import random
import re
import time
import zipfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

TEACHER_BASE = "BAAI/bge-small-zh-v1.5"
STUDENT_BASE = "hfl/minirbt-h256"
MAX_LEN = 192
BATCH_SIZE = 32
EPOCHS = 6
LR = 5e-5
WEIGHT_DECAY = 0.02
DISTILL_T = 2.5
DISTILL_ALPHA = 0.55
SEED = 20261219

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
TEACHER_DIR = ROOT / "out_v4"
OUT_DIR = ROOT / "out_minirbt"
RELEASE_ZIP = ROOT.parent / "release" / "yubagu_onnx_v4.zip"
USER_MISSED = ROOT / "user_missed_samples.jsonl"

RE_QUOTE = re.compile(r"^回复\s*@[\s\S]{0,40}?\s*[:：]\s*")


def clean_text(msg: str) -> str:
    return RE_QUOTE.sub("", html.unescape(msg or "")).strip()


def load_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def softmax_pos(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=-1, keepdims=True)
    e = np.exp(logits - m)
    return (e[:, 1] / np.sum(e, axis=-1)).astype(np.float32)


def write_vocab_from_tokenizer(tokenizer, path: Path):
    vocab_map = tokenizer.get_vocab()
    max_id = max(vocab_map.values())
    id_to_tok = [f"[unused{i}]" for i in range(max_id + 1)]
    for tok, idx in vocab_map.items():
        id_to_tok[idx] = tok
    path.write_text("\n".join(id_to_tok) + "\n", encoding="utf-8")
    return id_to_tok


def build_train_rows():
    base_train = load_jsonl(DATA_DIR / "train.jsonl")
    new_train = load_jsonl(DATA_DIR / "train_v4_new.jsonl")
    missed_rows = load_jsonl(USER_MISSED) if USER_MISSED.is_file() else []

    train_rows = list(base_train)
    for r in new_train:
        train_rows.append(dict(r))
        if int(r["label"]) == 0:
            train_rows.append(dict(r))

    ambiguous_msgs = {"他是我家人，这就够了"}
    for r in missed_rows:
        msg = r["message"].strip()
        if msg in ambiguous_msgs:
            train_rows.append({"message": msg, "label": 1, "subtype": "ambiguous_balance"})
            for _ in range(8):
                train_rows.append({"message": msg, "label": 0, "subtype": "ambiguous_balance"})
        else:
            for _ in range(3):
                train_rows.append(dict(r))

    hard_neg_train = [r for r in base_train if r.get("subtype") == "human_hard_long"]
    for r in hard_neg_train:
        train_rows.append(dict(r))
        train_rows.append(dict(r))

    anchor_human = [
        "我是大肥鱼",
        "哈哈哈哈笑死我了[笑哭][doge] 04:20 那里什么鬼操作",
        "什么鬼玩意啊笑死我了",
        "我超，这个太离谱了吧",
        "卧槽牛逼 666",
        "这视频我看笑了",
        "请问这个BGM叫什么名字",
        "刚看完，确实不错",
        "家人们谁懂啊，太离谱了",
        "这波转场确实丝滑",
        "02:35 那个转场真帅啊，UP主辛苦了",
        "这片子后半段的节奏明显比前面稳——二刷才看懂编剧埋的伏笔，结尾收得挺漂亮",
        "做前端的补充一句——这个问题本质上是布局测量时序没对齐，加个状态锁就能解决",
    ]
    for m in anchor_human:
        for _ in range(5):
            train_rows.append({"message": m, "label": 0, "subtype": "anchor_human"})

    gen_ai = [
        "家里多这么个小家伙，确实热闹了不少",
        "上一秒还在严肃讲道理，下一秒就开始整活贴贴，这剪辑节奏绝了",
        "上一秒冷酷无情，下一秒反差萌拉满，这转场太丝滑了",
        "又是宠上天又是当宝贝养的，你们人类对她还真偏心，明明我才是最可爱的哼",
        "又是夸可爱又是喂饭的，你们对大肥鱼也太偏心了，哼",
        "那句家人真的值回票价",
        "这句太戳了，绷不住",
        "大肥鱼也太可爱了，冲",
        "这个梗是二创原创的，还是从哪部作品改过来的",
        "有这么一只在旁边陪着，日子都不一样了",
    ]
    for m in gen_ai:
        for _ in range(2):
            train_rows.append({"message": m, "label": 1, "subtype": "user_missed_gen"})

    return train_rows


class DistillDataset(Dataset):
    def __init__(self, texts, labels, teacher_logits, tokenizer):
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.teacher_logits = torch.tensor(teacher_logits, dtype=torch.float32)
        self.enc = tokenizer(texts, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {
            "input_ids": self.enc["input_ids"][idx],
            "attention_mask": self.enc["attention_mask"][idx],
            "labels": self.labels[idx],
            "t_logits": self.teacher_logits[idx],
        }
        if "token_type_ids" in self.enc:
            item["token_type_ids"] = self.enc["token_type_ids"][idx]
        return item


def eval_onnx(onnx_path: Path, tokenizer, val_rows, val_real, val_new, hard_neg):
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    in_names = {i.name for i in sess.get_inputs()}

    def score_rows(rows):
        texts = [clean_text(r["message"]) for r in rows]
        probs = []
        for i in range(0, len(texts), 32):
            enc = tokenizer(texts[i : i + 32], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="np")
            feed = {k: enc[k].astype(np.int64) for k in enc if k in in_names}
            probs.append(softmax_pos(sess.run(["logits"], feed)[0]))
        return np.concatenate(probs)

    def metrics(probs, rows, thr=0.75):
        y = np.array([int(r["label"]) for r in rows])
        p = (probs >= thr).astype(int)
        tp = int(((p == 1) & (y == 1)).sum())
        fp = int(((p == 1) & (y == 0)).sum())
        tn = int(((p == 0) & (y == 0)).sum())
        fn = int(((p == 0) & (y == 1)).sum())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        return (tp + tn) / len(y), prec, rec, f1, fp, fn

    m_all = metrics(score_rows(val_rows), val_rows)
    m_real = metrics(score_rows(val_real), val_real)
    m_new = metrics(score_rows(val_new), val_new)
    hn_fp = int((score_rows(hard_neg) >= 0.75).sum())

    return {
        "onnx_mb": round(onnx_path.stat().st_size / 1048576, 2),
        "val_all_f1": round(m_all[3], 4),
        "val_all_acc": round(m_all[0], 4),
        "val_real_f1": round(m_real[3], 4),
        "val_new_f1": round(m_new[3], 4),
        "val_new_prec": round(m_new[1], 4),
        "hard_neg_fp": f"{hn_fp}/{len(hard_neg)}",
    }


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    teacher_fp32 = TEACHER_DIR / "model_fp32.onnx"
    if not teacher_fp32.is_file():
        raise FileNotFoundError(f"Teacher model missing: {teacher_fp32}. Run retrain_v4.py first.")

    base_val = load_jsonl(DATA_DIR / "val.jsonl")
    new_val = load_jsonl(DATA_DIR / "val_v4_new.jsonl")
    val_rows = base_val + new_val
    val_real = [r for r in base_val if r.get("subtype") == "custom_real"]
    hard_neg = [r for r in base_val if r.get("subtype") == "human_hard_long"]
    train_rows = build_train_rows()
    train_texts = [clean_text(r["message"]) for r in train_rows]
    train_labels = [int(r["label"]) for r in train_rows]

    teacher_tok = AutoTokenizer.from_pretrained(TEACHER_BASE, do_lower_case=False)
    print("Computing teacher soft logits...")
    t_sess = ort.InferenceSession(str(teacher_fp32), providers=["CPUExecutionProvider"])
    t_in_names = {i.name for i in t_sess.get_inputs()}
    t_logits_list = []
    for i in range(0, len(train_texts), 64):
        enc = teacher_tok(train_texts[i : i + 64], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="np")
        feed = {k: enc[k].astype(np.int64) for k in enc if k in t_in_names}
        t_logits_list.append(t_sess.run(["logits"], feed)[0])
    teacher_logits = np.concatenate(t_logits_list, axis=0)
    del t_sess

    student_tok = AutoTokenizer.from_pretrained(STUDENT_BASE, do_lower_case=False)
    student_model = AutoModelForSequenceClassification.from_pretrained(STUDENT_BASE, num_labels=2).to(device)
    loader = DataLoader(DistillDataset(train_texts, train_labels, teacher_logits, student_tok), batch_size=BATCH_SIZE, shuffle=True)

    val_enc_all = student_tok([clean_text(r["message"]) for r in val_rows], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
    val_y_all = np.array([int(r["label"]) for r in val_rows])

    optimizer = torch.optim.AdamW(student_model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = len(loader) * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)

    best_f1 = -1.0
    best_state = None
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        student_model.train()
        loss_sum = 0.0
        for batch in loader:
            labels = batch.pop("labels").to(device)
            t_logits = batch.pop("t_logits").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            s_logits = student_model(**batch).logits
            ce = F.cross_entropy(s_logits, labels, label_smoothing=0.03)
            kd = F.kl_div(
                F.log_softmax(s_logits / DISTILL_T, dim=-1),
                F.softmax(t_logits / DISTILL_T, dim=-1),
                reduction="batchmean",
            ) * (DISTILL_T ** 2)
            loss = DISTILL_ALPHA * kd + (1.0 - DISTILL_ALPHA) * ce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student_model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item()

        student_model.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(val_y_all), 64):
                sub = {k: v[i : i + 64].to(device) for k, v in val_enc_all.items()}
                preds.append(student_model(**sub).logits.argmax(dim=-1).cpu().numpy())
        p_all = np.concatenate(preds)
        tp = int(((p_all == 1) & (val_y_all == 1)).sum())
        fp = int(((p_all == 1) & (val_y_all == 0)).sum())
        fn = int(((p_all == 0) & (val_y_all == 1)).sum())
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        print(f"Epoch {ep}/{EPOCHS} | loss={loss_sum/len(loader):.4f} | val_all f1={f1:.4f} (fp={fp}, fn={fn})")
        if f1 >= best_f1:
            best_f1 = f1
            best_state = {k: v.detach().cpu().clone() for k, v in student_model.state_dict().items()}

    print(f"Distilled in {time.time() - t0:.1f}s (best_f1={best_f1:.4f})")
    student_model.load_state_dict(best_state)
    student_model.eval().cpu()

    fp32_path = OUT_DIR / "model_fp32.onnx"
    int8_path = OUT_DIR / "model_int8.onnx"
    vocab_path = OUT_DIR / "vocab.txt"
    meta_path = OUT_DIR / "meta.json"
    write_vocab_from_tokenizer(student_tok, vocab_path)

    dummy = student_tok(["这是一条测试评论"], return_tensors="pt", max_length=32, padding="max_length", truncation=True)
    kwargs = dict(
        input_names=["input_ids", "attention_mask", "token_type_ids"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "token_type_ids": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
    )
    dummy_args = (dummy["input_ids"], dummy["attention_mask"], dummy["token_type_ids"])
    try:
        torch.onnx.export(student_model, dummy_args, str(fp32_path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(student_model, dummy_args, str(fp32_path), **kwargs)
    onnx.save_model(onnx.load(str(fp32_path)), str(fp32_path), save_as_external_data=False)

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm", "Gather"],
    )

    metrics = eval_onnx(int8_path, student_tok, val_rows, val_real, new_val, hard_neg)
    meta = {
        "name": "yubagu-minirbt-h256",
        "version": "4.0",
        "backbone": STUDENT_BASE,
        "quantization": "UINT8 dynamic (MatMul/Gemm/Gather)",
        "max_length": MAX_LEN,
        "do_lower_case": False,
        "built_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        **metrics,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    with zipfile.ZipFile(RELEASE_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.write(int8_path, arcname="model_int8.onnx")
        zf.write(vocab_path, arcname="vocab.txt")
        zf.write(meta_path, arcname="meta.json")
    print(f"Packaged: {RELEASE_ZIP} ({RELEASE_ZIP.stat().st_size / 1048576:.2f} MB) | {metrics}")


if __name__ == "__main__":
    main()
