#!/usr/bin/env python3
"""
v4 Retraining of `BAAI/bge-small-zh-v1.5` on CUDA with pure-text inputs (zero author/level shortcutting),
incorporating:
  1. Existing `data/train.jsonl` & `data/val.jsonl`
  2. New user-provided real dataset `newstyle_samples_20261219.json` (875 pos Lv2 AI, 404 neg Lv6 human,
     both 0% trailing period so the model learns semantics rather than punctuation shortcuts),
     deduplicated & stratified 85% train / 15% val with zero val leakage
  3. `user_missed_samples.jsonl` + contrastive human short anchors (including `我是大肥鱼`)
  4. Ambiguous sentence balance (`他是我家人，这就够了`) so AccountRiskScorer cleanly separates
     Lv5–6 human (ALLOW) from Lv2–3 fish nickname (BLOCK)

Exports FP32 ONNX (opset 17) -> Option A QUInt8 dynamic quantization (`MatMul`/`Gemm`/`Gather`)
-> `release/yubagu_onnx_v4.zip` (~14.3 MB).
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
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

BASE_MODEL = "BAAI/bge-small-zh-v1.5"
MAX_LEN = 192
BATCH_SIZE = 32
EPOCHS = 3
LR = 2.0e-5
WEIGHT_DECAY = 0.02
LABEL_SMOOTHING = 0.05
SEED = 20261219

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
BUILD_DIR = ROOT / "out_v4"
USER_MISSED = ROOT / "user_missed_samples.jsonl"
NEWSTYLE_JSON = ROOT / "newstyle_samples_20261219.json"
RELEASE_ZIP = ROOT.parent / "release" / "yubagu_onnx_v4.zip"

RE_QUOTE = re.compile(r"^回复\s*@[\s\S]{0,40}?\s*[:：]\s*")


def clean_text(msg: str) -> str:
    return RE_QUOTE.sub("", html.unescape(msg or "")).strip()


def load_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class PureTextDataset(Dataset):
    def __init__(self, rows, tokenizer):
        texts = [clean_text(r["message"]) for r in rows]
        self.labels = [int(r["label"]) for r in rows]
        self.enc = tokenizer(
            texts,
            truncation=True,
            max_length=MAX_LEN,
            padding=True,
            return_tensors="pt",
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


def eval_torch(model, loader, device):
    model.eval()
    tp = fp = tn = fn = 0
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            preds = model(**batch).logits.argmax(dim=-1)
            tp += int(((preds == 1) & (labels == 1)).sum())
            fp += int(((preds == 1) & (labels == 0)).sum())
            tn += int(((preds == 0) & (labels == 0)).sum())
            fn += int(((preds == 0) & (labels == 1)).sum())
    acc = (tp + tn) / max(1, tp + fp + tn + fn)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return acc, prec, rec, f1, fp, fn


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

    base_train = load_jsonl(DATA_DIR / "train.jsonl")
    base_val = load_jsonl(DATA_DIR / "val.jsonl")
    missed_rows = load_jsonl(USER_MISSED) if USER_MISSED.is_file() else []

    existing_val_keys = {clean_text(r["message"]) for r in base_val}
    existing_train_keys = {clean_text(r["message"]) for r in base_train}

    # Deduplicate new user-provided samples and prevent val leakage
    new_raw = json.loads(NEWSTYLE_JSON.read_text(encoding="utf-8"))
    seen_new = set()
    new_pos, new_neg = [], []
    skipped_val = 0
    skipped_dup_train = 0
    for item in new_raw:
        key = clean_text(item.get("message", ""))
        if not key or key in seen_new:
            continue
        seen_new.add(key)
        if key in existing_val_keys:
            skipped_val += 1
            continue
        if key in existing_train_keys:
            skipped_dup_train += 1
            continue
        row = {
            "message": item["message"].strip(),
            "label": int(item["label"]),
            "subtype": "newstyle_real_v4",
        }
        if row["label"] == 1:
            new_pos.append(row)
        else:
            new_neg.append(row)

    random.shuffle(new_pos)
    random.shuffle(new_neg)

    val_pos_n = max(1, int(len(new_pos) * 0.15))
    val_neg_n = max(1, int(len(new_neg) * 0.15))
    new_val_rows = new_pos[:val_pos_n] + new_neg[:val_neg_n]
    new_train_pos = new_pos[val_pos_n:]
    new_train_neg = new_neg[val_neg_n:]

    print(
        f"Newstyle deduped: skipped_val={skipped_val}, skipped_dup_train={skipped_dup_train} | "
        f"train_new pos={len(new_train_pos)}, neg={len(new_train_neg)} | "
        f"val_new pos={val_pos_n}, neg={val_neg_n}"
    )

    train_rows = list(base_train)
    val_rows = list(base_val) + list(new_val_rows)

    # Save merged v4 split snapshot for reproducibility
    (DATA_DIR / "train_v4_new.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in (new_train_pos + new_train_neg)) + "\n",
        encoding="utf-8",
    )
    (DATA_DIR / "val_v4_new.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in new_val_rows) + "\n",
        encoding="utf-8",
    )

    # Add new real samples; slightly upsample new negatives (1:2 ratio vs new positives) so precision stays crisp
    for r in new_train_pos:
        train_rows.append(dict(r))
    for r in new_train_neg:
        train_rows.append(dict(r))
        train_rows.append(dict(r))

    # User-reported missed samples + balanced ambiguous phrase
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

    # Reinforce existing hard-negative human comments from TRAIN split only (3x total)
    hard_neg_train = [r for r in base_train if r.get("subtype") == "human_hard_long"]
    for r in hard_neg_train:
        train_rows.append(dict(r))
        train_rows.append(dict(r))

    # Contrastive human short-comment & genuine commentary anchors so we NEVER over-flag
    # "我是大肥鱼", timestamps, or natural human reviews containing em-dashes
    anchor_human = [
        {"message": "我是大肥鱼", "label": 0, "subtype": "anchor_human"},
        {"message": "哈哈哈哈笑死我了[笑哭][doge] 04:20 那里什么鬼操作", "label": 0, "subtype": "anchor_human"},
        {"message": "什么鬼玩意啊笑死我了", "label": 0, "subtype": "anchor_human"},
        {"message": "我超，这个太离谱了吧", "label": 0, "subtype": "anchor_human"},
        {"message": "卧槽牛逼 666", "label": 0, "subtype": "anchor_human"},
        {"message": "这视频我看笑了", "label": 0, "subtype": "anchor_human"},
        {"message": "请问这个BGM叫什么名字", "label": 0, "subtype": "anchor_human"},
        {"message": "刚看完，确实不错", "label": 0, "subtype": "anchor_human"},
        {"message": "家人们谁懂啊，太离谱了", "label": 0, "subtype": "anchor_human"},
        {"message": "这波转场确实丝滑", "label": 0, "subtype": "anchor_human"},
        {"message": "02:35 那个转场真帅啊，UP主辛苦了", "label": 0, "subtype": "anchor_human"},
        {"message": "这片子后半段的节奏明显比前面稳——二刷才看懂编剧埋的伏笔，结尾收得挺漂亮", "label": 0, "subtype": "anchor_human"},
        {"message": "做前端的补充一句——这个问题本质上是布局测量时序没对齐，加个状态锁就能解决", "label": 0, "subtype": "anchor_human"},
    ]
    for r in anchor_human:
        for _ in range(5):
            train_rows.append(dict(r))

    # Generalized no-period / anime-roleplay / "上一秒…下一秒…" / "又是…又是…" positive variants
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

    random.shuffle(train_rows)
    pos_cnt = sum(r["label"] == 1 for r in train_rows)
    neg_cnt = sum(r["label"] == 0 for r in train_rows)
    print(f"Total train rows: {len(train_rows)} (pos={pos_cnt}, neg={neg_cnt})")
    print(f"Total val rows: {len(val_rows)} (pos={sum(r['label']==1 for r in val_rows)}, neg={sum(r['label']==0 for r in val_rows)})")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, do_lower_case=False)
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=2).to(device)

    train_loader = DataLoader(PureTextDataset(train_rows, tokenizer), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(PureTextDataset(val_rows, tokenizer), batch_size=BATCH_SIZE, shuffle=False)
    val_new_loader = DataLoader(PureTextDataset(new_val_rows, tokenizer), batch_size=BATCH_SIZE, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    best_score = -1.0
    best_state = None
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        loss_sum = 0.0
        for batch in train_loader:
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            loss = criterion(model(**batch).logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item()
        acc, prec, rec, f1, fp, fn = eval_torch(model, val_loader, device)
        n_acc, n_prec, n_rec, n_f1, n_fp, n_fn = eval_torch(model, val_new_loader, device)
        score = 0.65 * f1 + 0.35 * n_f1
        print(
            f"Epoch {ep}/{EPOCHS} | loss={loss_sum/len(train_loader):.4f} | "
            f"val_all f1={f1:.4f} acc={acc:.4f} (fp={fp}, fn={fn}) | "
            f"val_new f1={n_f1:.4f} acc={n_acc:.4f} (fp={n_fp}, fn={n_fn}) | score={score:.4f}"
        )
        if score >= best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    print(f"Trained in {time.time() - t0:.1f}s (best_score={best_score:.4f})")
    model.load_state_dict(best_state)
    model.eval().cpu()

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    fp32_path = BUILD_DIR / "model_fp32.onnx"
    int8_path = BUILD_DIR / "model_int8.onnx"
    vocab_path = BUILD_DIR / "vocab.txt"
    meta_path = BUILD_DIR / "meta.json"

    vocab_map = tokenizer.get_vocab()
    max_id = max(vocab_map.values())
    id_to_tok = [f"[unused{i}]" for i in range(max_id + 1)]
    for tok, idx in vocab_map.items():
        id_to_tok[idx] = tok
    vocab_path.write_text("\n".join(id_to_tok) + "\n", encoding="utf-8")

    dummy = tokenizer(["这是一条测试评论"], return_tensors="pt", max_length=32, padding="max_length", truncation=True)
    input_names = ["input_ids", "attention_mask", "token_type_ids"]
    dummy_args = (dummy["input_ids"], dummy["attention_mask"], dummy["token_type_ids"])
    dynamic_axes = {
        "input_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
        "token_type_ids": {0: "batch", 1: "seq"},
        "logits": {0: "batch"},
    }
    kwargs = dict(
        input_names=input_names,
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(model, dummy_args, str(fp32_path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(model, dummy_args, str(fp32_path), **kwargs)

    onnx.save_model(onnx.load(str(fp32_path)), str(fp32_path), save_as_external_data=False)

    # Option A: QUInt8 dynamic quantization of MatMul + Gemm + Gather (~23.1 MB ONNX / ~14.3 MB ZIP)
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm", "Gather"],
    )

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(int8_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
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

    val_real = [r for r in val_rows if r.get("subtype") == "custom_real"]
    hard_neg = [r for r in val_rows if r.get("subtype") == "human_hard_long"]
    m_all = metrics(score_rows(val_rows), val_rows)
    m_real = metrics(score_rows(val_real), val_real)
    m_new = metrics(score_rows(new_val_rows), new_val_rows)
    hn_fp = int((score_rows(hard_neg) >= 0.75).sum())

    print(f"UINT8 v4 val_all  @0.75: acc={m_all[0]:.4f} prec={m_all[1]:.4f} rec={m_all[2]:.4f} f1={m_all[3]:.4f} (fp={m_all[4]}, fn={m_all[5]})")
    print(f"UINT8 v4 val_real @0.75: acc={m_real[0]:.4f} prec={m_real[1]:.4f} rec={m_real[2]:.4f} f1={m_real[3]:.4f} (fp={m_real[4]}, fn={m_real[5]})")
    print(f"UINT8 v4 val_new  @0.75: acc={m_new[0]:.4f} prec={m_new[1]:.4f} rec={m_new[2]:.4f} f1={m_new[3]:.4f} (fp={m_new[4]}, fn={m_new[5]})")
    print(f"UINT8 v4 hard_neg @0.75: FP={hn_fp}/{len(hard_neg)}")

    print("--- User Missed + Human Probes ---")
    probes = [r["message"] for r in missed_rows] + [
        "我是大肥鱼",
        "哈哈哈哈笑死我了[笑哭][doge] 04:20 那里什么鬼操作",
        "02:35 那个转场真帅啊，UP主辛苦了",
        "假醉装得比真醉还熟",
        "奶啤都能上头",
    ]
    ps = score_rows([{"message": p, "label": 0} for p in probes])

    def fuse(p_val, delta):
        p_c = float(np.clip(p_val, 0.001, 0.999))
        logit = np.log(p_c / (1.0 - p_c)) + delta
        return float(1.0 / (1.0 + np.exp(-logit)))

    for s, p in zip(probes, ps):
        lv6_h = fuse(p, -1.1)
        lv5_h = fuse(p, -0.6)
        lv3_f = fuse(p, +3.6)
        lv2_f = fuse(p, +4.0)
        print(
            f"  text={p*100:5.1f}% | Lv6人={lv6_h*100:5.1f}% Lv5人={lv5_h*100:5.1f}% | "
            f"Lv3鱼={lv3_f*100:5.1f}% Lv2鱼={lv2_f*100:5.1f}% | {s}"
        )

    meta = {
        "name": "yubagu-bge-small-zh-uint8",
        "version": "4.0",
        "backbone": BASE_MODEL,
        "quantization": "UINT8 dynamic (MatMul/Gemm/Gather)",
        "max_length": MAX_LEN,
        "do_lower_case": False,
        "val_f1": round(m_all[3], 4),
        "val_acc": round(m_all[0], 4),
        "real_val_f1": round(m_real[3], 4),
        "newstyle_val_f1": round(m_new[3], 4),
        "hard_neg_fp": f"{hn_fp}/{len(hard_neg)}",
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "built_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    with zipfile.ZipFile(RELEASE_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.write(int8_path, arcname="model_int8.onnx")
        zf.write(vocab_path, arcname="vocab.txt")
        zf.write(meta_path, arcname="meta.json")
    print(f"Packaged: {RELEASE_ZIP} ({RELEASE_ZIP.stat().st_size/1048576:.2f} MB), ONNX={int8_path.stat().st_size/1048576:.2f} MB")


if __name__ == "__main__":
    main()
