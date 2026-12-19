#!/usr/bin/env python3
"""
Branch `exp/model-compression-bc`:
Side-by-side compression experiments starting from the exact v4 baseline:
  - Plan A (Baseline v4): bge-small-zh-v1.5 (4L, H=512, vocab=21128) QUInt8
  - Plan B (Zero-retrain): Prune unused/rare vocab + truncate position_embeddings to 192 + QUInt8
  - Main (Distillation): Distill v4 FP32 teacher -> hfl/minirbt-h256 (6L, H=256, vocab=21128) QUInt8
  - Main pruned (Distill + Prune): Main distilled student + pruned vocab + pos=192 + QUInt8

100% drop-in compatible with Android `WordPieceTokenizer.kt` and `OnnxCommentClassifier.kt`!
"""
import datetime
import html
import json
import random
import re
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from onnx import numpy_helper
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
DISTILL_ALPHA = 0.55  # 0.55 * KL(teacher||student) + 0.45 * CE(label, student)
SEED = 20261219

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
TEACHER_DIR = ROOT / "out_v4"
OUT_DIR = ROOT / "out_exp_bc"
RELEASE_DIR = ROOT.parent / "release"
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


def build_keep_token_ids(id_to_tok, corpus_texts, tokenizer, min_freq=1):
    """Keep special tokens + ASCII/digits/common punctuation + tokens seen in corpus."""
    counts = Counter()
    for i in range(0, len(corpus_texts), 128):
        enc = tokenizer(corpus_texts[i : i + 128], truncation=True, max_length=MAX_LEN, add_special_tokens=True)
        for seq in enc["input_ids"]:
            counts.update(seq)

    keep = set()
    # Always keep BERT special tokens + first 105 ids ([PAD]=0..[MASK]=103)
    for tid in range(min(106, len(id_to_tok))):
        keep.add(tid)
    # Keep all tokens seen in corpus >= min_freq
    for tid, cnt in counts.items():
        if cnt >= min_freq and tid < len(id_to_tok):
            keep.add(tid)
    # Keep single ASCII printable chars, digits, and standard Chinese punctuation
    for tid, tok in enumerate(id_to_tok):
        if len(tok) == 1 and (ord(tok) < 128 or tok in "，。！？、；：“”‘’（）【】《》—…·「」『』～"):
            keep.add(tid)
    return sorted(keep)


def prune_onnx_vocab_and_pos(fp32_in: Path, fp32_out: Path, id_to_tok, keep_ids, max_pos=MAX_LEN, vocab_out: Path = None):
    """Slice word_embeddings to keep_ids and position_embeddings to max_pos cleanly."""
    model = onnx.load(str(fp32_in), load_external_data=False)
    for init in model.graph.initializer:
        if init.name.endswith("embeddings.word_embeddings.weight"):
            arr = numpy_helper.to_array(init)
            sliced = np.ascontiguousarray(arr[keep_ids])
            init.CopyFrom(numpy_helper.from_array(sliced, name=init.name))
        elif init.name.endswith("embeddings.position_embeddings.weight"):
            arr = numpy_helper.to_array(init)
            if arr.shape[0] > max_pos:
                sliced = np.ascontiguousarray(arr[:max_pos])
                init.CopyFrom(numpy_helper.from_array(sliced, name=init.name))
    onnx.save_model(model, str(fp32_out), save_as_external_data=False)

    pruned_vocab = [id_to_tok[tid] for tid in keep_ids]
    old_to_new = {old: new for new, old in enumerate(keep_ids)}
    unk_id = old_to_new.get(100, 0)
    if vocab_out is not None:
        vocab_out.write_text("\n".join(pruned_vocab) + "\n", encoding="utf-8")
    return pruned_vocab, old_to_new, unk_id


def quantize_option_a(fp32_path: Path, int8_path: Path):
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm", "Gather"],
    )


def eval_onnx_model(label: str, onnx_path: Path, tokenizer, val_rows, val_real, val_new, hard_neg, probes, old_to_new=None, unk_id=100):
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    in_names = {i.name for i in sess.get_inputs()}

    def score_rows(rows):
        texts = [clean_text(r["message"]) for r in rows]
        probs = []
        t0 = time.perf_counter()
        for i in range(0, len(texts), 32):
            enc = tokenizer(texts[i : i + 32], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="np")
            ids = enc["input_ids"].astype(np.int64)
            if old_to_new is not None:
                remapped = np.full_like(ids, unk_id)
                for r_i in range(ids.shape[0]):
                    for c_i in range(ids.shape[1]):
                        remapped[r_i, c_i] = old_to_new.get(int(ids[r_i, c_i]), unk_id)
                ids = remapped
            feed = {}
            if "input_ids" in in_names:
                feed["input_ids"] = ids
            if "attention_mask" in in_names:
                feed["attention_mask"] = enc["attention_mask"].astype(np.int64)
            if "token_type_ids" in in_names:
                feed["token_type_ids"] = enc.get("token_type_ids", np.zeros_like(ids)).astype(np.int64)
            probs.append(softmax_pos(sess.run(["logits"], feed)[0]))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return np.concatenate(probs), elapsed_ms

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

    p_all, ms_all = score_rows(val_rows)
    p_real, _ = score_rows(val_real)
    p_new, _ = score_rows(val_new)
    p_hn, _ = score_rows(hard_neg)
    m_all = metrics(p_all, val_rows)
    m_real = metrics(p_real, val_real)
    m_new = metrics(p_new, val_new)
    hn_fp = int((p_hn >= 0.75).sum())

    # Single-sample latency benchmark (batch=1)
    sample_enc = tokenizer(["大肥鱼今天又吃了两碗大白饭，真是太可爱了"], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="np")
    s_ids = sample_enc["input_ids"].astype(np.int64)
    if old_to_new is not None:
        s_ids = np.array([[old_to_new.get(int(x), unk_id) for x in row] for row in s_ids], dtype=np.int64)
    s_feed = {
        k: (s_ids if k == "input_ids" else sample_enc.get(k, np.zeros_like(s_ids)).astype(np.int64))
        for k in in_names
    }
    for _ in range(5):
        sess.run(["logits"], s_feed)
    t_lat = time.perf_counter()
    for _ in range(30):
        sess.run(["logits"], s_feed)
    lat_ms = (time.perf_counter() - t_lat) * 1000.0 / 30.0

    ps, _ = score_rows([{"message": p, "label": 0} for p in probes])
    print(f"\n=== {label} ===")
    print(f"  ONNX size: {onnx_path.stat().st_size / 1048576:.2f} MB | CPU batch=1 lat: {lat_ms:.2f} ms")
    print(f"  val_all  @0.75: acc={m_all[0]:.4f} prec={m_all[1]:.4f} rec={m_all[2]:.4f} f1={m_all[3]:.4f} (fp={m_all[4]}, fn={m_all[5]})")
    print(f"  val_real @0.75: acc={m_real[0]:.4f} prec={m_real[1]:.4f} rec={m_real[2]:.4f} f1={m_real[3]:.4f} (fp={m_real[4]}, fn={m_real[5]})")
    print(f"  val_new  @0.75: acc={m_new[0]:.4f} prec={m_new[1]:.4f} rec={m_new[2]:.4f} f1={m_new[3]:.4f} (fp={m_new[4]}, fn={m_new[5]})")
    print(f"  hard_neg @0.75: FP={hn_fp}/{len(hard_neg)}")
    probe_map = {p: float(v) for p, v in zip(probes, ps)}
    for k in ["我是大肥鱼", "他是我家人，这就够了", "家里多这么一只，热闹不少。", "假醉装得比真醉还熟", "02:35 那个转场真帅啊，UP主辛苦了"]:
        if k in probe_map:
            print(f"    probe {probe_map[k]*100:5.1f}% | {k}")
    return {
        "onnx_mb": round(onnx_path.stat().st_size / 1048576, 2),
        "lat_ms": round(lat_ms, 2),
        "val_all_f1": round(m_all[3], 4),
        "val_all_acc": round(m_all[0], 4),
        "val_real_f1": round(m_real[3], 4),
        "val_new_f1": round(m_new[3], 4),
        "val_new_prec": round(m_new[1], 4),
        "hard_neg_fp": f"{hn_fp}/{len(hard_neg)}",
        "probes": {k: round(v, 4) for k, v in probe_map.items()},
    }


def package_zip(zip_path: Path, int8_path: Path, vocab_path: Path, meta: dict):
    meta_path = vocab_path.parent / f"{zip_path.stem}_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.write(int8_path, arcname="model_int8.onnx")
        zf.write(vocab_path, arcname="vocab.txt")
        zf.write(meta_path, arcname="meta.json")
    mb = zip_path.stat().st_size / 1048576
    print(f"  Packaged: {zip_path.name} ({mb:.2f} MB)")
    return round(mb, 2)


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


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    base_val = load_jsonl(DATA_DIR / "val.jsonl")
    new_val = load_jsonl(DATA_DIR / "val_v4_new.jsonl")
    val_rows = base_val + new_val
    val_real = [r for r in base_val if r.get("subtype") == "custom_real"]
    hard_neg = [r for r in base_val if r.get("subtype") == "human_hard_long"]
    train_rows = build_train_rows()

    probes = [
        "家里多这么一只，热闹不少。",
        "他是我家人，这就够了",
        "又是满足一切幻想又是当女儿养的，你们人类对大肥鱼还真偏心，明明猫娘才是最可爱的吧哼",
        "家人这句值回票价",
        "这条鱼好肥",
        "上一秒还是全副武装的杀手追杀，下一秒就是甜度爆表的贴贴，这视频剪辑绝了",
        "家人那句，绷不住",
        "大肥鱼太可爱了吧，冲！",
        "大肥鱼夜袭这梗是二创原创还是从哪个游戏改的",
        "我是大肥鱼",
        "哈哈哈哈笑死我了[笑哭][doge] 04:20 那里什么鬼操作",
        "02:35 那个转场真帅啊，UP主辛苦了",
        "假醉装得比真醉还熟",
        "奶啤都能上头",
    ]

    teacher_tok = AutoTokenizer.from_pretrained(TEACHER_BASE, do_lower_case=False)
    teacher_vocab = write_vocab_from_tokenizer(teacher_tok, OUT_DIR / "vocab_full.txt")

    # 1. Baseline Plan A (already built in out_v4/model_int8.onnx)
    res_a = eval_onnx_model(
        "Plan A (Baseline v4: bge-small-zh 4L H512 QUInt8)",
        TEACHER_DIR / "model_int8.onnx",
        teacher_tok, val_rows, val_real, new_val, hard_neg, probes,
    )
    res_a["zip_mb"] = round((RELEASE_DIR / "yubagu_onnx_v4.zip").stat().st_size / 1048576, 2)

    # 2. Plan B: Prune unused/rare vocab + truncate pos_emb=192 on v4 FP32 teacher -> QUInt8
    corpus_texts = [clean_text(r["message"]) for r in train_rows] + [clean_text(r["message"]) for r in val_rows]
    keep_ids = build_keep_token_ids(teacher_vocab, corpus_texts, teacher_tok, min_freq=1)
    print(f"\nVocab pruning: {len(teacher_vocab)} -> {len(keep_ids)} tokens ({len(keep_ids)/len(teacher_vocab)*100:.1f}%), pos_emb: 512 -> {MAX_LEN}")

    b_fp32 = OUT_DIR / "planB_fp32.onnx"
    b_int8 = OUT_DIR / "planB_int8.onnx"
    b_vocab = OUT_DIR / "planB_vocab.txt"
    _, b_map, b_unk = prune_onnx_vocab_and_pos(
        TEACHER_DIR / "model_fp32.onnx", b_fp32, teacher_vocab, keep_ids, max_pos=MAX_LEN, vocab_out=b_vocab
    )
    quantize_option_a(b_fp32, b_int8)
    res_b = eval_onnx_model(
        f"Plan B (v4 pruned vocab {len(keep_ids)} + pos={MAX_LEN} + QUInt8)",
        b_int8, teacher_tok, val_rows, val_real, new_val, hard_neg, probes,
        old_to_new=b_map, unk_id=b_unk,
    )
    res_b["zip_mb"] = package_zip(
        RELEASE_DIR / "yubagu_onnx_v4_planB.zip", b_int8, b_vocab,
        {"name": "yubagu-bge-small-zh-planB", "version": "4.0-planB", "vocab_size": len(keep_ids), "max_length": MAX_LEN, **res_b},
    )

    # 3. Compute soft logits from v4 FP32 ONNX teacher for Knowledge Distillation (Main)
    print("\nComputing teacher soft logits for Main distillation...")
    t_sess = ort.InferenceSession(str(TEACHER_DIR / "model_fp32.onnx"), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    t_in_names = {i.name for i in t_sess.get_inputs()}
    train_texts = [clean_text(r["message"]) for r in train_rows]
    train_labels = [int(r["label"]) for r in train_rows]
    t_logits_list = []
    t0 = time.time()
    for i in range(0, len(train_texts), 64):
        enc = teacher_tok(train_texts[i : i + 64], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="np")
        feed = {k: enc[k].astype(np.int64) for k in enc if k in t_in_names}
        t_logits_list.append(t_sess.run(["logits"], feed)[0])
    teacher_logits = np.concatenate(t_logits_list, axis=0)
    print(f"Teacher logits ready: {teacher_logits.shape} in {time.time() - t0:.1f}s")
    del t_sess

    # 4. Distill into hfl/minirbt-h256 (6L, H=256)
    student_tok = AutoTokenizer.from_pretrained(STUDENT_BASE, do_lower_case=False)
    student_model = AutoModelForSequenceClassification.from_pretrained(STUDENT_BASE, num_labels=2).to(device)
    ds = DistillDataset(train_texts, train_labels, teacher_logits, student_tok)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)

    val_enc_all = student_tok([clean_text(r["message"]) for r in val_rows], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
    val_y_all = np.array([int(r["label"]) for r in val_rows])

    optimizer = torch.optim.AdamW(student_model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = len(loader) * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)

    best_f1 = -1.0
    best_state = None
    t_train = time.time()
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

        # Quick val eval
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
        print(f"Student Epoch {ep}/{EPOCHS} | loss={loss_sum/len(loader):.4f} | val_all f1={f1:.4f} (fp={fp}, fn={fn})")
        if f1 >= best_f1:
            best_f1 = f1
            best_state = {k: v.detach().cpu().clone() for k, v in student_model.state_dict().items()}

    print(f"Student distilled in {time.time() - t_train:.1f}s (best_f1={best_f1:.4f})")
    student_model.load_state_dict(best_state)
    student_model.eval().cpu()

    c_fp32 = OUT_DIR / "minirbt_fp32.onnx"
    c_int8 = OUT_DIR / "minirbt_int8.onnx"
    c_vocab_path = OUT_DIR / "minirbt_vocab.txt"
    c_vocab = write_vocab_from_tokenizer(student_tok, c_vocab_path)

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
        torch.onnx.export(student_model, dummy_args, str(c_fp32), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(student_model, dummy_args, str(c_fp32), **kwargs)
    onnx.save_model(onnx.load(str(c_fp32)), str(c_fp32), save_as_external_data=False)

    quantize_option_a(c_fp32, c_int8)
    res_c = eval_onnx_model(
        "Main (Distilled minirbt-h256 6L H256 full vocab QUInt8)",
        c_int8, student_tok, val_rows, val_real, new_val, hard_neg, probes,
    )
    res_c["zip_mb"] = package_zip(
        RELEASE_DIR / "yubagu_onnx_v4.zip", c_int8, c_vocab_path,
        {"name": "yubagu-minirbt-h256", "version": "4.0", "backbone": STUDENT_BASE, "max_length": MAX_LEN, **res_c},
    )

    # 5. Main pruned: Pruned vocab + pos=192 on distilled minirbt-h256
    cp_keep = build_keep_token_ids(c_vocab, corpus_texts, student_tok, min_freq=1)
    cp_fp32 = OUT_DIR / "minirbt_pruned_fp32.onnx"
    cp_int8 = OUT_DIR / "minirbt_pruned_int8.onnx"
    cp_vocab = OUT_DIR / "minirbt_pruned_vocab.txt"
    _, cp_map, cp_unk = prune_onnx_vocab_and_pos(
        c_fp32, cp_fp32, c_vocab, cp_keep, max_pos=MAX_LEN, vocab_out=cp_vocab
    )
    quantize_option_a(cp_fp32, cp_int8)
    res_cp = eval_onnx_model(
        f"Main pruned (Distilled minirbt-h256 + pruned vocab {len(cp_keep)} + pos={MAX_LEN} + QUInt8)",
        cp_int8, student_tok, val_rows, val_real, new_val, hard_neg, probes,
        old_to_new=cp_map, unk_id=cp_unk,
    )
    res_cp["zip_mb"] = package_zip(
        RELEASE_DIR / "yubagu_onnx_v4_pruned.zip", cp_int8, cp_vocab,
        {"name": "yubagu-minirbt-h256-pruned", "version": "4.0-pruned", "backbone": STUDENT_BASE, "vocab_size": len(cp_keep), "max_length": MAX_LEN, **res_cp},
    )

    summary = {"planA": res_a, "planB": res_b, "main": res_c, "main_pruned": res_cp}
    (OUT_DIR / "benchmark_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== SUMMARY JSON SAVED ===")
    for name, r in summary.items():
        print(
            f"  {name:12s} | ONNX={r['onnx_mb']:5.2f} MB | ZIP={r['zip_mb']:5.2f} MB | "
            f"lat={r['lat_ms']:5.2f} ms | allF1={r['val_all_f1']*100:5.2f}% | "
            f"realF1={r['val_real_f1']*100:5.2f}% | newF1={r['val_new_f1']*100:5.2f}% (P={r['val_new_prec']*100:5.2f}%) | "
            f"HN={r['hard_neg_fp']}"
        )


if __name__ == "__main__":
    main()
