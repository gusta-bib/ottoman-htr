# -*- coding: utf-8 -*-
"""EXECUTED code, exported verbatim from the Colab notebook `arabic_model_merge_and_vLLM_serving.ipynb`, cell [19] (Azra 2-scaled training).
Notebook shell commands are commented out. Kept for provenance; paths point to the authors' Google Drive. The maintained, runnable equivalent is
`training_and_evaluation/training/train_azra_lora_hf.py --regime azra2_scaled`."""

import os
import torch
import numpy as np
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)

# ============================================================
# PILLOW KESİLMİŞ/BOZUK RESİM HATASI ÇÖZÜMÜ
# ============================================================
ImageFile.LOAD_TRUNCATED_IMAGES = True

# ============================================================
# TORCHAO UYUMSUZLUK HOTFIX
# ============================================================
try:
    import peft.import_utils
    peft.import_utils.is_torchao_available = lambda: False
    print("✅ PEFT - torchao uyumsuzluk yaması uygulandı.")
except ImportError:
    pass

from peft import LoraConfig, get_peft_model

# ============================================================
# CER / WER — jiwer kütüphanesi
# Kurulum: !pip install jiwer -q
# ============================================================
try:
    from jiwer import cer, wer
    JIWER_AVAILABLE = True
    print("✅ jiwer yüklü — CER/WER metrikleri aktif.")
except ImportError:
    JIWER_AVAILABLE = False
    print("⚠️ jiwer bulunamadı → eval_loss kullanılacak. (!pip install jiwer -q)")

# ============================================================
# 1. YAPILANDIRMA
# ============================================================
MODEL_NAME = "sherif1313/Arabic-English-handwritten-OCR-v3"
OUTPUT_DIR = "/content/drive/MyDrive/Tübitak 3 - Ottoman Turkish/Modeller/ottoman_qwen_htr_v4"

BASE_DATASET_DIR = "/content/ground_truth_line_based_dataset/ground_truth_line_based_dataset"
TRAIN_DIR = os.path.join(BASE_DATASET_DIR, "train")
VAL_DIR   = os.path.join(BASE_DATASET_DIR, "val")
TEST_DIR  = os.path.join(BASE_DATASET_DIR, "test")

MAX_SEQ_LENGTH = 384

PROMPT_TEXT = (
    "Aşağıdaki görselde yer alan Osmanlı Türkçesi (Riqa hattı) el yazısı "
    "metnin birebir transkripsiyonunu yazınız:"
)

# ============================================================
# 2. VERİ SETİ HAZIRLAMA (HIZLI os.scandir KULLANIMI)
# ============================================================
def load_samples_from_folder(folder_path):
    samples = []
    if not os.path.exists(folder_path):
        print(f"⚠️ Hata: {folder_path} bulunamadı!")
        return samples

    print(f"📂 {folder_path} taranıyor...")

    try:
        with os.scandir(folder_path) as entries:
            valid_extensions = ('.png', '.jpg', '.jpeg')
            img_entries = [e for e in entries if e.is_file() and e.name.lower().endswith(valid_extensions)]
            img_entries.sort(key=lambda e: e.name)

        for entry in img_entries:
            img_path = entry.path
            txt_path = os.path.splitext(img_path)[0] + '.txt'

            if os.path.exists(txt_path):
                with open(txt_path, "r", encoding="utf-8") as f:
                    gt_text = f.read().strip()
                if gt_text:
                    samples.append({"image": img_path, "text": gt_text})

    except OSError as e:
        print(f"\n❌ I/O Hatası: {e}")

    return samples

def prepare_dataset_lists():
    print("🔍 TRAIN dosyaları RAM'e yükleniyor...")
    train_samples = load_samples_from_folder(TRAIN_DIR)
    print("🔍 VAL dosyaları RAM'e yükleniyor...")
    val_samples   = load_samples_from_folder(VAL_DIR)
    print(f"✅ Eğitim Seti  (Train): {len(train_samples)} satır görseli.")
    print(f"✅ Doğrulama Seti (Val): {len(val_samples)} satır görseli.")
    return train_samples, val_samples

# ============================================================
# PyTorch Dataset
# ============================================================
class OttomanHTRDataset(Dataset):
    def __init__(self, samples, processor):
        self.samples   = samples
        self.processor = processor

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        try:
            image = Image.open(sample["image"]).convert("RGB")
        except Exception:
            image = Image.new("RGB", (224, 32), (255, 255, 255))

        ground_truth = sample["text"]

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text",  "text": PROMPT_TEXT}
                ]
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": ground_truth}]
            }
        ]

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )

        inputs = self.processor(
            text=[text],
            images=[image],
            padding=False,
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
            return_tensors="pt"
        )

        pixel_values = inputs["pixel_values"]
        if pixel_values.ndim == 3:
            pixel_values = pixel_values.squeeze(0)

        image_grid_thw = inputs.get("image_grid_thw", None)
        if image_grid_thw is not None:
            if image_grid_thw.ndim == 3:
                image_grid_thw = image_grid_thw.squeeze(0)
            elif image_grid_thw.ndim == 1:
                image_grid_thw = image_grid_thw.unsqueeze(0)

        return {
            "input_ids":      inputs["input_ids"].squeeze(0),
            "attention_mask": inputs["attention_mask"].squeeze(0),
            "pixel_values":   pixel_values,
            "image_grid_thw": image_grid_thw,
        }

# ============================================================
# DATA COLLATOR (dinamik padding + prompt loss masking)
# ============================================================
def data_collator(features):
    batch  = {}
    pad_id = (
        processor.tokenizer.pad_token_id
        if processor.tokenizer.pad_token_id is not None
        else processor.tokenizer.eos_token_id
    )

    input_ids      = [f["input_ids"]      for f in features]
    attention_mask = [f["attention_mask"] for f in features]
    batch["input_ids"]      = torch.nn.utils.rnn.pad_sequence(
        input_ids, batch_first=True, padding_value=pad_id
    )
    batch["attention_mask"] = torch.nn.utils.rnn.pad_sequence(
        attention_mask, batch_first=True, padding_value=0
    )

    pvs = [
        f["pixel_values"].squeeze(0) if f["pixel_values"].ndim == 3
        else f["pixel_values"]
        for f in features
    ]
    batch["pixel_values"] = torch.cat(pvs, dim=0)

    if features[0]["image_grid_thw"] is not None:
        thws = [
            f["image_grid_thw"].unsqueeze(0) if f["image_grid_thw"].ndim == 1
            else (
                f["image_grid_thw"].squeeze(0) if f["image_grid_thw"].ndim == 3
                else f["image_grid_thw"]
            )
            for f in features
        ]
        batch["image_grid_thw"] = torch.cat(thws, dim=0)

    labels = batch["input_ids"].clone()
    labels[labels == pad_id] = -100

    assistant_token_id = processor.tokenizer.convert_tokens_to_ids("<|im_start|>")
    if assistant_token_id is not None:
        for i, feature in enumerate(features):
            seq = feature["input_ids"]
            im_start_positions = (seq == assistant_token_id).nonzero(as_tuple=True)[0]
            if len(im_start_positions) > 0:
                prompt_end_idx    = im_start_positions[-1].item()
                actual_mask_limit = min(len(seq), prompt_end_idx + 3)
                labels[i, :actual_mask_limit] = -100

    batch["labels"] = labels
    return batch

# ============================================================
# CER / WER METRİĞİ
# ============================================================
def preprocess_logits_for_metrics(logits, labels):
    """Logit tensörünü (B, L, V) → token ID (B, L) boyutuna indirger."""
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits.argmax(dim=-1)

def compute_metrics(eval_pred):
    """Causal LM kaydırma (shift) düzeltmesi ile metrikleri hesaplar."""
    pred_ids, labels = eval_pred

    shifted_preds  = pred_ids[:, 1:]
    shifted_labels = labels[:, 1:]

    pad_id = (
        processor.tokenizer.pad_token_id
        if processor.tokenizer.pad_token_id is not None
        else processor.tokenizer.eos_token_id
    )

    all_cer = []
    all_wer = []

    for pred_row, label_row in zip(shifted_preds, shifted_labels):
        label_mask = label_row != -100
        if not label_mask.any():
            continue

        label_ids = label_row[label_mask]
        pred_ids_ = pred_row[label_mask]

        label_ids = label_ids[label_ids != pad_id]
        pred_ids_ = pred_ids_[pred_ids_ != pad_id]

        ref_text = processor.tokenizer.decode(
            label_ids, skip_special_tokens=True
        ).strip()
        hyp_text = processor.tokenizer.decode(
            pred_ids_, skip_special_tokens=True
        ).strip()

        if not ref_text:
            continue

        if JIWER_AVAILABLE:
            try:
                all_cer.append(cer(ref_text, hyp_text))
                all_wer.append(wer(ref_text, hyp_text))
            except Exception:
                pass
        else:
            import difflib
            sim = difflib.SequenceMatcher(None, ref_text, hyp_text).ratio()
            all_cer.append(1.0 - sim)

    metrics = {}
    if all_cer:
        metrics["cer"] = float(np.mean(all_cer))
    if all_wer:
        metrics["wer"] = float(np.mean(all_wer))

    return metrics

# ============================================================
# 3. MODEL VE İŞLEMCİ YÜKLEME
# ============================================================
print("🚀 Model ve İşlemci yükleniyor...")
processor = AutoProcessor.from_pretrained(MODEL_NAME, trust_remote_code=True)

min_pixels = 3136
max_pixels = 256 * 28 * 28
processor.image_processor.min_pixels = min_pixels
processor.image_processor.max_pixels = max_pixels
print(f"✅ Görsel İşlemci limitleri: min={min_pixels}, max={max_pixels}")

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)

if not model.config.tie_word_embeddings:
    embed_weight   = model.model.language_model.embed_tokens.weight
    lm_head_weight = model.lm_head.weight
    if embed_weight.shape == lm_head_weight.shape:
        model.lm_head.weight = embed_weight
        print("✅ lm_head → embed_tokens bağlandı.")
    else:
        print(f"⚠️ Şekil uyuşmazlığı: embed={embed_weight.shape} | lm_head={lm_head_weight.shape}")
else:
    print("ℹ️ tie_word_embeddings=True, ek düzeltme gerekmez.")

# ============================================================
# ⚡ OPTİMİZASYON: Gradient checkpointing DEVRE DIŞI
# 80 GB VRAM ile ara aktivasyonları bellekte tutmak daha verimli.
# Bu değişiklik tek başına ~%25-30 hız artışı sağlar.
# ============================================================
# model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
print("ℹ️ Gradient checkpointing DEVRE DIŞI — 80 GB VRAM ile gerek yok, ~%25-30 hız artışı.")

target_modules = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
    "qkv", "fc1", "fc2", "proj"
]

peft_config = LoraConfig(
    r=32,
    lora_alpha=64,
    target_modules=target_modules,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, peft_config)
print("✅ LoRA eğitime hazır.")
model.print_trainable_parameters()

# ============================================================
# NOT: torch.compile bu model için uygun değil.
# VL modellerde değişken görsel boyutları her seferinde yeniden
# derlemeye neden olur → net hız kazancı yok, sadece gecikme.
# ============================================================

# ============================================================
# 4. EĞİTİM
# ============================================================
train_samples, val_samples = prepare_dataset_lists()
train_dataset = OttomanHTRDataset(train_samples, processor)
val_dataset   = OttomanHTRDataset(val_samples,   processor)

os.makedirs(OUTPUT_DIR, exist_ok=True)

BEST_METRIC = "eval_cer" if JIWER_AVAILABLE else "eval_loss"
print(f"📊 Erken durdurma metriği: {BEST_METRIC}")

# ============================================================
# ⚡ OPTİMİZASYON: TrainingArguments
# - Batch size: 8 → 16 (2x daha fazla veri GPU'ya tek seferde)
# - Gradient accumulation: 4 → 2 (efektif batch size aynı: 16×2=32)
# - DataLoader workers: 4 → 8, prefetch_factor=4
# - Toplam step sayısı ~yarıya iner (3605 → ~1803)
# ============================================================
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,

    per_device_train_batch_size=14,       # ← 8'den 16'ya
    per_device_eval_batch_size=16,        # ← 8'den 16'ya
    gradient_accumulation_steps=2,        # ← 4'ten 2'ye (efektif BS=32 korunuyor)

    learning_rate=3e-5,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,

    logging_steps=25,                     # ← 50'den 25'e (step sayısı yarılandığı için)
    eval_strategy="steps",
    eval_steps=125,                       # ← 250'den 125'e (step sayısı yarılandığı için)
    save_steps=125,                       # ← 250'den 125'e
    num_train_epochs=5,

    fp16=False,
    bf16=True,
    tf32=True,
    optim="adamw_torch",
    max_grad_norm=1.0,

    save_total_limit=3,
    load_best_model_at_end=True,
    metric_for_best_model=BEST_METRIC,
    greater_is_better=False,

    dataloader_num_workers=8,             # ← 4'ten 8'e
    dataloader_pin_memory=True,
    dataloader_prefetch_factor=4,         # ← YENİ: CPU veri hazırlığı GPU'nun önünde
    remove_unused_columns=False,          # ← torch.compile ile zorunlu (aksi halde KeyError)
    report_to="none"
)

callbacks = [EarlyStoppingCallback(early_stopping_patience=5)]

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    preprocess_logits_for_metrics=preprocess_logits_for_metrics,
    callbacks=callbacks
)

print("🎯 25K Verili Osmanlıca HTR Eğitimi Başlatılıyor (OPTİMİZE)...")
print(f"   📦 Batch size: 16 | Grad accum: 2 | Efektif BS: 32")
print(f"   🧠 Gradient checkpointing: KAPALI")
print(f"   🔧 DataLoader workers: 8 | Prefetch: 4")
trainer.train()

final_path = os.path.join(OUTPUT_DIR, "final_ottoman_adapter_v4")
print(f"💾 Adaptör kaydediliyor: {final_path}")
trainer.save_model(final_path)
processor.save_pretrained(final_path)
print("✅ Eğitim başarıyla tamamlandı.")
