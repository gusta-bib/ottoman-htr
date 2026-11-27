# -*- coding: utf-8 -*-
"""EXECUTED training script of Azra 2-matched (run 2026-09-13 on a single GPU), copied verbatim. Its output adapter
`arabic_ocr_v3_rika_lora16_adapter` and the merged model are the released Azra 2-matched; the log is
`training_logs/azra2_matched_training_log.txt`. The maintained, runnable equivalent is
`training_and_evaluation/training/train_azra_lora_hf.py --regime azra2_matched`."""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
OSMANLICA RİKA HİTTR OCR - ARABIC-ENGLISH-HANDWRITTEN-OCR-V3 FINE-TUNING SCRIPT
================================================================================
Temel Model     : /home/fatih/Documents/ottoman/Arabic-English-handwritten-OCR-v3
                  (Qwen2.5-VL-3B tabanlı, Arap/Osmanlı el yazısı uzmanı)
Veri Seti       : /home/fatih/Documents/ottoman/data-set/rika_line
                  (Google Drive 001 ve 002 çok parçalı Riqa hatlı satır veri seti)
Hedef Donanım   : NVIDIA GeForce RTX 4070 Ti SUPER (16 GB VRAM)
VRAM Tasarrufu  : BF16 + Gradient Checkpointing (use_reentrant=False)
                  + FlashAttention-2 / SDPA + 8-bit AdamW
                  + PyTorch Segment Bellek Tahsisi + Logits-to-keep Trainer
                  + Prompt Loss Masking (-100)

Hiperparametreler & Ayarlar:
  - LoRA Rank (r)          : 16
  - LoRA Alpha             : 32
  - Target Modules         : Hibrit (LLM: q, k, v, o, gate, up, down | Vision ViT: qkv, fc1, fc2)
  - Learning Rate          : 1e-5
  - Per-Device Batch Size  : 1
  - Gradient Accumulation  : 16 (Efektif Batch Size = 16)
  - Optimizer              : adamw_8bit
  - Model Yükleme          : BF16 (torch.bfloat16, quantization YOK)
  - Gradient Checkpointing : AÇIK (use_reentrant=False)
  - Mimari Düzeltme        : lm_head -> embed_tokens bağlama (Missing checkpoint fix - PP-8 / Azra 1 & 2)
  - Min Pixels             : 256 * 28 * 28 = 200.704 px (~200k px)
  - Max Pixels             : 768 * 28 * 28 = 602.112 px (~600k px)
  - Early Stopping Kriteri : eval_loss (Azra 1 ile tutarlı) / Opsiyonel: eval_cer
================================================================================
"""

import os
import sys

# ============================================================
# 0. CUDA & ALLOCATOR OPTİMİZASYONLARI (import torch öncesi!)
# ============================================================
# Bellek parçalanmasını (fragmentation) önler ve 16GB VRAM'de OOM riskini minimize eder
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import gc
import time
import glob
import math
import random
import inspect
import numpy as np
from PIL import Image, ImageFile
import torch
from torch.utils.data import Dataset
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    BitsAndBytesConfig
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    PeftModel
)

# Kesik / bozuk resimlerde çökme yaşamamak için Pillow toleransı
ImageFile.LOAD_TRUNCATED_IMAGES = True

# TorchAO Uyumsuzluk Yaması (PEFT ile çakışmayı önler)
try:
    import peft.import_utils
    peft.import_utils.is_torchao_available = lambda: False
except Exception:
    pass

# CER / WER Metrik Kütüphanesi Kontrolü
try:
    import jiwer
    JIWER_AVAILABLE = True
except ImportError:
    JIWER_AVAILABLE = False
    print("⚠️ 'jiwer' kütüphanesi bulunamadı! pip install jiwer önerilir.")

# ============================================================
# 1. HİPERPARAMETRELER VE DİZİN YAPILANDIRMASI
# ============================================================
MODEL_PATH = "/home/fatih/Documents/ottoman/Arabic-English-handwritten-OCR-v3"

# Rika Hattı Veri Seti Kök Dizini (001 ve 002 Google Drive alt klasörlerini otomatik kapsar)
DATASET_ROOT = "/home/fatih/Documents/ottoman/data-set/rika_line"

# Çıktı ve Checkpoint Dizinleri
OUTPUT_LORA_DIR   = "/home/fatih/Documents/ottoman/models/arabic_ocr_v3_rika_lora16_adapter"
CHECKPOINTS_DIR   = "/home/fatih/Documents/ottoman/models/arabic_ocr_v3_rika_lora16_checkpoints"
MERGED_OUTPUT_DIR = "/home/fatih/Documents/ottoman/models/arabic_ocr_v3_rika_lora16_merged"

os.makedirs(OUTPUT_LORA_DIR, exist_ok=True)
os.makedirs(CHECKPOINTS_DIR, exist_ok=True)

# ------------------------------------------------------------
# HİPERPARAMETRELER (Kullanıcı Talepleri Doğrultusunda)
# ------------------------------------------------------------
LORA_R            = 16       # LoRA Rank
LORA_ALPHA        = 32       # LoRA Alpha
LEARNING_RATE     = 1e-5     # Öğrenme Oranı (1e-5)
BATCH_SIZE        = 1        # Batch Size: 1
GRAD_ACCUM_STEPS  = 16       # Gradient Accumulation: 16 (Efektif BS = 16)
NUM_EPOCHS        = 5        # Maksimum Epoch Sayısı
WARMUP_RATIO      = 0.05     # Isınma adımı oranı
WEIGHT_DECAY      = 0.01     # Ağırlık sönümü

# ------------------------------------------------------------
# ERKEN DURDURMA & EN İYİ MODEL METRİĞİ SEÇİMİ
# ------------------------------------------------------------
# NOT:
# - "loss" (eval_loss) : Azra 1 eğitimi ile birebir tutarlıdır. Dil modeli çapraz entropi kaybını izler.
# - "cer"  (eval_cer)  : OCR literatüründe doğrudan karakter hata oranını izlediği için daha savunulabilir metriktir.
# Varsayılan olarak "loss" (eval_loss) seçilmiştir. İstenirse BEST_METRIC = "cer" yapılabilir.
BEST_METRIC = "loss"   # "loss" (eval_loss için) veya "cer" (eval_cer için)
GREATER_IS_BETTER = False
EARLY_STOPPING_PATIENCE = 6  # 6 değerlendirme adımı boyunca iyileşme olmazsa durdur

# ------------------------------------------------------------
# GÖRSEL VE METİN SINIRLARI (Image Processor Sınırları - VRAM Koruma)
# ------------------------------------------------------------
# min_pixels: 256 * 28 * 28 = 200.704 piksel (~200k piksel)
# max_pixels: 768 * 28 * 28 = 602.112 piksel (~600k piksel)
MIN_PIXELS = 256 * 28 * 28   # 200.704 px (~200k px)
MAX_PIXELS = 768 * 28 * 28   # 602.112 px (~600k px)
MAX_SEQ_LENGTH = 512         # Tek satır Osmanlıca metin için fazlasıyla yeterli uzunluk

PROMPT_TEXT = (
    "Aşağıdaki görselde yer alan Osmanlı Türkçesi (Riqa hattı) el yazısı "
    "metnin birebir transkripsiyonunu yazınız:"
)

# ============================================================
# 2. VERİ SETİ TARAMA VE ÇOK PARÇALI KLASÖR BİRLEŞTİRME
# ============================================================
def load_split_from_folder(folder_path):
    """
    Bir klasördeki (.png, .jpg vb.) görseller ile aynı kök adlı (.txt)
    etiket dosyalarını hızlı set lookup yöntemiyle eşleştirir.
    """
    samples = []
    if not os.path.exists(folder_path):
        return samples

    valid_exts = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.webp')
    with os.scandir(folder_path) as entries:
        files = {e.name for e in entries if e.is_file()}

    for fname in sorted(files):
        if fname.lower().endswith(valid_exts):
            stem = os.path.splitext(fname)[0]
            txt_name = stem + ".txt"
            if txt_name in files:
                img_path = os.path.join(folder_path, fname)
                txt_path = os.path.join(folder_path, txt_name)
                try:
                    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
                        gt_text = f.read().strip()
                    if gt_text:
                        samples.append({
                            "image": img_path,
                            "text": gt_text
                        })
                except Exception as e:
                    print(f"⚠️ Dosya okuma uyarısı ({txt_path}): {e}")

    return samples

def prepare_rika_dataset(dataset_root):
    """
    rika_line altındaki Google Drive çok parçalı indirmelerini (001, 002 vb.)
    otomatik olarak tespit eder ve train, val, test parçalarını birleştirir.
    """
    train_samples = []
    val_samples   = []
    test_samples  = []

    print(f"🔍 '{dataset_root}' altındaki veri klasörleri taranıyor...")

    for root, dirs, files in os.walk(dataset_root):
        folder_name = os.path.basename(root).lower()
        if folder_name == "train":
            s = load_split_from_folder(root)
            train_samples.extend(s)
            print(f"  📁 [Train Bulundu]: {root} -> {len(s):,} örnek")
        elif folder_name == "val":
            s = load_split_from_folder(root)
            val_samples.extend(s)
            print(f"  📁 [Val Bulundu]  : {root} -> {len(s):,} örnek")
        elif folder_name == "test":
            s = load_split_from_folder(root)
            test_samples.extend(s)
            print(f"  📁 [Test Bulundu] : {root} -> {len(s):,} örnek")

    # Eğer özel train/val klasörleri bulunamazsa düz klasör mantığıyla tara ve böl
    if not train_samples:
        print(f"ℹ️ train/val alt klasörleri bulunamadı, düz klasör olarak taranıyor...")
        all_samples = load_split_from_folder(dataset_root)
        random.seed(42)
        random.shuffle(all_samples)
        n = len(all_samples)
        n_test = int(n * 0.05)
        n_val = int(n * 0.05)
        n_train = n - n_val - n_test
        train_samples = all_samples[:n_train]
        val_samples   = all_samples[n_train:n_train + n_val]
        test_samples  = all_samples[n_train + n_val:]

    return train_samples, val_samples, test_samples

# ============================================================
# 3. PYTORCH DATASET VE COLLATOR
# ============================================================
class RikaHTRDataset(Dataset):
    def __init__(self, samples, processor):
        self.samples = samples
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
            messages,
            tokenize=False,
            add_generation_prompt=False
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

class RikaHTRDataCollator:
    """
    Dinamik padding ve Prompt Masking uygulayan collator.
    Prompt token'larının loss değeri -100 yapılarak yalnızca modelin
    hedef Osmanlıca transkripsiyonu üretirken loss hesaplaması sağlanır.
    """
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, features):
        batch = {}
        pad_id = (
            self.processor.tokenizer.pad_token_id
            if self.processor.tokenizer.pad_token_id is not None
            else self.processor.tokenizer.eos_token_id
        )

        input_ids      = [f["input_ids"]      for f in features]
        attention_mask = [f["attention_mask"] for f in features]

        batch["input_ids"] = torch.nn.utils.rnn.pad_sequence(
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

        # Labels ve Prompt Maskeleme (-100)
        labels = batch["input_ids"].clone()
        labels[labels == pad_id] = -100

        assistant_token_id = self.processor.tokenizer.convert_tokens_to_ids("<|im_start|>")
        if assistant_token_id is not None and assistant_token_id != self.processor.tokenizer.unk_token_id:
            for i, feature in enumerate(features):
                seq = feature["input_ids"]
                im_start_positions = (seq == assistant_token_id).nonzero(as_tuple=True)[0]
                if len(im_start_positions) > 0:
                    prompt_end_idx = im_start_positions[-1].item()
                    actual_mask_limit = min(len(seq), prompt_end_idx + 3)
                    labels[i, :actual_mask_limit] = -100

        batch["labels"] = labels
        return batch

# ============================================================
# 4. VRAM OPTİMİZE EDİLMİŞ TRAINER (LOGITS_TO_KEEP)
# ============================================================
class VRAMOptimizedTrainer(Trainer):
    """
    compute_loss ve prediction_step aşamalarında devasa logit tensörünün
    (Batch x Seq_Len x 151.936) VRAM'i tüketmesini önlemek için
    sadece etiketlenen hedef token'ların logit'lerini tutar.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        try:
            self.supports_logits_to_keep = "logits_to_keep" in inspect.signature(self.model.forward).parameters
        except Exception:
            self.supports_logits_to_keep = False

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")
        if labels is None:
            return super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)

        valid_mask = (labels != -100)
        num_target_tokens = max(1, valid_mask.sum().item())
        logits_to_keep = min(inputs["input_ids"].shape[1], num_target_tokens + 1)

        model_inputs = {k: v for k, v in inputs.items() if k != "labels"}
        if self.supports_logits_to_keep:
            model_inputs["logits_to_keep"] = logits_to_keep

        outputs = model(**model_inputs)
        logits = outputs.logits

        if not self.supports_logits_to_keep and logits.shape[1] > logits_to_keep:
            logits = logits[:, -logits_to_keep:, :]

        shift_logits = logits[..., :-1, :].contiguous().float()
        target_labels = labels[..., -logits.shape[1]:]
        shift_labels = target_labels[..., 1:].contiguous()

        loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100)
        loss = loss_fct(shift_logits.view(-1, shift_logits.shape[-1]), shift_labels.view(-1))

        return (loss, outputs) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        labels = inputs.get("labels")
        if labels is None:
            return super().prediction_step(model, inputs, prediction_loss_only, ignore_keys=ignore_keys)

        with torch.no_grad():
            valid_mask = (labels != -100)
            num_target_tokens = max(1, valid_mask.sum().item())
            logits_to_keep = min(inputs["input_ids"].shape[1], num_target_tokens + 1)

            model_inputs = {k: v for k, v in inputs.items() if k != "labels"}
            if self.supports_logits_to_keep:
                model_inputs["logits_to_keep"] = logits_to_keep

            outputs = model(**model_inputs)
            logits = outputs.logits

            if not self.supports_logits_to_keep and logits.shape[1] > logits_to_keep:
                logits = logits[:, -logits_to_keep:, :]

            shift_logits = logits[..., :-1, :].contiguous().float()
            target_labels = labels[..., -logits.shape[1]:]
            shift_labels = target_labels[..., 1:].contiguous()

            loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(shift_logits.view(-1, shift_logits.shape[-1]), shift_labels.view(-1))

            if prediction_loss_only:
                return (loss, None, None)

            preds = shift_logits.argmax(dim=-1)
            return (loss, preds, shift_labels)

# ============================================================
# 5. DEĞERLENDİRME METRİKLERİ (CER & WER)
# ============================================================
def get_compute_metrics_fn(processor):
    def compute_metrics(eval_pred):
        pred_ids, labels = eval_pred
        pad_id = (
            processor.tokenizer.pad_token_id
            if processor.tokenizer.pad_token_id is not None
            else processor.tokenizer.eos_token_id
        )

        all_cer, all_wer = [], []
        for pred_row, label_row in zip(pred_ids, labels):
            label_mask = label_row != -100
            if not label_mask.any():
                continue

            label_ids = label_row[label_mask]
            pred_ids_ = pred_row[label_mask]

            label_ids = label_ids[label_ids != pad_id]
            pred_ids_ = pred_ids_[pred_ids_ != pad_id]

            ref_text = processor.tokenizer.decode(label_ids, skip_special_tokens=True).strip()
            hyp_text = processor.tokenizer.decode(pred_ids_, skip_special_tokens=True).strip()

            if ref_text:
                if JIWER_AVAILABLE:
                    all_cer.append(jiwer.cer(ref_text, hyp_text))
                    all_wer.append(jiwer.wer(ref_text, hyp_text))
                else:
                    import difflib
                    sim = difflib.SequenceMatcher(None, ref_text, hyp_text).ratio()
                    all_cer.append(1.0 - sim)
                    all_wer.append(1.0 - sim)

        return {
            "cer": round(float(np.mean(all_cer)), 4) if all_cer else 1.0,
            "wer": round(float(np.mean(all_wer)), 4) if all_wer else 1.0,
        }
    return compute_metrics

# ============================================================
# 6. ANA ÇALIŞTIRMA VE EĞİTİM DÖNGÜSÜ
# ============================================================
def main():
    print("=" * 80)
    print("🎯 OSMANLICA RİKA OCR - ARABIC-ENGLISH-OCR-V3 FINE-TUNING")
    print(f"📌 Model Tabanı         : {MODEL_PATH}")
    print(f"📌 Veri Seti Dizin Kökü : {DATASET_ROOT}")
    print(f"📌 LoRA Parametreleri   : r={LORA_R}, alpha={LORA_ALPHA}, target=Hibrit (LLM: 7 katman + Vision: qkv, fc1, fc2)")
    print(f"📌 Görsel Sınırları     : min={MIN_PIXELS:,} px, max={MAX_PIXELS:,} px (Image Processor)")
    print(f"📌 Öğrenme Oranı (LR)   : {LEARNING_RATE}")
    print(f"📌 Batch Boyutu         : {BATCH_SIZE} (Grad Accum: {GRAD_ACCUM_STEPS}, Efektif BS: {BATCH_SIZE * GRAD_ACCUM_STEPS})")
    print(f"📌 Erken Durdurma       : {BEST_METRIC} ({'eval_loss' if BEST_METRIC == 'loss' else 'eval_cer'})")
    print(f"📌 Mimari Düzeltme      : lm_head -> embed_tokens bağlama (PP-8 / Azra 1 & 2)")
    print(f"📌 Donanım Optimizasyonu: BF16 + Gradient Checkpointing + 8-bit AdamW + VRAM-Optimized Trainer")
    print("=" * 80)

    # 1. Veri Setini Yükle (001 ve 002 çok parçalı Google Drive indirmelerini birleştirir)
    if not os.path.exists(DATASET_ROOT):
        print(f"\n❌ HATA: Veri seti dizini bulunamadı: {DATASET_ROOT}")
        sys.exit(1)

    train_samples, val_samples, test_samples = prepare_rika_dataset(DATASET_ROOT)
    print(f"\n📊 TOPLAM Eğitim Seti (Train)  : {len(train_samples):,} örnek")
    print(f"📊 TOPLAM Doğrulama Seti (Val) : {len(val_samples):,} örnek")
    if test_samples:
        print(f"📊 TOPLAM Test Seti (Test)     : {len(test_samples):,} örnek")

    if len(train_samples) == 0:
        print("❌ HATA: Train veri setinde geçerli görsel/metin çifti bulunamadı!")
        sys.exit(1)

    # 2. AutoProcessor Yapılandırması (Image Processor Sınırları)
    print("\n⏳ AutoProcessor yükleniyor...")
    processor = AutoProcessor.from_pretrained(
        MODEL_PATH,
        min_pixels=MIN_PIXELS,
        max_pixels=MAX_PIXELS,
        trust_remote_code=True
    )
    if hasattr(processor, "image_processor"):
        processor.image_processor.min_pixels = MIN_PIXELS
        processor.image_processor.max_pixels = MAX_PIXELS
        print(f"✅ processor.image_processor sınırları ayarlandı: min={processor.image_processor.min_pixels:,} px, max={processor.image_processor.max_pixels:,} px")

    # 3. 4-bit NF4 Quantization ile Modeli Yükleme
    print("⏳ Model BF16 formatında GPU'ya yükleniyor...")

    attn_impl = "flash_attention_2"
    try:
        import flash_attn
    except ImportError:
        print("ℹ️ flash_attn paketi kurulu değil, PyTorch yerel 'sdpa' kullanılacak.")
        attn_impl = "sdpa"

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation=attn_impl
    )

    # ============================================================
    # 🔴 KRİTİK DÜZELTME: lm_head — embed_tokens BAĞLAMA (PP-8 / Azra 1 & 2 Mimarisi)
    # ============================================================
    # sherif1313/Arabic-English-handwritten-OCR-v3 checkpoint'inde
    # config.json içinde "tie_word_embeddings": false olarak ayarlanmış,
    # ancak modelin lm_head.weight (çıkış projeksiyon katmanı ağırlığı) dosyalara kaydedilmemiştir (MISSING).
    # HuggingFace transformers kütüphanesi tie_word_embeddings=False gördüğünde ve
    # ağırlık eksik olduğunda lm_head katmanını RASTGELE sayılarla (random weights) başlatır.
    # Bu durum, modelin çıkış katmanının eğitilmemiş olmasına ve anlamsız gürültü üretmesine yol açar.
    # LoRA uygulanmadan ÖNCE lm_head ağırlığı embed_tokens'a açıkça bağlanır:
    if not model.config.tie_word_embeddings:
        if hasattr(model.model, "language_model") and hasattr(model.model.language_model, "embed_tokens"):
            embed_weight = model.model.language_model.embed_tokens.weight
        elif hasattr(model.model, "embed_tokens"):
            embed_weight = model.model.embed_tokens.weight
        elif hasattr(model, "get_input_embeddings"):
            embed_weight = model.get_input_embeddings().weight
        else:
            embed_weight = None

        lm_head_weight = model.lm_head.weight
        if embed_weight is not None and embed_weight.shape == lm_head_weight.shape:
            model.lm_head.weight = embed_weight
            print("✅ lm_head manuel olarak embed_tokens'a bağlandı (checkpoint eksikliği düzeltildi).")
        else:
            print(f"⚠️ UYARI: Şekiller uyuşmuyor! embed={getattr(embed_weight, 'shape', None)} vs lm_head={lm_head_weight.shape}")
    else:
        print("ℹ️ tie_word_embeddings zaten True, ek düzeltmeye gerek yok.")

    # Gradient Checkpointing AÇIK (aktivasyonlar yeniden hesaplanır → VRAM tasarrufu)
    # use_reentrant=False: modern PyTorch autograd ile uyumlu, daha stabil.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False  # gradient checkpointing ile use_cache birlikte kullanılamaz
    print("✅ Gradient Checkpointing AÇIK (use_reentrant=False), use_cache=False")

    # 4. LoRA Adaptörü Ekleme (Hibrit: Vision Encoder + LLM)
    # Hedef Vision Encoder Katmanları:
    #   - qkv: Vision Transformer bloklarındaki tümleşik Attention projeksiyon katmanları
    #   - fc1, fc2: Vision Transformer bloklarındaki MLP (Feed-Forward) katmanları
    #   (Çakışma/çökme risklerini engellemek için proj ve merger katmanları hedef dışında tutulmuştur)
    # Hedef Dil Modeli (LLM) Katmanları:
    #   - Attention projeksiyonları: q_proj, k_proj, v_proj, o_proj
    #   - MLP / Feed-Forward projeksiyonları: gate_proj, up_proj, down_proj
    TARGET_MODULES = [
        # LLM Katmanları
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        # Vision Encoder Katmanları
        "qkv", "fc1", "fc2"
    ]
    print(f"⏳ LoRA Adaptörleri ekleniyor (r={LORA_R}, alpha={LORA_ALPHA})...")
    print(f"🎯 Hedef Katmanlar ({len(TARGET_MODULES)} adet): {TARGET_MODULES}")
    peft_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=TARGET_MODULES,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, peft_config)

    # lm_head ve embed_tokens katmanlarını dondur (bellek ve stabilite)
    for name, param in model.named_parameters():
        if ("lm_head" in name or "embed_tokens" in name) and "lora_" not in name:
            param.requires_grad = False

    print("✅ lm_head & embed_tokens donduruldu.")
    model.print_trainable_parameters()

    # 5. Dataset ve Collator Başlatma
    train_dataset = RikaHTRDataset(train_samples, processor)
    val_dataset   = RikaHTRDataset(val_samples,   processor)
    collator      = RikaHTRDataCollator(processor)
    compute_metrics_fn = get_compute_metrics_fn(processor)

    # 6. TrainingArguments (Hiperparametreler)
    training_args = TrainingArguments(
        output_dir=CHECKPOINTS_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        eval_accumulation_steps=1,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",
        warmup_ratio=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,
        max_grad_norm=1.0,
        num_train_epochs=NUM_EPOCHS,
        logging_steps=25,
        eval_strategy="steps",
        eval_steps=250,
        save_strategy="steps",
        save_steps=250,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model=BEST_METRIC,
        greater_is_better=GREATER_IS_BETTER,
        fp16=False,
        bf16=True,
        tf32=True,
        optim="adamw_8bit",            # 8-bit AdamW optimizer VRAM tasarrufu sağlar
        dataloader_num_workers=2,
        dataloader_pin_memory=True,
        remove_unused_columns=False,
        report_to="none"
    )

    callbacks = [EarlyStoppingCallback(early_stopping_patience=EARLY_STOPPING_PATIENCE)]

    # 7. Trainer Başlatma
    trainer = VRAMOptimizedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collator,
        compute_metrics=compute_metrics_fn,
        callbacks=callbacks
    )

    # 8. Kaldığı Yerden Devam Etme (Resume Checkpoint) Kontrolü
    resume_ckpt = None
    existing_ckpts = sorted(
        glob.glob(os.path.join(CHECKPOINTS_DIR, "checkpoint-*")),
        key=lambda p: int(p.split("-")[-1]) if p.split("-")[-1].isdigit() else 0
    )
    if existing_ckpts:
        resume_ckpt = existing_ckpts[-1]
        print(f"♻️ Mevcut checkpoint bulundu, devam edilecek: {resume_ckpt}")
    else:
        print("🆕 Checkpoint bulunamadı, eğitim sıfırdan başlayacak.")

    # 9. Eğitimi Gerçekleştir
    print("\n" + "=" * 80)
    print("🔥 FINE-TUNING BAŞLATILIYOR...")
    print("=" * 80)
    start_time = time.time()
    trainer.train(resume_from_checkpoint=resume_ckpt)
    total_time = time.time() - start_time
    print(f"\n✅ Eğitim Başarıyla Tamamlandı! Toplam Süre: {total_time / 3600:.2f} saat.")

    # 10. En İyi LoRA Adaptörünü Kaydet
    print(f"\n💾 En İyi LoRA Adaptörü Kaydediliyor: {OUTPUT_LORA_DIR}")
    trainer.save_model(OUTPUT_LORA_DIR)
    processor.save_pretrained(OUTPUT_LORA_DIR)

    # 11. Standalone BF16 Model Merge (Opsiyonel ama Tavsiye Edilir)
    print("\n" + "=" * 80)
    print("🔄 NİHAİ MODEL MERGE İŞLEMİ (LoRA + Base Model -> Standalone BF16)...")
    print("=" * 80)
    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()

    try:
        print("⏳ Temel model RAM/CPU'ya yükleniyor...")
        base_model_reload = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.bfloat16,
            device_map="cpu",
            trust_remote_code=True
        )

        # Merge öncesi base modelde de lm_head — embed_tokens bağlama düzeltmesini uygula
        if not base_model_reload.config.tie_word_embeddings:
            if hasattr(base_model_reload.model, "language_model") and hasattr(base_model_reload.model.language_model, "embed_tokens"):
                b_embed = base_model_reload.model.language_model.embed_tokens.weight
            elif hasattr(base_model_reload.model, "embed_tokens"):
                b_embed = base_model_reload.model.embed_tokens.weight
            elif hasattr(base_model_reload, "get_input_embeddings"):
                b_embed = base_model_reload.get_input_embeddings().weight
            else:
                b_embed = None
            if b_embed is not None and b_embed.shape == base_model_reload.lm_head.weight.shape:
                base_model_reload.lm_head.weight = b_embed
                print("✅ Merge öncesi base modelde lm_head manuel olarak embed_tokens'a bağlandı.")

        print("⏳ LoRA adaptörü yükleniyor ve ağırlıklar birleştiriliyor...")
        merged_model = PeftModel.from_pretrained(base_model_reload, OUTPUT_LORA_DIR)
        merged_model = merged_model.merge_and_unload()

        print(f"💾 Birleştirilmiş Model Kaydediliyor: {MERGED_OUTPUT_DIR}")
        os.makedirs(MERGED_OUTPUT_DIR, exist_ok=True)
        merged_model.save_pretrained(MERGED_OUTPUT_DIR, safe_serialization=True)
        processor.save_pretrained(MERGED_OUTPUT_DIR)
        print("✅ Merge işlemi başarıyla tamamlandı!")
    except Exception as e:
        print(f"⚠️ Merge sırasında hata oluştu (LoRA adaptörü güvenle kaydedilmiştir): {e}")

    print("\n" + "=" * 80)
    print(f"🎉 TÜM SÜREÇ TAMAMLANDI!")
    print(f"   ├─ En İyi LoRA Adaptörü : {OUTPUT_LORA_DIR}")
    print(f"   └─ Birleştirilmiş Model : {MERGED_OUTPUT_DIR}")
    print("=" * 80)

if __name__ == "__main__":
    main()
