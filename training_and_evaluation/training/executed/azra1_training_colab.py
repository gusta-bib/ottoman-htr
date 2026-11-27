# -*- coding: utf-8 -*-
"""EXECUTED code, exported verbatim from the Colab notebook `arabic fine-tunning.ipynb`, cell [27] (Azra 1 training).
Notebook shell commands are commented out. Kept for provenance; paths point to the authors' Google Drive. The maintained, runnable equivalent is
`training_and_evaluation/training/train_azra_lora_hf.py --regime azra1`."""

import os
import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback # Early Stopping eklendi
)

# ============================================================
# PILLOW KESİLMİŞ/BOZUK RESİM HATASI ÇÖZÜMÜ
# ============================================================
ImageFile.LOAD_TRUNCATED_IMAGES = True

# ============================================================
# TORCHAO UYUMSUZLUK HOTFIX (YAMA) ADIMI
# ============================================================
try:
    import peft.import_utils
    peft.import_utils.is_torchao_available = lambda: False
    print("✅ PEFT - torchao uyumsuzluk yaması başarıyla uygulandı.")
except ImportError:
    pass

from peft import LoraConfig, get_peft_model

# ============================================================
# 1. YAPILANDIRMA VE DİZİN TANIMLAMALARI
# ============================================================
MODEL_NAME = "sherif1313/Arabic-English-handwritten-OCR-v3"
OUTPUT_DIR = "/content/drive/MyDrive/Tübitak 3 - Ottoman Turkish/Modeller/ottoman_qwen_htr"

# Satır Bazlı Veri Seti Yolları
LINE_IMG_DIR = "/content/drive/MyDrive/Tübitak 3 - Ottoman Turkish/TB3/riqa/images"
LINE_TXT_DIR = "/content/drive/MyDrive/Tübitak 3 - Ottoman Turkish/TB3/riqa/ottoman"

# Sayfa Bazlı Veri Seti Yolları
PAGE_BASE_DIR = "/content/drive/MyDrive/Tübitak 3 - Ottoman Turkish/TB3/data-set/clean_dataset"
PAGE_TRAIN_IMG = os.path.join(PAGE_BASE_DIR, "train/images")
PAGE_TRAIN_TXT = os.path.join(PAGE_BASE_DIR, "train/annotations")
PAGE_VAL_IMG = os.path.join(PAGE_BASE_DIR, "val/images")
PAGE_VAL_TXT = os.path.join(PAGE_BASE_DIR, "val/annotations")

# Prompt Türkçeleştirildi ve bağlam eklendi
PROMPT_TEXT = "Aşağıdaki görselde yer alan Osmanlı Türkçesi (Riqa hattı) el yazısı metnin birebir transkripsiyonunu yazınız. Hiçbir kelimeyi atlamayın, eklemeyin veya değiştirmeyin:"

# ============================================================
# 2. VERİ SETİ HAZIRLAMA MANTIĞI
# ============================================================
def prepare_dataset_lists():
    train_samples = []
    val_samples = []

    # A. Satır Bazlı Verileri Eşleştirme (TRAIN verisi)
    line_train_count = 0
    for fname in sorted(os.listdir(LINE_IMG_DIR)):
        if fname.endswith('.png'):
            img_path = os.path.join(LINE_IMG_DIR, fname)
            txt_fname = fname.replace('.png', '.gt.txt')
            txt_path = os.path.join(LINE_TXT_DIR, txt_fname)

            if os.path.exists(txt_path):
                train_samples.append({"image": img_path, "text_path": txt_path})
                line_train_count += 1

    # B. Sayfa Bazlı Train Verilerini Eşleştirme
    page_train_count = 0
    for fname in sorted(os.listdir(PAGE_TRAIN_IMG)):
        if fname.endswith(('.jpg', '.png', '.jpeg')):
            img_path = os.path.join(PAGE_TRAIN_IMG, fname)
            base_name = os.path.splitext(fname)[0]
            txt_path = os.path.join(PAGE_TRAIN_TXT, base_name + '.txt')

            if os.path.exists(txt_path):
                train_samples.append({"image": img_path, "text_path": txt_path})
                page_train_count += 1

    # C. Sayfa Bazlı Validation Verilerini Eşleştirme
    page_val_count = 0
    for fname in sorted(os.listdir(PAGE_VAL_IMG)):
        if fname.endswith(('.jpg', '.png', '.jpeg')):
            img_path = os.path.join(PAGE_VAL_IMG, fname)
            base_name = os.path.splitext(fname)[0]
            txt_path = os.path.join(PAGE_VAL_TXT, base_name + '.txt')

            if os.path.exists(txt_path):
                val_samples.append({"image": img_path, "text_path": txt_path})
                page_val_count += 1

    print(f"✅ Eğitim Seti: {line_train_count} satır, {page_train_count} sayfa görseli.")
    print(f"✅ Doğrulama Seti: {page_val_count} sayfa görseli.")
    return train_samples, val_samples

# PyTorch Çok Modlu Veri Yükleyici Sınıfı
class OttomanHTRDataset(Dataset):
    def __init__(self, samples, processor):
        self.samples = samples
        self.processor = processor

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        try:
            image = Image.open(sample["image"]).convert("RGB")
        except Exception as e:
            print(f"\n⚠️ {sample['image']} yüklenirken hata oluştu: {e}. Boş resimle atlanıyor.")
            image = Image.new("RGB", (224, 224), (0, 0, 0))

        with open(sample["text_path"], "r", encoding="utf-8") as f:
            ground_truth = f.read().strip()

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": PROMPT_TEXT}
                ]
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": ground_truth}]
            }
        ]

        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        inputs = self.processor(text=[text], images=[image], padding=False, return_tensors="pt")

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
            "input_ids": inputs["input_ids"].squeeze(0),
            "attention_mask": inputs["attention_mask"].squeeze(0),
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw
        }

# ============================================================
# OPTİMİZE DATA COLLATOR (PROMPT LOSS MASKING)
# ============================================================
def data_collator(features):
    batch = {}
    pad_id = processor.tokenizer.pad_token_id if processor.tokenizer.pad_token_id is not None else processor.tokenizer.eos_token_id

    input_ids = [f["input_ids"] for f in features]
    attention_mask = [f["attention_mask"] for f in features]
    batch["input_ids"] = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=pad_id)
    batch["attention_mask"] = torch.nn.utils.rnn.pad_sequence(attention_mask, batch_first=True, padding_value=0)

    pvs = [f["pixel_values"].squeeze(0) if f["pixel_values"].ndim == 3 else f["pixel_values"] for f in features]
    batch["pixel_values"] = torch.cat(pvs, dim=0)

    if features[0]["image_grid_thw"] is not None:
        thws = [f["image_grid_thw"].unsqueeze(0) if f["image_grid_thw"].ndim == 1 else (f["image_grid_thw"].squeeze(0) if f["image_grid_thw"].ndim == 3 else f["image_grid_thw"]) for f in features]
        batch["image_grid_thw"] = torch.cat(thws, dim=0)

    labels = batch["input_ids"].clone()
    labels[labels == pad_id] = -100

    assistant_token_id = processor.tokenizer.convert_tokens_to_ids("<|im_start|>")
    if assistant_token_id is not None:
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
# 3. MODEL, PROCESSOR VE LORA YAPILANDIRMASI
# ============================================================
print("🚀 Model ve İşlemci yükleniyor...")
processor = AutoProcessor.from_pretrained(MODEL_NAME, trust_remote_code=True)

# Görsel İşlemci limitleri (OOM koruması)
min_pixels = 256 * 28 * 28      # ~ 200k pixels
max_pixels = 768 * 28 * 28      # ~ 600k pixels
processor.image_processor.min_pixels = min_pixels
processor.image_processor.max_pixels = max_pixels
print(f"✅ Görsel İşlemci limitleri ayarlandı: min_pixels={min_pixels}, max_pixels={max_pixels}")

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)

# ============================================================
# 🔴🔴🔴 KRİTİK DÜZELTME: lm_head — embed_tokens BAĞLAMA 🔴🔴🔴
# ============================================================
# sherif1313/Arabic-English-handwritten-OCR-v3 checkpoint'inde
# lm_head.weight eksik kaydedilmiş ve tie_word_embeddings=False
# olduğu için transformers bunu RASTGELE ağırlıklarla başlatıyor.
# Bu, modelin çıkış katmanının hiç eğitilmemiş olması demektir ve
# eğitim/inference'ta anlamsız (gürültü) çıktı üretilmesine yol açar.
# LoRA uygulanmadan ÖNCE bu düzeltmeyi yapıyoruz ki gövde katmanları
# DOĞRU bir çıkış katmanına göre eğitilsin.
if not model.config.tie_word_embeddings:
    embed_weight = model.model.language_model.embed_tokens.weight
    lm_head_weight = model.lm_head.weight
    if embed_weight.shape == lm_head_weight.shape:
        model.lm_head.weight = embed_weight
        print("✅ lm_head manuel olarak embed_tokens'a bağlandı (checkpoint eksikliği düzeltildi).")
    else:
        print(f"⚠️ UYARI: Şekiller uyuşmuyor! embed={embed_weight.shape} vs lm_head={lm_head_weight.shape}")
        print("   lm_head düzeltmesi YAPILAMADI. Eğitim sonucu güvenilir olmayabilir.")
else:
    print("ℹ️ tie_word_embeddings zaten True, ek düzeltmeye gerek yok.")

# Gradient Checkpointing (use_reentrant=False korundu)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

# 🟡 GÜVENLİ VE AKADEMİK LORA HEDEFLERİ
target_modules = [
    # ---- LLM (Dil Modeli) Katmanları ----
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",

    # ---- VISION (Görsel İşleyici) Katmanları ----
    "qkv",        # Vision Attention
    "fc1", "fc2", # Vision MLP

    # "proj" ve "merger" çakışma/çökme riski nedeniyle kasıtlı olarak dışarıda bırakıldı.
]

print(f"🎯 Çarpışma Riskinden Arındırılmış LoRA Hedefleri: {target_modules}")

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=target_modules,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, peft_config)
print("✅ Hibrit (LLM + Güvenli Vision) LoRA eğitime hazır.")
model.print_trainable_parameters()

# ============================================================
# 4. EĞİTİM BAŞLATMA PARAMETRELERİ
# ============================================================
train_samples, val_samples = prepare_dataset_lists()
train_dataset = OttomanHTRDataset(train_samples, processor)
val_dataset = OttomanHTRDataset(val_samples, processor)

os.makedirs(OUTPUT_DIR, exist_ok=True)

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=16,
    learning_rate=1e-5,
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=200,
    save_steps=200,
    num_train_epochs=5,
    fp16=False,
    bf16=True,
    tf32=True,
    optim="paged_adamw_8bit",
    max_grad_norm=0.5,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    logging_dir="./logs",
    report_to="none",
    dataloader_num_workers=2,
    dataloader_pin_memory=False
)

# Early Stopping: 3 ardışık değerlendirmede (200 * 3 = 600 adım) iyileşme olmazsa eğitimi durdurur
callbacks = [EarlyStoppingCallback(early_stopping_patience=3)]

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=data_collator,
    callbacks=callbacks
)

print("🎯 Osmanlıca HTR Ortak Fine-Tuning Eğitimi Başlatılıyor...")
trainer.train()

final_path = os.path.join(OUTPUT_DIR, "final_ottoman_adapter")
print(f"💾 Eğitim tamamlandı. Adaptör ağırlıkları kaydediliyor: {final_path}")
trainer.save_model(final_path)
processor.save_pretrained(final_path)
print("✅ İşlem başarıyla sonlandı.")
