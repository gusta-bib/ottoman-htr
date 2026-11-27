# -*- coding: utf-8 -*-
"""EXECUTED evaluation code (Azra 1 on MAKHZAN-142), exported from the Colab notebook `Azra_inference.ipynb`, cell [17].
Notebook shell commands are commented out; paths point to the authors' Google Drive. Metrics printed here are
line-averaged and are NOT the reported values (those come from master_evaluation_suite.py on the saved predictions)."""

import os
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, ImageFile
from tqdm import tqdm
from collections import Counter
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

# Metrik Kütüphaneleri
import jiwer
import sacrebleu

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

from peft import PeftModel

# ============================================================
# KLASÖR VE DOSYA YAPILANDIRMASI (OpenITI MAKHZAN)
# ============================================================
# Resimlerin (.png) ve Zemin Gerçeklik (.txt) dosyalarının bir arada bulunduğu klasör
DATA_DIR = "/content/drive/MyDrive/Tübitak 3 - Ottoman Turkish/Veri_Setleri/Line_Dataset/test"

# Çıktıların Kaydedileceği Makale Klasörü
OUTPUT_DIR = "/content/drive/MyDrive/Tübitak 3 - Ottoman Turkish/makale dosyaları/makale 1/Azra 1 sonuçları"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Çıktı Dosyaları ve Raporlar İçin Ön Ek
FILE_PREFIX = "Azra 1 modeli - OpenITI MAKHZAN üzerinde"

# ============================================================
# MODEL VE İŞLEMCİ YÜKLEME (AZRA 1)
# ============================================================
BASE_MODEL = "sherif1313/Arabic-English-handwritten-OCR-v3"
ADAPTER_PATH = "/content/drive/MyDrive/Tübitak 3 - Ottoman Turkish/Modeller/ottoman_qwen_htr/final_ottoman_adapter"

print("🚀 İşlemci ve Base Model yükleniyor...")
processor = AutoProcessor.from_pretrained(ADAPTER_PATH, trust_remote_code=True)

# Görsel İşlemci limitleri (Azra 1 Eğitim limitleriyle senkronize)
processor.image_processor.min_pixels = 256 * 28 * 28
processor.image_processor.max_pixels = 768 * 28 * 28

base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)

# ============================================================
# KRİTİK TEST YAMASI: lm_head BAĞLAMA (EĞİTİMDEKİ GİBİ)
# ============================================================
if not base_model.config.tie_word_embeddings:
    embed_weight = base_model.model.language_model.embed_tokens.weight
    lm_head_weight = base_model.lm_head.weight
    if embed_weight.shape == lm_head_weight.shape:
        base_model.lm_head.weight = embed_weight
        print("✅ lm_head manuel olarak embed_tokens'a bağlandı (Çıkarım kararlılığı sağlandı).")
    else:
        print("⚠️ UYARI: lm_head düzeltmesi yapılamadı! Çıktılar anlamsız olabilir.")
else:
    print("ℹ️ tie_word_embeddings=True, ek düzeltme gerekmez.")

print("💾 Eğitilmiş LoRA Adaptörü (Azra 1) yükleniyor...")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.config.use_cache = True
model.eval()

PROMPT_TEXT = "Aşağıdaki görselde yer alan Osmanlı Türkçesi (Riqa hattı) el yazısı metnin birebir transkripsiyonunu yazınız. Hiçbir kelimeyi atlamayın, eklemeyin veya değiştirmeyin:"

# ============================================================
# VERİ SETİ HİZALAMA (GÖRSEL VE GT METNİ EŞLEŞTİRME)
# ============================================================
print("\n📦 Veri seti taranıyor (OpenITI MAKHZAN)...")
image_files = sorted([f for f in os.listdir(DATA_DIR) if f.endswith(('.png', '.jpg', '.jpeg'))])

evaluation_pairs = []
skipped_count = 0

for img_name in image_files:
    base_name = os.path.splitext(img_name)[0]
    gt_name = f"{base_name}.txt"  # Yeni veri setinde GT dosya adı uzantısı sadece .txt

    img_path = os.path.join(DATA_DIR, img_name)
    gt_path = os.path.join(DATA_DIR, gt_name)

    if os.path.exists(gt_path):
        evaluation_pairs.append({
            "image_path": img_path,
            "gt_path": gt_path,
            "filename": img_name
        })
    else:
        skipped_count += 1

print(f"📊 Toplam eşleşen ve işleme alınacak test örneği sayısı: {len(evaluation_pairs)}")
if skipped_count > 0:
    print(f"⏭️ Atlanan (Ground Truth .txt dosyası bulunamayan) görsel sayısı: {skipped_count}")

if len(evaluation_pairs) == 0:
    raise ValueError("❌ HATA: İşlenecek görsel kalmadı. Klasör yollarını kontrol edin.")

# ============================================================
# TEKİL TAHMİN (INFERENCE) FONKSİYONU
# ============================================================
def predict(image_path):
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception:
        # Bozuk görsel durumunda eğitimdeki gibi beyaz yedek görsel oluştur
        image = Image.new("RGB", (224, 32), (255, 255, 255))

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": PROMPT_TEXT}
            ]
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], padding=False, return_tensors="pt").to(model.device)

    with torch.no_grad():
        generated = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
            eos_token_id=processor.tokenizer.eos_token_id,
            pad_token_id=processor.tokenizer.pad_token_id if processor.tokenizer.pad_token_id is not None else processor.tokenizer.eos_token_id
        )

    generated_tokens = generated[:, inputs.input_ids.shape[1]:]
    output = processor.batch_decode(generated_tokens, skip_special_tokens=True)[0]
    return output.strip()

# ============================================================
# RAPORLAMA YARDIMCISI
# ============================================================
report_lines = []
def log_report(text=""):
    print(text)
    report_lines.append(text)

# ============================================================
# KARAKTER HİZALAMA ALGORİTMASI (LEVENSHTEIN DP)
# ============================================================
def align_characters(ref, hyp):
    m, n = len(ref), len(hyp)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref[i-1] == hyp[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = min(
                    dp[i-1][j] + 1,    # deletion
                    dp[i][j-1] + 1,    # insertion
                    dp[i-1][j-1] + 1   # substitution
                )

    i, j = m, n
    alignments = []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i-1] == hyp[j-1]:
            alignments.append(('match', ref[i-1], hyp[j-1]))
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i-1][j-1] + 1:
            alignments.append(('sub', ref[i-1], hyp[j-1]))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i-1][j] + 1:
            alignments.append(('del', ref[i-1], None))
            i -= 1
        elif j > 0 and dp[i][j] == dp[i][j-1] + 1:
            alignments.append(('ins', None, hyp[j-1]))
            j -= 1
        else:
            if i > 0 and j > 0:
                alignments.append(('sub', ref[i-1], hyp[j-1]))
                i -= 1
                j -= 1
            elif i > 0:
                alignments.append(('del', ref[i-1], None))
                i -= 1
            else:
                alignments.append(('ins', None, hyp[j-1]))
                j -= 1
    return alignments[::-1]

# ============================================================
# TOPLU ÇIKARIM VE DEĞERLENDİRME DÖNGÜSÜ
# ============================================================
results = []

log_report("\n" + "="*80)
log_report(f"🎯 {FILE_PREFIX.upper()} HTR MODEL DEĞERLENDİRME TESTLERİ")
log_report("="*80 + "\n")

for pair in tqdm(evaluation_pairs, desc="Çıkarım Yapılıyor"):
    img_path = pair["image_path"]
    gt_path = pair["gt_path"]
    fname = pair["filename"]

    # Ground Truth okuma
    with open(gt_path, 'r', encoding='utf-8') as f:
        ground_truth = f.read().strip()

    try:
        prediction = predict(img_path)

        # Boş çıktı koruma önlemi
        if len(ground_truth) == 0 or len(prediction) == 0:
            cer = 1.0 if len(ground_truth) != len(prediction) else 0.0
            wer = 1.0 if len(ground_truth) != len(prediction) else 0.0
            chrf_score = 0.0
        else:
            cer = jiwer.cer(ground_truth, prediction)
            wer = jiwer.wer(ground_truth, prediction)
            chrf_score = sacrebleu.sentence_chrf(prediction, [ground_truth], word_order=2).score

        results.append({
            "Dosya Adı": fname,
            "Referans (GT)": ground_truth,
            "Model Çıktısı": prediction,
            "CER": round(cer, 4),
            "WER": round(wer, 4),
            "chrF++": round(chrf_score, 2)
        })

    except Exception as e:
        log_report(f"❌ '{fname}' işlenirken kritik hata oluştu: {e}")
        continue

df_results = pd.DataFrame(results)

# ============================================================
# KARAKTER ANALİZİ VE CONFUSION MATRIX HAZIRLIĞI
# ============================================================
log_report("\n" + "="*80)
log_report("🔠 KARAKTER SEVİYESİNDE HATA VE HİZALAMA ANALİZİ")
log_report("="*80)

char_matches = Counter()
char_substitutions = Counter()
char_deletions = Counter()
char_insertions = Counter()

for idx, row in df_results.iterrows():
    ref = row["Referans (GT)"]
    hyp = row["Model Çıktısı"]
    alignments = align_characters(ref, hyp)

    for op, r, h in alignments:
        if op == 'match':
            char_matches[r] += 1
        elif op == 'sub':
            char_substitutions[(r, h)] += 1
        elif op == 'del':
            char_deletions[r] += 1
        elif op == 'ins':
            char_insertions[h] += 1

ignored_chars = set(" \t\n\r.,;:!?()\"'-*/_+=<>[]{}«»`'\"")

gt_char_counts = Counter()
for row in results:
    for char in row["Referans (GT)"]:
        if char not in ignored_chars:
            gt_char_counts[char] += 1

top_15_chars = [char for char, count in gt_char_counts.most_common(15)]

confusion_df = pd.DataFrame(0, index=top_15_chars, columns=top_15_chars)

for c1 in top_15_chars:
    for c2 in top_15_chars:
        if c1 == c2:
            confusion_df.at[c1, c2] = char_matches[c1]
        else:
            confusion_df.at[c1, c2] = char_substitutions.get((c1, c2), 0)

# ============================================================
# İSTATİSTİKSEL ÖZET ANALİZİ
# ============================================================
summary_stats = df_results[["CER", "WER", "chrF++"]].agg(["mean", "median", "min", "max", "std"]).T
summary_stats.columns = ["Ortalama (Mean)", "Medyan (Median)", "Minimum", "Maksimum", "Standart Sapma"]

log_report("\n📈 AKADEMİK PERFORMANS METRİKLERİ ÖZET TABLOSU")
log_report("-" * 80)
log_report(summary_stats.to_markdown())
log_report("-" * 80 + "\n")

# ============================================================
# EN SIK KARAKTER HATALARI ANALİZİ
# ============================================================
log_report("⚠️ EN SIK KARŞILAŞILAN KARAKTER KARIŞIKLIKLARI (SUBSTITUTIONS)")
log_report("-" * 80)
sorted_subs = sorted(char_substitutions.items(), key=lambda x: x[1], reverse=True)
count_subs = 0
for (ref_c, hyp_c), count in sorted_subs:
    if ref_c not in ignored_chars and hyp_c not in ignored_chars:
        log_report(f"  • Ground Truth: '{ref_c}'  ➔  Model Tahmini: '{hyp_c}'  ({count} kez)")
        count_subs += 1
        if count_subs >= 10:
            break

log_report("\n📉 EN SIK UNUTULAN / SİLİNEN KARAKTERLER (DELETIONS)")
log_report("-" * 80)
sorted_dels = sorted(char_deletions.items(), key=lambda x: x[1], reverse=True)
count_dels = 0
for char, count in sorted_dels:
    if char not in ignored_chars:
        log_report(f"  • '{char}' karakteri model tarafından atlandı/okunamadı ({count} kez)")
        count_dels += 1
        if count_dels >= 5:
            break

log_report("\n➕ EN SIK GEREKSİZ EKLEMELER (INSERTIONS)")
log_report("-" * 80)
sorted_ins = sorted(char_insertions.items(), key=lambda x: x[1], reverse=True)
count_ins = 0
for char, count in sorted_ins:
    if char not in ignored_chars:
        log_report(f"  • Model '{char}' karakterini fazladan ekledi ({count} kez)")
        count_ins += 1
        if count_ins >= 5:
            break
log_report("-" * 80 + "\n")

# ============================================================
# IQR İLE OUTLIER DETEKSİYONU
# ============================================================
q1_cer = df_results["CER"].quantile(0.25)
q3_cer = df_results["CER"].quantile(0.75)
iqr_cer = q3_cer - q1_cer
outlier_threshold_cer = q3_cer + 1.5 * iqr_cer

outliers = df_results[df_results["CER"] > outlier_threshold_cer]

log_report("🔍 AYKIRI DEĞER (OUTLIER) ANALİZİ")
log_report("-" * 80)
log_report(f"Karakter Hata Oranı (CER) için istatistiksel outlier eşik değeri: {outlier_threshold_cer:.4f}")

if not outliers.empty:
    log_report(f"Tespit edilen toplam outlier örnek sayısı: {len(outliers)}")
    log_report("\nKritik Hatalı / Başarısız Örneklerin Tablosu:")
    log_report(outliers[["Dosya Adı", "CER", "WER", "chrF++"]].to_markdown(index=False))
else:
    log_report("✅ Modelde istatistiksel olarak aşırı sapan (outlier) başarısızlık gözlemlenmemiştir.")
log_report("-" * 80 + "\n")

# Detaylı satır bazlı sonuçların listelenmesi
log_report("📋 TÜM ÖRNEKLERE AİT DETAYLI ÇIKTILAR VE SKORLAR")
log_report("="*80)
for idx, row in df_results.iterrows():
    log_report(f"Örnek {idx+1}: {row['Dosya Adı']}")
    log_report(f"  └─ Referans (GT): {row['Referans (GT)']}")
    log_report(f"  └─ Tahmin (Model): {row['Model Çıktısı']}")
    log_report(f"  └─ [CER: {row['CER']:.4f}] [WER: {row['WER']:.4f}] [chrF++: {row['chrF++']:.2f}]")
    log_report("-" * 50)

# ============================================================
# RAPOR VE DOSYA ÇIKTILARININ KAYDEDİLMESİ
# ============================================================
# 1. Raporun Metin Dosyası (.txt) Olarak Kaydedilmesi
report_file_path = os.path.join(OUTPUT_DIR, f"{FILE_PREFIX}_degerlendirme_raporu.txt")
with open(report_file_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

# 2. Excel/CSV Formatında Detaylı Tablonun Kaydedilmesi
csv_file_path = os.path.join(OUTPUT_DIR, f"{FILE_PREFIX}_satir_bazli_sonuclar.csv")
df_results.to_csv(csv_file_path, index=False, encoding="utf-8-sig")

log_report(f"\n💾 [KAYIT TAMAMLANDI] Metin raporu kaydedildi: {report_file_path}")
log_report(f"💾 [KAYIT TAMAMLANDI] CSV veri tablosu kaydedildi: {csv_file_path}")

# ============================================================
# GRAFİKSEL DAĞILIM VE HİSTOGRAM ANALİZİ (OUTLIER GÖSTERİMLİ)
# ============================================================
print("\n📊 Dağılım histogramları çiziliyor ve görselleştiriliyor...")
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 3, figsize=(22, 7))

# 1. CER Dağılım Grafiği
sns.histplot(df_results["CER"], bins=15, kde=True, ax=axes[0], color="royalblue", edgecolor="black")
axes[0].axvline(df_results["CER"].mean(), color="red", linestyle="--", linewidth=2, label=f"Ortalama: {df_results['CER'].mean():.3f}")
axes[0].axvline(df_results["CER"].median(), color="darkgreen", linestyle=":", linewidth=2, label=f"Medyan: {df_results['CER'].median():.3f}")
if not outliers.empty:
    axes[0].axvline(outlier_threshold_cer, color="darkorange", linestyle="-.", linewidth=2, label=f"Outlier Sınırı: {outlier_threshold_cer:.3f}")
axes[0].set_title("Karakter Hata Oranı (CER) Dağılımı", fontsize=12, weight="bold")
axes[0].set_xlabel("CER Değeri")
axes[0].set_ylabel("Örnek Sayısı")
axes[0].legend()

# 2. WER Dağılım Grafiği
sns.histplot(df_results["WER"], bins=15, kde=True, ax=axes[1], color="seagreen", edgecolor="black")
axes[1].axvline(df_results["WER"].mean(), color="red", linestyle="--", linewidth=2, label=f"Ortalama: {df_results['WER'].mean():.3f}")
axes[1].axvline(df_results["WER"].median(), color="darkgreen", linestyle=":", linewidth=2, label=f"Medyan: {df_results['WER'].median():.3f}")
axes[1].set_title("Kelime Hata Oranı (WER) Dağılımı", fontsize=12, weight="bold")
axes[1].set_xlabel("WER Değeri")
axes[1].set_ylabel("Örnek Sayısı")
axes[1].legend()

# 3. chrF++ Dağılım Grafiği
sns.histplot(df_results["chrF++"], bins=15, kde=True, ax=axes[2], color="purple", edgecolor="black")
axes[2].axvline(df_results["chrF++"].mean(), color="red", linestyle="--", linewidth=2, label=f"Ortalama: {df_results['chrF++'].mean():.2f}")
axes[2].axvline(df_results["chrF++"].median(), color="darkgreen", linestyle=":", linewidth=2, label=f"Medyan: {df_results['chrF++'].median():.2f}")
axes[2].set_title("chrF++ Skor Dağılımı (Yüksek Daha İyi)", fontsize=12, weight="bold")
axes[2].set_xlabel("chrF++ Skoru")
axes[2].set_ylabel("Örnek Sayısı")
axes[2].legend()

plt.suptitle(f"{FILE_PREFIX} - Performans Metrikleri Dağılım Analizi", fontsize=16, weight="bold", y=0.98)
plt.tight_layout()

plot_file_path = os.path.join(OUTPUT_DIR, f"{FILE_PREFIX}_metrik_dagilimlari_histogram.png")
plt.savefig(plot_file_path, dpi=300, bbox_inches='tight')
plt.show()
print(f"🖼️ [KAYIT TAMAMLANDI] Performans grafiği yüksek çözünürlükte kaydedildi: {plot_file_path}")

# ============================================================
# KARIŞIKLIK MATRİSİ (CONFUSION MATRIX) GÖRSELLEŞTİRME
# ============================================================
print("\n📊 Osmanlıca karakter karışıklık matrisi çiziliyor...")
plt.figure(figsize=(14, 11))

sns.heatmap(confusion_df, annot=True, fmt="d", cmap="YlGnBu", cbar=True, linewidths=.5, square=True)

plt.title(f"En Sık Karşılaşılan 15 Osmanlıca Karakter İçin Karışıklık Matrisi\n({FILE_PREFIX})", fontsize=16, weight="bold", pad=20)
plt.xlabel("Modelin Tahmini (Predicted)", fontsize=12, labelpad=10)
plt.ylabel("Zemin Gerçeklik (Ground Truth)", fontsize=12, labelpad=10)

plt.xticks(fontsize=11)
plt.yticks(fontsize=11)
plt.tight_layout()

matrix_plot_path = os.path.join(OUTPUT_DIR, f"{FILE_PREFIX}_karakter_confusion_matrix.png")
plt.savefig(matrix_plot_path, dpi=300, bbox_inches='tight')
plt.show()

print(f"🖼️ [KAYIT TAMAMLANDI] Karakter karışıklık matrisi kaydedildi: {matrix_plot_path}")
