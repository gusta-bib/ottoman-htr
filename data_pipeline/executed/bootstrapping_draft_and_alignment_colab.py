# -*- coding: utf-8 -*-
"""EXECUTED code, exported verbatim from the Colab notebook `arabic_model_merge_and_vLLM_serving.ipynb`, cell [11] (Azra 1 draft transcription with vLLM and difflib alignment of the YOK lines).
Notebook shell commands are commented out. Kept for provenance; paths point to the authors' Google Drive. The maintained, runnable equivalent is
`data_pipeline/difflib_alignment_and_bootstrapping.py`."""

import os
import json
import difflib
import shutil
import concurrent.futures
from PIL import Image
from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from tqdm import tqdm

# ============================================================
# KLASÖR YOLLARI
# ============================================================
LINE_BASED_DIR = "/content/drive/MyDrive/Tübitak 3 - Ottoman Turkish/TB3/data-set/clean_dataset/line_based_data"
ANNOTATIONS_DIR = "/content/drive/MyDrive/Tübitak 3 - Ottoman Turkish/TB3/data-set/clean_dataset/annotations_nesih"

# NİHAİ GOOGLE DRIVE ÇIKTI YOLU
OUTPUT_DIR = "/content/drive/MyDrive/Tübitak 3 - Ottoman Turkish/TB3/data-set/clean_dataset/ground_truth_line_based_dataset"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# COLAB YEREL GEÇİCİ KLASÖRÜ
TEMP_DIR = "/content/temp_ground_truth_batch"
os.makedirs(TEMP_DIR, exist_ok=True)

# BAŞARISIZ İŞLEM (ATLANAN) LOG DOSYASI
FAILED_LOG_PATH = os.path.join(OUTPUT_DIR, "failed_lines_log.txt")

MERGED_MODEL_PATH = "/content/drive/MyDrive/Tübitak 3 - Ottoman Turkish/Modeller/Rika_model_merged"
PROMPT_TEXT = "Aşağıdaki görselde yer alan Osmanlı Türkçesi (Riqa hattı) el yazısı metnin birebir transkripsiyonunu yazınız. Hiçbir kelimeyi atlamayın, eklemeyin veya değiştirmeyin:"

# ============================================================
# HIZLANDIRMA VE KAYIT AYARLARI
# ============================================================
DRIVE_SAVE_BATCH_SIZE = 500  # TEMP'i şişirmeden, sık aktarım

# Dosya kaydetme işlemleri için Thread Havuzu
save_executor = concurrent.futures.ThreadPoolExecutor(max_workers=8)

def save_pair(args):
    """Paralel dosya yazma fonksiyonu"""
    src_img, temp_img, txt_path, text = args
    shutil.copy2(src_img, temp_img)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(text)

# ============================================================
# OTOMATİK LM_HEAD DÜZELTMESİ (CONFIG GÜNCELLEME)
# ============================================================
print("⚙️ Sistem yapılandırması kontrol ediliyor...")
config_path = os.path.join(MERGED_MODEL_PATH, "config.json")

if os.path.exists(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    if not config.get("tie_word_embeddings", False):
        config["tie_word_embeddings"] = True
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
        print("✅ config.json otomatik olarak güncellendi! 'tie_word_embeddings' artık True.")
    else:
        print("ℹ️ config.json zaten güncel ('tie_word_embeddings' True).")
else:
    print(f"⚠️ UYARI: config.json dosyası bulunamadı: {config_path}")

# ============================================================
# İŞLEMCİ VE VLLM MOTORUNUN BAŞLATILMASI
# ============================================================
print("\n🚀 İşlemci ve vLLM Motoru Başlatılıyor...")
processor = AutoProcessor.from_pretrained(MERGED_MODEL_PATH, trust_remote_code=True)
processor.image_processor.min_pixels = 256 * 28 * 28
processor.image_processor.max_pixels = 768 * 28 * 28

# L4 GPU Optimalli vLLM Motoru
llm = LLM(
    model=MERGED_MODEL_PATH,
    trust_remote_code=True,
    dtype="bfloat16",
    max_model_len=4096,
    gpu_memory_utilization=0.9,
    enforce_eager=True
)

# Güvenlik ağı olarak repetition_penalty=1.15 eklendi
sampling_params = SamplingParams(
    temperature=0.0,
    max_tokens=512,
    repetition_penalty=1.15,
    stop_token_ids=[processor.tokenizer.eos_token_id]
)

# ============================================================
# VLLM DESTEKLİ TOPLU ÇIKARIM (PREDICT) FONKSİYONU
# ============================================================
def predict_vllm_batch(image_paths):
    """Bir dökümana ait tüm satırları tek seferde vLLM'e gönderir"""
    vllm_inputs = []

    for img_path in image_paths:
        try:
            img = Image.open(img_path).convert("RGB")
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT_TEXT}]}]
            prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            vllm_inputs.append({
                "prompt": prompt,
                "multi_modal_data": {"image": img}
            })
        except Exception as e:
            print(f"⚠️ Görsel okuma hatası ({img_path}): {e}")
            # Hata durumunda sıralamayı bozmamak için sahte (dummy) girdi oluştur
            dummy_img = Image.new("RGB", (256, 28), (255, 255, 255))
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Hata"}]}]
            prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            vllm_inputs.append({"prompt": prompt, "multi_modal_data": {"image": dummy_img}})

    # vLLM'in kendi ilerleme çubuğunu kapatıyoruz ki ana tqdm barımız bozulmasın
    outputs = llm.generate(vllm_inputs, sampling_params=sampling_params, use_tqdm=False)

    # vLLM girdi sırasını koruyarak listeyi döner
    return [out.outputs[0].text.strip() for out in outputs]

# ============================================================
# V5 - KELİME BAZLI HİZALAMA ALGORİTMASI (Değiştirilmedi)
# ============================================================
def clean_text(text):
    text = text.replace('\n', ' ').replace('\t', ' ')
    return " ".join(text.split())

def is_garbage_prediction(pred):
    pred = clean_text(pred)
    if len(pred) < 10: return True
    if "اولمغله" in pred or "سنه 1250" in pred or "سنه 1253" in pred: return True
    if "ملازمان" in pred or "شهود الحال" == pred.strip(): return True
    return False

def align_ocr_to_ground_truth_v5(model_predictions, ground_truth_text, min_ratio=0.60):
    aligned_pairs = []
    gt_clean = clean_text(ground_truth_text)
    gt_words = gt_clean.split()
    current_word_idx = 0

    for i, pred in enumerate(model_predictions):
        pred_clean = clean_text(pred)
        if not pred_clean or is_garbage_prediction(pred_clean):
            aligned_pairs.append({"line_idx": i, "matched_gt": None, "status": "SKIPPED_GARBAGE"})
            continue

        pred_words = pred_clean.split()
        pred_word_count = len(pred_words)

        best_ratio = 0
        best_match_idx = -1
        best_match_word_count = 0
        best_matched_text = ""

        search_limit = min(current_word_idx + 40, len(gt_words))

        for start_idx in range(current_word_idx, search_limit):
            min_len = max(1, pred_word_count - 3)
            max_len = pred_word_count + 5

            for length in range(min_len, max_len):
                if start_idx + length > len(gt_words):
                    break
                candidate_str = " ".join(gt_words[start_idx : start_idx + length])
                ratio = difflib.SequenceMatcher(None, pred_clean, candidate_str).ratio()

                if ratio > best_ratio:
                    best_ratio = ratio
                    best_match_idx = start_idx
                    best_match_word_count = length
                    best_matched_text = candidate_str

        if best_ratio >= min_ratio:
            aligned_pairs.append({"line_idx": i, "matched_gt": best_matched_text, "status": "OK", "ratio": best_ratio})
            current_word_idx = best_match_idx + best_match_word_count
        else:
            aligned_pairs.append({"line_idx": i, "matched_gt": None, "status": f"LOW_CONFIDENCE ({best_ratio:.2f})"})

    return aligned_pairs

# ============================================================
# GEÇMİŞ İŞLEMLERİ TARAMA (RESUME LOGIC)
# ============================================================
print("\n🔍 Daha önce işlenen dosyalar taranıyor (Kaldığı yerden devam etme)...")

processed_files = set()

for folder in [OUTPUT_DIR, TEMP_DIR]:
    if os.path.exists(folder):
        processed_files.update([f.replace('.txt', '.png') for f in os.listdir(folder) if f.endswith('.txt')])

success_count = len(processed_files)

failed_count = 0
if os.path.exists(FAILED_LOG_PATH):
    with open(FAILED_LOG_PATH, "r", encoding="utf-8") as log_f:
        lines = [line.strip() for line in log_f.readlines() if line.strip()]
        processed_files.update(lines)
        failed_count = len(lines)

print(f"✅ Sistemde {success_count} adet başarılı, {failed_count} adet atlanmış işlem bulundu.")

# ============================================================
# ANA İŞLEM
# ============================================================
print("🔍 Görseller analiz ediliyor ve dökümanlara göre gruplanıyor...")

images_by_doc = {}
total_raw_lines = 0

for filename in os.listdir(LINE_BASED_DIR):
    if filename.lower().endswith(".png"):
        total_raw_lines += 1
        if filename in processed_files:
            continue

        try:
            base_name, line_str = filename.rsplit('_', 1)
            line_num = int(line_str.split('.')[0])
            if base_name not in images_by_doc: images_by_doc[base_name] = []
            images_by_doc[base_name].append((line_num, filename))
        except ValueError:
            pass

print(f"📦 Kalan işlenecek döküman sayısı: {len(images_by_doc)} (Toplam kalan satır: {total_raw_lines - (success_count + failed_count)})")

toplam_eslesme = 0
toplam_hata = 0

for doc_base, img_list in tqdm(images_by_doc.items(), desc="Dökümanlar İşleniyor (vLLM Ultra Hızlı Mod)"):
    img_list.sort(key=lambda x: x[0])

    gt_file_path = os.path.join(ANNOTATIONS_DIR, f"{doc_base}.txt")
    if not os.path.exists(gt_file_path):
        continue

    with open(gt_file_path, "r", encoding="utf-8") as f:
        full_gt_text = f.read()

    img_paths = [os.path.join(LINE_BASED_DIR, img_filename) for _, img_filename in img_list]

    # Yeni ve çok daha hızlı olan vLLM predict fonksiyonumuz
    predictions = predict_vllm_batch(img_paths)

    aligned_results = align_ocr_to_ground_truth_v5(predictions, full_gt_text, min_ratio=0.60)

    save_tasks = []
    failed_this_doc = []

    for i, match in enumerate(aligned_results):
        img_filename = img_list[i][1]

        if match["status"] == "OK":
            matched_text = match['matched_gt']
            src_img_path = os.path.join(LINE_BASED_DIR, img_filename)
            temp_img_path = os.path.join(TEMP_DIR, img_filename)
            txt_filename = img_filename.rsplit('.', 1)[0] + ".txt"
            temp_txt_path = os.path.join(TEMP_DIR, txt_filename)

            # İşlemi görev listesine at, I/O bekleyişiyle GPU'yu bloklama
            save_tasks.append((src_img_path, temp_img_path, temp_txt_path, matched_text))
            toplam_eslesme += 1

            # --- GOOGLE DRIVE TOPLU AKTARIM ---
            if toplam_eslesme > 0 and toplam_eslesme % DRIVE_SAVE_BATCH_SIZE == 0:
                list(save_executor.map(save_pair, save_tasks))
                save_tasks = []

                tqdm.write(f"\n💾 [Ara Kayıt] {toplam_eslesme} eşleşmeye ulaşıldı. Drive'a aktarılıyor...")
                for file_in_temp in os.listdir(TEMP_DIR):
                    src_file = os.path.join(TEMP_DIR, file_in_temp)
                    dst_file = os.path.join(OUTPUT_DIR, file_in_temp)
                    shutil.move(src_file, dst_file)
                tqdm.write(f"✅ Aktarım tamamlandı.")

        else:
            toplam_hata += 1
            failed_this_doc.append(img_filename)

    if save_tasks:
        list(save_executor.map(save_pair, save_tasks))

    if failed_this_doc:
        with open(FAILED_LOG_PATH, "a", encoding="utf-8") as log_f:
            for fname in failed_this_doc:
                log_f.write(fname + "\n")

# DÖNGÜ BİTTİKTEN SONRA GEÇİCİ KLASÖRDE KALANLARI DRIVE'A AKTAR
if os.path.exists(TEMP_DIR) and len(os.listdir(TEMP_DIR)) > 0:
    print(f"\n💾 Kalan son dosyalar Google Drive'a aktarılıyor...")
    for file_in_temp in os.listdir(TEMP_DIR):
        src_file = os.path.join(TEMP_DIR, file_in_temp)
        dst_file = os.path.join(OUTPUT_DIR, file_in_temp)
        shutil.move(src_file, dst_file)

if os.path.exists(TEMP_DIR):
    shutil.rmtree(TEMP_DIR)

print("\n" + "=" * 80)
print(f"🚀 TÜM İŞLEMLER BAŞARIYLA TAMAMLANDI!")
print(f"✅ Bu oturumda Yeni Kaydedilen Satır Sayısı: {toplam_eslesme}")
print(f"⚠️ Bu oturumda Atlanan (Hatalı) Satır Sayısı: {toplam_hata}")
print(f"📁 Dosyalar şuraya kaydedildi: {OUTPUT_DIR}")
