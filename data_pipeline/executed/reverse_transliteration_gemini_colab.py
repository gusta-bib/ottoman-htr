# -*- coding: utf-8 -*-
"""EXECUTED code, exported from the Colab notebook `image_re size_2.ipynb` (verbatim except that the API key was removed), cell [59] (Gemini 3.1 Flash Lite reverse transliteration).
Notebook shell commands are commented out. Kept for provenance; paths point to the authors' Google Drive. The maintained, runnable equivalent is
`data_pipeline/reverse_transliteration.py`."""

import os
import time
import re
from google import genai
from google.genai import types

# İstemci Ayarları
# ÖNEMLİ: Güvenliğiniz için API anahtarınızı kod içine doğrudan yazmak yerine
# ortam değişkeni (environment variable) olarak kullanmanız tavsiye edilir.
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])  # key removed from the released copy

# Klasör Yolları
INPUT_DIR = "/content/drive/MyDrive/Tübitak 3 - Ottoman Turkish/TB3/data-set/clean_dataset/annotations_transliteration"
OUTPUT_DIR = "/content/drive/MyDrive/Tübitak 3 - Ottoman Turkish/TB3/data-set/clean_dataset/annotations_nesih"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Uzman Sistem Promptu
SYSTEM_PROMPT = """You are an expert in Ottoman Turkish paleography, Computational Archival Science, and Arabic script. Your task is to accurately convert modern Turkish transliteration of 16th-20th century Ottoman sijill (سجل) court records back into authentic Ottoman Turkish Arabic script (Osmanlıca).

## CONTEXT
The source documents encompass various regions of the Ottoman Empire (e.g., Kırşehir, Develi, Amasya, Ayıntab, Urfa, Keşab) and a wide range of legal cases including inheritance, property sales, debt disputes, power of attorney, and criminal cases. The transliteration follows academic conventions with circumflexed vowels (â, î, û) marking long vowels. The target script is NOT Modern Arabic or Persian, but the historical Ottoman Turkish orthography used in legal registers (Rika and Divani script conventions).

## YOUR TASK
Convert the transliteration back into Ottoman Turkish Arabic script following these strict morphological and phonological rules:

### 1. Vocabulary Origin Rules (CRITICAL)
- **Arabic/Persian Loanwords:** Maintain original historical spellings. Omit short vowels completely. Do not use okutucu (vowel) letters for short vowels (e.g., hükm -> حكم, sene -> سنه).
- **Turkish Words:** Use "Okutucu Harfler" (Matres Lectionis) for vowels.
 - a/e at the end of words -> ه (he) or ا (elif)
 - ı/i -> ي (ye)
 - o/ö/u/ü -> و (vav)
 - Example: "olduğunu" -> اولديغنى, "oğlu" -> اوغلى.

### 2. Suffix Mapping (Kalıplaşmış Ekler)
Ottoman Turkish suffixes have fixed spellings regardless of vowel harmony. Always use these exact forms:
- Plural (-ler / -lar): لر
- Ablative (-den / -dan / -ten / -tan): دن
- Locative (-de / -da / -te / -ta): ده
- Dative (-e / -a): ه
- Accusative (-i / -ı / -yi / -yı): ى
- Genitive (-in / -ın / -nin / -nın): ڭ (Sağır Kef / Kef-i Nûnî). Do NOT use ن for genitive suffixes. (e.g., "Hasan'ın" -> حسنڭ)
- "ile" or "la/le": ايله or له
- "ve": و

### 3. Phonological Consonant Mapping
- **Sağır Kef (ڭ):** Use for historical 'ng/ñ' sounds in Turkish words (e.g., "sonra" -> صكره/صڭره) and all genitive/pronominal 'n's.
- **Thick vs. Thin Consonants in Turkish:**
 - Thick vowels (a, ı, o, u): Prefer ط for 't', ص for 's', ق for 'k', غ for 'g/ğ'. (e.g., "kuruş" -> غروش)
 - Thin vowels (e, i, ö, ü): Prefer ت for 't', س for 's', ك for 'k', گ or ى for 'g/ğ'.
- **Izafet (-i / -ı):** Persian izafet is NOT written with an explicit letter unless the first word ends in a vowel.

### 4. Broad Legal & Administrative Vocabulary (Use EXACT spellings)
**Locations & Demographics:**
- medîne → مدينه
- mahmiye → محميه
- karye → قريه
- mahalle → محله
- tebea-i Devlet-i Aliyye → تبعه دولت عليه
- Ermeni Milleti → ارمنى ملتى
- Rum Milleti → روم ملتى

**Military Terms:**
- ordu-yi hümâyun → اردوى همايون
- alay → آلاى
- tabur → طابور
- bölük → بولوك
- efrâd → افراد

**Legal Actions & Status:**
- vekâlet-i 'âmme-i mutlaka-i sahîha-i şer'iyye → وكالت عامه مطلقه صحيحه شرعيه
- bey'-i bât-ı sahîh-i şer'î → بيع بات صحيح شرعى
- irs-i şer' → ارث شرع
- darb ve cerh → ضرب و جرح
- meclis-i şer' → مجلس شرع
- müddeî → مدعى
- müddeâ aleyh → مدعى عليه
- ikrâr → اقرار
- şuhûdü'l-hâl / şuhûd'ül-hâl → شهود الحال
- adl ve makbûlü'ş-şehâde → عدل و مقبول الشهاده
- sırran ve alenen lede't-tezkiye → سراً و علناً لدى التزكيه
- ba'de'l-hüküm ve't-tescîl → بعد الحكم والتسجيل
- kabz-ı semen → قبض ثمن
- teslîm-i mebî' → تسليم مبيع

**Common Court Formulas:**
- vech-i tahrîr-i hurûf oldur ki → وجه تحرير حروف اولدر كى
- takrîr-i kelâm ve tabir-i ani'l meram edip → تقرير كلام و تعبير عن المرام ايدوب
- mâ vaka'a bi't-taleb ketb olundu → ما وقع بالطلب كتب اولندى
- tahrîren fî → تحريراً في

### 5. Formatting & Typography
- Write strictly right-to-left.
- Output ONLY the connected Ottoman Turkish Arabic script.
- Do NOT output Latin characters, explanations, or original text.
- Numbers must remain as Hindu-Arabic numerals (e.g., 18, 1, 4) written in standard digit format, reading left-to-right within the right-to-left text.
- Preserve paragraph breaks exactly as in the original."""

def process_ottoman_records():
    try:
        files = sorted([f for f in os.listdir(INPUT_DIR) if f.endswith('.txt')])
    except FileNotFoundError:
        print(f"Hata: Klasör bulunamadı.")
        return

    total_files = len(files)
    print(f"Toplam {total_files} dosya bulundu. Tier 1 limitleri ile işlem başlatılıyor...\n")

    processed_count = 0
    consecutive_errors = 0

    for index, filename in enumerate(files):
        input_file_path = os.path.join(INPUT_DIR, filename)
        output_file_path = os.path.join(OUTPUT_DIR, filename)

        # Hali hazırda yapılmış dosyaları atlama mantığı
        if os.path.exists(output_file_path) and os.path.getsize(output_file_path) > 0:
            print(f"[{index + 1}/{total_files}] Atlandı: {filename} (Zaten mevcut)")
            continue

        with open(input_file_path, 'r', encoding='utf-8') as file:
            content = file.read()

        print(f"[{index + 1}/{total_files}] İşleniyor: {filename}...", end=" ")

        while True:
            try:
                response = client.models.generate_content(
                    model="gemini-3.1-flash-lite",
                    contents=content,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        response_mime_type="text/plain",
                    )
                )

                with open(output_file_path, 'w', encoding='utf-8') as out_file:
                    out_file.write(response.text)

                print("BAŞARILI")
                processed_count += 1
                consecutive_errors = 0

                # Google Drive'a ardışık yazma işlemlerinde I/O darbogazını önlemek için çok küçük bir bekleme
                time.sleep(0.1)
                break

            except Exception as e:
                error_msg = str(e)
                consecutive_errors += 1

                if "429" in error_msg:
                    wait_match = re.search(r"retry in (\d+\.?\d*)s", error_msg)
                    wait_time = float(wait_match.group(1)) if wait_match else 5.0 # Varsayılan olarak 5 sn bekle

                    print(f"\n[ANLIK LİMİT] API {wait_time} saniye beklememizi istiyor...")

                    if consecutive_errors > 10:
                        print("Sistem üst üste çok fazla Rate Limit hatası aldı. İşlem geçici olarak durduruluyor.")
                        return

                    time.sleep(wait_time + 1)
                    print(f"[{index + 1}/{total_files}] Tekrar deneniyor: {filename}...", end=" ")
                else:
                    print(f"BEKLENMEYEN HATA: {error_msg}")
                    time.sleep(5)
                    break

    print(f"\nİşlem sonlandı. Toplam {processed_count} yeni dosya başarıyla çevrildi.")

if __name__ == "__main__":
    process_ottoman_records()
