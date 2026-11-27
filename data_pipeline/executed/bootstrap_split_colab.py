# -*- coding: utf-8 -*-
"""EXECUTED code, exported verbatim from the Colab notebook `arabic_model_merge_and_vLLM_serving.ipynb`, cell [14] (line-level train/val/test split of the bootstrapped pairs).
Notebook shell commands are commented out. Kept for provenance; paths point to the authors' Google Drive. The maintained, runnable equivalent is
`data_pipeline/difflib_alignment_and_bootstrapping.py`."""

import os
import shutil
import random
import time
from collections import defaultdict

# 1. Yol Tanımlamaları
source_folder = "/content/drive/MyDrive/Tübitak 3 - Ottoman Turkish/TB3/data-set/clean_dataset/ground_truth_line_based_dataset"
dataset_root = "/content/drive/MyDrive/Tübitak 3 - Ottoman Turkish/TB3/data-set"
moved_folder = os.path.join(dataset_root, "ground_truth_line_based_dataset")

# Zaman ölçümü başlat
start_time = time.time()

# --- ADIM 1: Ana Klasörü Doğrudan Taşıma (Hızlı Yöntem) ---
if os.path.exists(source_folder):
    print(f"Ana klasör taşınıyor: {source_folder} -> {moved_folder}")
    try:
        shutil.move(source_folder, moved_folder)
        print("Klasör taşıma işlemi milisaniyeler içinde tamamlandı!")
    except Exception as e:
        print(f"Taşıma sırasında bir durum oluştu (Belki klasör zaten oradaydı): {e}")
else:
    print("Ana klasör zaten hedef konumda veya eski yerinde bulunamadı. Bölme işlemine geçiliyor.")

# --- ADIM 2: Train/Val/Test Klasörlerini Oluşturma ---
train_dir = os.path.join(moved_folder, "train")
val_dir = os.path.join(moved_folder, "val")
test_dir = os.path.join(moved_folder, "test")

for folder in [train_dir, val_dir, test_dir]:
    os.makedirs(folder, exist_ok=True)

# --- ADIM 3: Eşleşen Dosya Çiftlerini Gruplama ---
print("\nDosyalar taranıyor ve eşleştiriliyor...")
base_groups = defaultdict(list)

# os.scandir ile hızlıca listeleme
with os.scandir(moved_folder) as entries:
    for entry in entries:
        if entry.is_file():
            name = entry.name
            base_name, ext = os.path.splitext(name)
            if ext.lower() in ['.txt', '.png']:
                base_groups[base_name].append(name)

# Sadece tam çift olanları veya tek kalmış dosyaları listeye al
all_base_names = list(base_groups.keys())
total_pairs = len(all_base_names)
print(f"Toplam benzersiz dosya kökü (ID) sayısı: {total_pairs}")

# --- ADIM 4: %5 Val, %5 Test ve %90 Train Olarak Dağıtma ---
# Rastgelelik için karıştır (Seed vererek her çalışmada aynı dağılımı koruyabilirsiniz)
random.seed(42)
random.shuffle(all_base_names)

val_count = int(total_pairs * 0.05)
test_count = int(total_pairs * 0.05)
train_count = total_pairs - (val_count + test_count)

print(f"\nHedef Dağılım Çift Sayıları:")
print(f"  - Train : {train_count} çift")
print(f"  - Val   : {val_count} çift")
print(f"  - Test  : {test_count} çift")

# Grupları ayır
val_bases = all_base_names[:val_count]
test_bases = all_base_names[val_count:val_count + test_count]
train_bases = all_base_names[val_count + test_count:]

def move_files(base_list, destination_dir, set_name):
    print(f"\n{set_name} setine ait dosyalar taşınıyor...")
    moved_count = 0
    for base in base_list:
        for file_name in base_groups[base]:
            src_path = os.path.join(moved_folder, file_name)
            dst_path = os.path.join(destination_dir, file_name)
            try:
                shutil.move(src_path, dst_path)
                moved_count += 1
            except Exception as e:
                pass
    print(f"-> {set_name} setine {moved_count} adet dosya başarıyla taşındı.")

# Fiziksel olarak alt klasörlere taşıma işlemlerini başlat
move_files(val_bases, val_dir, "Validation")
move_files(test_bases, test_dir, "Test")
move_files(train_bases, train_dir, "Train")

print("\n" + "="*50)
print(f"Tüm işlemler başarıyla tamamlandı!")
print(f"Toplam Geçen Süre: {time.time() - start_time:.2f} saniye")
print("="*50)
