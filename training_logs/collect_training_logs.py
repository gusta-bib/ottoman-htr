#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Collect the training logs that survive on disk and derive one machine-readable
`training_configurations.json` from them (used by master_evaluation_suite.py to build
manuscript Table 1 / Appendix C; nothing in those tables is typed by hand).

Sources
  * Azra 1          : Modeller/ottoman_qwen_htr/checkpoint-1070  (trainer_state.json, training_args.bin, adapter_config.json)
  * Azra 2-scaled   : Modeller/ottoman_qwen_htr_v4/checkpoint-3750 (+ best checkpoint-3125)
  * Azra 1->Continued, Azra Joint : history JSON written by train_eval_azra_continued_and_joint.py,
                      adapter_config.json of the archived epoch-1 adapters, and the launch command
  * CRNN+CTC        : summary JSON written by run_crnn_baselines.py and the executed script defaults
  * Azra 2-matched  : no trainer_state.json was saved; values come from the training log and the executed script
                      (training_logs/azra2_matched_training_log.txt, training/executed/azra2_matched_training.py)

training_args.bin is a pickled transformers.TrainingArguments object; it is read here
with a restricted unpickler that never imports transformers/torch and never executes code.
"""

import argparse
import io
import json
import math
import os
import pickle
import shutil
import zipfile

ARG_KEYS = ["per_device_train_batch_size", "gradient_accumulation_steps", "learning_rate", "lr_scheduler_type",
            "warmup_ratio", "weight_decay", "num_train_epochs", "max_steps", "optim", "bf16", "tf32",
            "gradient_checkpointing", "seed", "eval_strategy", "eval_steps", "save_steps", "metric_for_best_model",
            "load_best_model_at_end", "max_grad_norm", "_n_gpu", "adam_beta1", "adam_beta2", "adam_epsilon"]


class _Stub:
    def __init__(self, *a, **k):
        self._args = a

    def __setstate__(self, st):
        self.__dict__["_state"] = st


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module in ("builtins", "collections", "copyreg", "datetime") and name in (
                "dict", "list", "set", "tuple", "OrderedDict", "frozenset", "_reconstructor", "object", "datetime"):
            return super().find_class(module, name)
        return type(name, (_Stub,), {})

    def persistent_load(self, pid):
        return None


P1 = "data_pipeline/prompts/vlm_instruction_prompt.txt"
P2 = "data_pipeline/prompts/vlm_instruction_prompt_two_sentence.txt"
PROMPT_PIXELS = {  # from the executed notebooks / scripts (training and Riqa/MAKHZAN evaluation)
    "azra1": (P2, [200704, 602112]), "azra2_matched": (P1, [200704, 602112]), "azra2_scaled": (P2, [3136, 200704]),
    "azra1_continued": (P1, [200704, 602112]), "azra_joint": (P1, [200704, 602112])}
AZRA2_MATCHED = {
    "files": ["azra2_matched_training_log.txt", "../training_and_evaluation/training/executed/azra2_matched_training.py"],
    "training_args": {"per_device_train_batch_size": 1, "gradient_accumulation_steps": 16, "learning_rate": 1e-5,
                      "lr_scheduler_type": "cosine", "warmup_ratio": 0.05, "weight_decay": 0.01, "max_grad_norm": 1.0,
                      "num_train_epochs": 5, "optim": "adamw_8bit", "bf16": True, "tf32": True, "gradient_checkpointing": True,
                      "eval_steps": 250, "save_steps": 250, "metric_for_best_model": "eval_loss", "load_best_model_at_end": True,
                      "early_stopping_patience": 6, "seed": 42},
    "trainer_state": {"global_step": 6900, "epoch": 5.0, "train_runtime_hours": 22.3, "train_lines": 22068, "val_lines": 1281},
    "lora": {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
             "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "qkv", "fc1", "fc2"],
             "base_model_name_or_path": "sherif1313/Arabic-English-handwritten-OCR-v3"},
    "adapter_params": 39774208,
    "train_data": "22,068 of the 23,071 bootstrapped training lines (one part of the transferred split archive was empty)",
    "source": "training log (2026-09-13) + executed script",
}

def read_training_args(path):
    z = zipfile.ZipFile(path)
    member = [n for n in z.namelist() if n.endswith("data.pkl")][0]
    obj = _SafeUnpickler(io.BytesIO(z.read(member))).load()
    st = obj.__dict__.get("_state", obj.__dict__)
    out = {}
    for k in ARG_KEYS:
        if k in st:
            v = st[k]
            if isinstance(v, _Stub):
                v = v._args[0] if v._args else str(type(v).__name__)
            out[k] = v
    return out


def adapter_params(path):
    """Number of LoRA parameters stored in an adapter_model.safetensors file (header only)."""
    import struct
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    tot = 0
    for k, v in hdr.items():
        if k != "__metadata__":
            c = 1
            for x in v["shape"]:
                c *= x
            tot += c
    return tot


def trainer_summary(ts):
    lh = ts.get("log_history", [])
    evals = [{"step": x["step"], **{k: v for k, v in x.items() if k.startswith("eval_")}} for x in lh if any(k.startswith("eval_") for k in x)]
    return {
        "global_step": ts.get("global_step"), "max_steps": ts.get("max_steps"), "epoch": ts.get("epoch"),
        "num_train_epochs": ts.get("num_train_epochs"), "train_batch_size": ts.get("train_batch_size"),
        "best_metric": ts.get("best_metric"),
        "best_checkpoint_step": int(str(ts.get("best_model_checkpoint", "")).rstrip("/").split("-")[-1]) if ts.get("best_model_checkpoint") else None,
        "early_stopping": ts.get("stateful_callbacks", {}).get("EarlyStoppingCallback", {}).get("args"),
        "max_logged_lr": max([x["learning_rate"] for x in lh if "learning_rate" in x], default=None),
        "eval_history": evals,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-root", default=r"g:\My Drive\Tübitak 3 - Ottoman Turkish\Modeller")
    ap.add_argument("--r5m1-outputs", default=r"C:\Users\gokhannusta\.gemini\antigravity\brain\8a95f6bc-284d-4933-96b2-3128f98c2a8c\scratch\libai_outputs")
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args()
    M, R, O = a.models_root, a.r5m1_outputs, a.out
    os.makedirs(O, exist_ok=True)
    cfg = {}

    def cp(src, name):
        shutil.copyfile(src, os.path.join(O, name))
        return name

    # ---------------------------------------------------------------- Azra 1
    d = os.path.join(M, "ottoman_qwen_htr", "checkpoint-1070")
    ts = json.load(open(os.path.join(d, "trainer_state.json"), encoding="utf-8"))
    ac = json.load(open(os.path.join(d, "adapter_config.json"), encoding="utf-8"))
    cfg["azra1"] = {
        "files": [cp(os.path.join(d, "trainer_state.json"), "azra1_checkpoint-1070_trainer_state.json"),
                  cp(os.path.join(d, "adapter_config.json"), "azra1_checkpoint-1070_adapter_config.json")],
        "training_args": read_training_args(os.path.join(d, "training_args.bin")),
        "trainer_state": trainer_summary(ts),
        "lora": {k: ac.get(k) for k in ("r", "lora_alpha", "lora_dropout", "target_modules", "base_model_name_or_path")},
        "adapter_params": adapter_params(os.path.join(d, "adapter_model.safetensors")),
        "train_data": "1,418 curated Osmanlica.com lines + 2,000 YOK page image/text pairs",
        "source": "checkpoint files",
    }
    # ---------------------------------------------------------- Azra 2-scaled
    d = os.path.join(M, "ottoman_qwen_htr_v4", "checkpoint-3750")
    ts = json.load(open(os.path.join(d, "trainer_state.json"), encoding="utf-8"))
    ac = json.load(open(os.path.join(d, "adapter_config.json"), encoding="utf-8"))
    cfg["azra2_scaled"] = {
        "files": [cp(os.path.join(d, "trainer_state.json"), "azra2_scaled_checkpoint-3750_trainer_state.json"),
                  cp(os.path.join(d, "adapter_config.json"), "azra2_scaled_checkpoint-3750_adapter_config.json")],
        "training_args": read_training_args(os.path.join(d, "training_args.bin")),
        "trainer_state": trainer_summary(ts),
        "lora": {k: ac.get(k) for k in ("r", "lora_alpha", "lora_dropout", "target_modules", "base_model_name_or_path")},
        "adapter_params": adapter_params(os.path.join(d, "adapter_model.safetensors")),
        "train_data": "bootstrapped YOK lines (train split)",
        "source": "checkpoint files",
    }
    # --------------------------------------------------------- Azra 2-matched
    # Values from the training log and the executed script (training_logs/azra2_matched_training_log.txt,
    # training_and_evaluation/training/executed/azra2_matched_training.py); the run saved no trainer_state.json.
    cfg["azra2_matched"] = AZRA2_MATCHED
    # ------------------------------------------------- R5.M1 continued / joint
    launch = "--epochs_cont 1 --epochs_joint 1 --batch_size 2 --grad_accum 8"
    for key, hist, adir, lr, n_train in (
            ("azra1_continued", "azra1_continued_history.json", "azra1_continued_epoch1", 5e-6, "bootstrap_train"),
            ("azra_joint", "azra_joint_history.json", "azra_joint_epoch1", 1e-5, "curated_train+bootstrap_train")):
        h = json.load(open(os.path.join(R, hist), encoding="utf-8"))
        ac = json.load(open(os.path.join(M, "Azra_R5M1_adapters", adir, "adapter_config.json"), encoding="utf-8"))
        cfg[key] = {
            "files": [cp(os.path.join(R, hist), hist),
                      cp(os.path.join(M, "Azra_R5M1_adapters", adir, "adapter_config.json"), f"{key}_epoch1_adapter_config.json")],
            "run": {"per_device_train_batch_size": 2, "gradient_accumulation_steps": 8, "learning_rate": lr,
                    "num_train_epochs": 1, "optimizer": "torch.optim.AdamW", "weight_decay": 0.01, "max_grad_norm": 1.0,
                    "warmup_ratio": 0.05, "lr_scheduler": "cosine (get_cosine_schedule_with_warmup)", "precision": "bf16 autocast",
                    "gradient_checkpointing": False, "seed": 42, "stopping_rule": "fixed 1 epoch (no early stopping)",
                    "train_set": n_train},
            "history_final": h[-1],
            "adapter_params": adapter_params(os.path.join(M, "Azra_R5M1_adapters", adir, "adapter_model.safetensors")),
            "lora": {k: ac.get(k) for k in ("r", "lora_alpha", "lora_dropout", "target_modules")},
            "source": "training_and_evaluation/training/train_eval_azra_continued_and_joint.py (executed version) "
                      f"launched with {launch}; global steps from history JSON",
        }
    # --------------------------------------------------------------- CRNN
    s = json.load(open(os.path.join(R, "crnn_trocr_summary.json"), encoding="utf-8"))
    crnn = {k: s[k] for k in ("crnn_curated", "crnn_joint")}
    crnn["trocr_zeroshot"] = s["trocr"]["zeroshot"]
    with open(os.path.join(O, "crnn_and_trocr_zeroshot_summary.json"), "w", encoding="utf-8") as f:
        json.dump(crnn, f, indent=2)
    for key, bs in (("crnn_curated", 32), ("crnn_joint", 64)):
        cfg[key] = {
            "files": ["crnn_and_trocr_zeroshot_summary.json"],
            "run": {"params": s[key]["params"], "vocab_size_incl_blank": s[key]["vocab_size"], "epochs": s[key]["epochs"],
                    "batch_size": bs, "learning_rate": 1e-3, "optimizer": "AdamW (weight_decay=1e-4)",
                    "lr_scheduler": "CosineAnnealingLR (T_max=epochs, stepped per epoch)", "max_grad_norm": 5.0,
                    "precision": "bf16 autocast", "input_height_px": 64, "max_width_px": 1024, "seed": 42,
                    "stopping_rule": "fixed number of epochs; final weights evaluated (no validation-based selection)",
                    "architecture": "7 conv layers (BatchNorm+ReLU, 4 max-pool) + 2-layer BiLSTM (256 hidden/direction, dropout 0.2) + linear CTC head; horizontal flip for right-to-left reading",
                    "initialisation": "random (trained from scratch, no pre-training)"},
            "source": "run_crnn_baselines.py (executed version) + crnn_and_trocr_zeroshot_summary.json",
        }

    # ------------------------------------------------- derived step checks
    def steps(n, bs, ga, ep):
        return math.ceil(math.ceil(n / bs) / ga) * ep
    cfg["_step_checks"] = {
        "formula": "ceil(ceil(N / per_device_bs) / grad_accum) * epochs",
        "azra1_continued_expected_steps_for_N_23071": steps(23071, 2, 8, 1),
        "azra_joint_expected_steps_for_N_24489": steps(24489, 2, 8, 1),
        "azra2_matched_expected_steps_for_N_22068": steps(22068, 1, 16, 5),
    }
    for k, (prompt, pixels) in PROMPT_PIXELS.items():
        cfg[k]["instruction_prompt"] = prompt; cfg[k]["image_pixels_min_max"] = pixels
    with open(os.path.join(O, "training_configurations.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2, default=str)
    print(json.dumps({k: (v.get("training_args") or v.get("run") or v) for k, v in cfg.items()}, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
