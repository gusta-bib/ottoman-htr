#!/usr/bin/env python3
# LEGACY - the normalisation code that was public at git HEAD 858fa9c (before this revision).
# Kept ONLY so that master_evaluation_suite.py can document how the Riqa-112 normalised
# values changed when the policy was completed. Do not use for evaluation.
# -*- coding: utf-8 -*-
"""
================================================================================
Ottoman HTR Normalization Policy (Paper Section 4.3 & Reviewer Response)
================================================================================
This module defines the canonical normalization rules used throughout the
evaluation protocols to decouple systemic orthographic variations (e.g., Arabic
vs. Persian/Ottoman Ye and Kaf) from OCR transcription errors:

1. Letter Canonicalization:
   - Ya variants: \u064a (Arabic Yeh), \u0649 (Alef Maksura) -> \u06cc (Farsi/Ottoman Yeh)
   - Kef variants: \u0643 (Arabic Kaf) -> \u06a9 (Keheh)
2. Control Character Stripping:
   - Zero-Width Non-Joiner (\u200c, ZWNJ)
   - Zero-Width Joiner (\u200d, ZWJ)
3. Thinking/Reasoning Tag Stripping:
   - <think>...</think>, <reasoning>...</reasoning>
4. Whitespace Collapsing:
   - Multiple spaces and internal newlines collapsed to single space
================================================================================
"""

import re

def normalize_ottoman_text(text: str) -> str:
    """
    Applies the standardized paper normalization policy to Ottoman Arabic text.
    """
    if not text:
        return ""

    # Strip LLM reasoning tags
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    text = re.sub(r'<reasoning>.*?</reasoning>', '', text, flags=re.DOTALL)
    text = text.replace('</think>', '').replace('<think>', '')
    text = text.replace('</reasoning>', '').replace('<reasoning>', '')

    # Strip newlines and excess whitespace
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    text = " ".join(lines) if lines else ""

    # Orthographic letter normalization
    # Ya unification
    text = text.replace('\u064a', '\u06cc')
    text = text.replace('\u0649', '\u06cc')

    # Kef unification
    text = text.replace('\u0643', '\u06a9')

    # Strip invisible zero-width boundary markers
    text = text.replace('\u200c', '')
    text = text.replace('\u200d', '')

    # Collapse multiple whitespaces
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def clean_raw_output(text: str) -> str:
    """
    Lightweight cleaning that strips reasoning tags and trailing spaces
    without altering orthographic characters (Raw CER/WER).
    """
    if not text:
        return ""
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    text = re.sub(r'<reasoning>.*?</reasoning>', '', text, flags=re.DOTALL)
    text = text.replace('</think>', '').replace('<think>', '')
    text = text.replace('</reasoning>', '').replace('<reasoning>', '')
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    text = " ".join(lines) if lines else ""
    return text.strip()
