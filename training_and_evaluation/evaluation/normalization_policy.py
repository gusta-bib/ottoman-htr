#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Canonical Ottoman Turkish orthographic normalisation policy (manuscript Section 3.4.1
and Appendix B).  The code-point tables below ARE the specification: Appendix B of the
manuscript is generated from `transformation_table()`, so paper and code cannot drift.

Order of operations
  0. clean_raw_output (applied to BOTH raw and normalised scoring):
       remove <think>...</think> / <reasoning>...</reasoning> blocks and stray tags,
       strip each line, drop empty lines, join lines with a single space.
  1. Ya unification   : U+064A, U+0649            -> U+06CC
  2. Kaf unification  : U+0643, U+06AD            -> U+06A9
  3. Deletion         : U+064B..U+065F (harakat, incl. hamza/madda combining marks),
                        U+0670 (superscript alef), U+0640 (tatweel),
                        U+200C (ZWNJ), U+200D (ZWJ)
  4. Whitespace       : every run of Unicode whitespace -> one U+0020; trim ends.

History: the version published in the repository before this revision (git HEAD
858fa9c) implemented steps 0, 1, U+0643 -> U+06A9, ZWNJ/ZWJ deletion and step 4 only;
it did NOT map U+06AD and did NOT delete U+064B..U+065F, U+0670, U+0640.
"""

import re
import unicodedata

YA_MAP = {"ي": "ی", "ى": "ی"}
KAF_MAP = {"ك": "ک", "ڭ": "ک"}
DELETE_CODEPOINTS = [*range(0x064B, 0x0660), 0x0670, 0x0640, 0x200C, 0x200D]

_TRANSLATE = {ord(k): v for k, v in {**YA_MAP, **KAF_MAP}.items()}
_TRANSLATE.update({cp: None for cp in DELETE_CODEPOINTS})
_WS = re.compile(r"\s+")


def clean_raw_output(text) -> str:
    """Strip reasoning tags and join lines; never changes orthography."""
    if text is None:
        return ""
    if isinstance(text, float) and text != text:  # NaN from pandas
        return ""
    text = str(text)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"<reasoning>.*?</reasoning>", "", text, flags=re.DOTALL)
    for tag in ("</think>", "<think>", "</reasoning>", "<reasoning>"):
        text = text.replace(tag, "")
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    return " ".join(lines).strip()


def normalize_ottoman_text(text) -> str:
    """Apply the canonical normalisation policy (steps 0-4 above)."""
    text = clean_raw_output(text)
    if not text:
        return ""
    text = text.translate(_TRANSLATE)
    return _WS.sub(" ", text).strip()


def _name(cp):
    try:
        return unicodedata.name(chr(cp))
    except ValueError:
        return "<unnamed>"


def transformation_table():
    """Rows (source code point, source name, action, target code point, target name)."""
    rows = []
    for src, dst in list(YA_MAP.items()) + list(KAF_MAP.items()):
        rows.append((f"U+{ord(src):04X}", _name(ord(src)), "map", f"U+{ord(dst):04X}", _name(ord(dst))))
    for cp in DELETE_CODEPOINTS:
        rows.append((f"U+{cp:04X}", _name(cp), "delete", "", ""))
    return rows


if __name__ == "__main__":
    for r in transformation_table():
        print("\t".join(r))
