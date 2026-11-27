#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Latin-to-Arabic reverse-transliteration of YOK thesis page transcriptions (manuscript Section 3.1, Appendix A).

The system prompt is read verbatim from prompts/reverse_transliteration_system_prompt.txt, the same file that
Appendix A of the manuscript reproduces.  The model identifier defaults to the model named in the manuscript
(Gemini 3.1 Flash Lite); pass --model to override.  The API key is read from the GEMINI_API_KEY environment
variable and is never stored.

Usage
  python reverse_transliteration.py --in-dir latin_pages/ --out-dir arabic_pages/
  python reverse_transliteration.py --input page.txt --output page_ar.txt
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SYSTEM_PROMPT = open(os.path.join(HERE, "prompts", "reverse_transliteration_system_prompt.txt"), encoding="utf-8").read()
DEFAULT_MODEL = "gemini-3.1-flash-lite"


def transliterate(text, model=DEFAULT_MODEL, temperature=0.1, retries=3):
    from google import genai
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    for k in range(retries):
        try:
            r = client.models.generate_content(model=model, contents=text,
                                               config={"system_instruction": SYSTEM_PROMPT, "temperature": temperature})
            return (r.text or "").strip()
        except Exception as e:  # network / quota errors: retry with back-off
            print(f"attempt {k + 1} failed: {e}", file=sys.stderr)
            time.sleep(5 * (k + 1))
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input"); ap.add_argument("--output")
    ap.add_argument("--in-dir"); ap.add_argument("--out-dir")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--temperature", type=float, default=0.1)
    a = ap.parse_args()
    jobs = []
    if a.input:
        jobs.append((a.input, a.output))
    elif a.in_dir:
        os.makedirs(a.out_dir, exist_ok=True)
        jobs = [(os.path.join(a.in_dir, f), os.path.join(a.out_dir, f)) for f in sorted(os.listdir(a.in_dir)) if f.endswith(".txt")]
    else:
        ap.error("give --input or --in-dir")
    for src, dst in jobs:
        if dst and os.path.exists(dst):
            continue
        out = transliterate(open(src, encoding="utf-8").read(), a.model, a.temperature)
        if dst:
            open(dst, "w", encoding="utf-8").write(out)
        else:
            print(out)


if __name__ == "__main__":
    main()
