"""Build the unlabelled Phase 2 human-labelling kit from raw non-review sources.

Sources (no product reviews — excludes Flipkart and IndicSentiment):
  - PolyAI/banking77 (English; exported via system Python if pyarrow is absent in .venv)
  - hpe-ai/customer-complaints (English CFPB narratives)
  - MohammadOthman/mo-customer-support-tweets-945k (English, Hindi, Hinglish)

No category filtering is applied. Texts already in data/v5/ and Marathi texts are excluded.
Outputs:
  - labels/dev.csv (200 rows: 120 EN, 50 HI, 30 HG)
  - labels/test.csv (200 rows: 120 EN, 50 HI, 30 HG)
  - labels/second_rater.csv (100 rows copied from dev.csv: 60 EN, 25 HI, 15 HG)
All label columns (category, priority, needs_human, notes) are left blank.
"""

from __future__ import annotations

import csv
import json
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from huggingface_hub import hf_hub_download  # noqa: E402

from nexus.v5_builder import _clean_text, _PROFANITY_RE  # noqa: E402
from src.models.loader import resolve_hf_revision  # noqa: E402
from src.utils.hashing import normalize_text_for_dedup  # noqa: E402

SEED = 42
TARGET_HINDI = 100
TARGET_HINGLISH = 60
TARGET_EN_PER_SOURCE = 80  # 80 * 3 = 240 English -> 400 total
SECOND_RATER_PER_LANG = {"english": 60, "hindi": 25, "hinglish": 15}

DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")
# Exclude Marathi-specific character (ळ) and high-frequency Marathi function words
MARATHI_DEV_RE = re.compile(
    r"ळ|(?<![\w\u0900-\u097f])(?:आहे|आहेत|नाही|माझ्या|माझा|माझी|माझे|तुमच्या|तुमचा|तुमची|तुम्ही|"
    r"मला|आम्हाला|होते|होता|होती|मिळाले|मिळाला|मिळाली|करतो|करते|करतात|केले|केला|केली|झाले|झाला|झाली|"
    r"आणि|पण|कधी|कसे|काय|अजून|कृपया\s+माझ|मध्ये|कडून|साठी|येत|येईल|पाहिजे)(?![\w\u0900-\u097f])"
)
# Distinctive Hindi markers to avoid Japanese/non-Hindi scripts that contain a stray Devanagari char
HINDI_DEV_RE = re.compile(
    r"(?<![\w\u0900-\u097f])(?:है|हैं|नहीं|मेरा|मेरी|मेरे|मुझे|आपका|आपके|आपकी|मैं|हम|को|से|का|की|के|"
    r"में|पर|और|कब|कैसे|क्या|क्यों|अभी|तक|गया|गई|गए|हुआ|हुई|हुए|रहा|रही|रहे|होगा|होगी|हो|था|थी|थे|"
    r"किया|करें|करो|कीजिए|दीजिए|चाहिए|वाला|वाली|वाले|कोई|कुछ|यह|वह|भी|न|ही|तो|या|लिए)(?![\w\u0900-\u097f])"
)
MARATHI_LAT_RE = re.compile(
    r"\b(?:ahe|aahe|ahet|majha|majhi|majhe|mazya|tumhi|tumchya|mala|amhala|kela|keli|kele|"
    r"jhala|jhali|jhale|ani|kase|kadhi|milale|milala|milali|pahije|madhe|sathi)\b",
    re.I,
)
# Genuine Romanized Hindi words (no brand names, no English homographs, no city-name collisions like 'gaya')
HINGLISH_DISTINCT_RE = re.compile(
    r"\b(?:nahi|nhi|nahin|mera|meri|mere|karo|kardo|karna|krdo|krna|karne|karke|kijiye|"
    r"paisa|paise|rupaye|kab|kaise|kya|kyun|kyu|kahan|bhai|bhaiya|abhi|hua|hui|hue|hoga|hogi|"
    r"chahiye|batao|dikkat|pareshan|aaya|aayi|aaye|humne|maine|mujhe|aapka|aapke|aapki|aapko|"
    r"bahut|bhot|raha|rahi|rahe|rha|rhi|rhe|milega|wapas|wapis|bhejo|hai|hain|aur|lekin|"
    r"kripya|turant|jaldi|samasya|kharab|galat|galti|glti|baat|radd|bina|wala|wali|wale|"
    r"sakta|sakti|band|bnd|yaar|tha|thi|kat|gya|gyi|gye|gaye|gayi|honge|hone|hota|hoti|"
    r"apna|apni|apne|diya|liya|kiya|kiye|dekh|dekho|sunlo|suniyega|kuch|koi|toh|mein|hun|hoon)\b",
    re.I,
)


def _load_v5_dedup_sets() -> Tuple[Set[str], Set[str]]:
    norms: Set[str] = set()
    raws: Set[str] = set()
    for p in (ROOT / "data/v5").rglob("*.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            txt = str(json.loads(line).get("text", "")).strip()
            if txt:
                raws.add(txt.lower())
                norms.add(normalize_text_for_dedup(txt))
    return norms, raws


def _load_banking77_texts() -> List[str]:
    paths = [
        hf_hub_download(
            "PolyAI/banking77",
            f"data/{sp}-00000-of-00001.parquet",
            repo_type="dataset",
            revision=resolve_hf_revision("PolyAI/banking77", repo_type="dataset"),
            local_files_only=True,
        )
        for sp in ("train", "test")
    ]
    try:
        import pyarrow.parquet as pq  # type: ignore

        texts: List[str] = []
        for p in paths:
            col = pq.read_table(p, columns=["text"]).column("text").to_pylist()
            texts.extend(str(t) for t in col if t)
        return texts
    except ImportError:
        # Fallback to a non-venv system python if .venv lacks pyarrow
        venv_dir = str(Path(sys.executable).resolve().parent).lower()
        path_parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p and str(Path(p).resolve()).lower() != venv_dir]
        sys_py = shutil.which("python", path=os.pathsep.join(path_parts)) or "python"
        code = (
            "import json, sys, pyarrow.parquet as pq; "
            "out = []; "
            "[out.extend(str(t) for t in pq.read_table(p, columns=['text']).column('text').to_pylist() if t) for p in sys.argv[1:]]; "
            "print(json.dumps(out, ensure_ascii=True))"
        )
        res = subprocess.run([sys_py, "-c", code, *paths], check=True, capture_output=True, text=True, encoding="utf-8")
        return list(json.loads(res.stdout))


def _load_cfpb_texts() -> List[str]:
    csv_path = hf_hub_download(
        "hpe-ai/customer-complaints",
        "customer-complaints.csv",
        repo_type="dataset",
        revision=resolve_hf_revision("hpe-ai/customer-complaints", repo_type="dataset"),
        local_files_only=True,
    )
    texts: List[str] = []
    with open(csv_path, encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            narr = str(row.get("Consumer_complaint_narrative") or "").strip()
            if 45 <= len(narr) <= 480:
                narr = re.sub(r"(?:\bXXXX\b[\s,/]*){2,}", "[REDACTED] ", narr)
                texts.append(narr)
    return texts


def _load_tweets() -> List[str]:
    tw_path = hf_hub_download(
        "MohammadOthman/mo-customer-support-tweets-945k",
        "preprocessed_data.json",
        repo_type="dataset",
        revision=resolve_hf_revision("MohammadOthman/mo-customer-support-tweets-945k", repo_type="dataset"),
        local_files_only=True,
    )
    with open(tw_path, encoding="utf-8") as f:
        data = json.load(f)
    return [str(r.get("input") or "").strip() for r in data]


def _write_csv(path: Path, rows: List[Tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "text", "category", "priority", "needs_human", "notes"])
        for row_id, text in rows:
            writer.writerow([row_id, text, "", "", "", ""])


def main() -> int:
    rng = random.Random(SEED)
    v5_norms, v5_raws = _load_v5_dedup_sets()
    seen: Set[str] = set(v5_norms)

    def _accept(raw: str, min_len: int = 22, max_len: int = 400) -> str | None:
        if len(raw) < min_len or len(raw) > max_len or _PROFANITY_RE.search(raw):
            return None
        txt = _clean_text(raw)
        if len(txt) < min_len or txt.lower() in v5_raws:
            return None
        norm = normalize_text_for_dedup(txt)
        if len(norm) < 12 or norm in seen:
            return None
        seen.add(norm)
        return txt

    print("[Phase 2] Scanning raw tweets (no category filtering)...")
    tweets = _load_tweets()
    rng.shuffle(tweets)

    hi_pool: List[str] = []
    hg_pool: List[str] = []
    en_tw_pool: List[str] = []
    marathi_skipped = 0

    for raw in tweets:
        has_dev = bool(DEVANAGARI_RE.search(raw))
        if has_dev:
            if MARATHI_DEV_RE.search(raw):
                marathi_skipped += 1
                continue
            if not HINDI_DEV_RE.search(raw):
                continue
            if len(hi_pool) < TARGET_HINDI:
                txt = _accept(raw, min_len=25, max_len=360)
                if txt:
                    hi_pool.append(txt)
        else:
            toks = {m.lower() for m in HINGLISH_DISTINCT_RE.findall(raw)}
            if len(toks) >= 2:
                if MARATHI_LAT_RE.search(raw):
                    marathi_skipped += 1
                    continue
                if len(hg_pool) < TARGET_HINGLISH:
                    txt = _accept(raw, min_len=25, max_len=360)
                    if txt:
                        hg_pool.append(txt)
            elif len(en_tw_pool) < TARGET_EN_PER_SOURCE:
                # Plain English tweet (no Hinglish markers, no Devanagari)
                if len(toks) == 0:
                    txt = _accept(raw, min_len=25, max_len=360)
                    if txt:
                        en_tw_pool.append(txt)

        if len(hi_pool) >= TARGET_HINDI and len(hg_pool) >= TARGET_HINGLISH and len(en_tw_pool) >= TARGET_EN_PER_SOURCE:
            break

    print("[Phase 2] Sampling Banking77 (no category filtering)...")
    b77_raw = _load_banking77_texts()
    rng.shuffle(b77_raw)
    en_b77_pool: List[str] = []
    for raw in b77_raw:
        if DEVANAGARI_RE.search(raw):
            continue
        txt = _accept(raw, min_len=18, max_len=360)
        if txt:
            en_b77_pool.append(txt)
        if len(en_b77_pool) >= TARGET_EN_PER_SOURCE:
            break

    print("[Phase 2] Sampling CFPB complaints (no category filtering)...")
    cfpb_raw = _load_cfpb_texts()
    rng.shuffle(cfpb_raw)
    en_cfpb_pool: List[str] = []
    for raw in cfpb_raw:
        if DEVANAGARI_RE.search(raw):
            continue
        txt = _accept(raw, min_len=35, max_len=480)
        if txt:
            en_cfpb_pool.append(txt)
        if len(en_cfpb_pool) >= TARGET_EN_PER_SOURCE:
            break

    en_all = en_tw_pool + en_b77_pool + en_cfpb_pool
    rng.shuffle(en_all)
    rng.shuffle(hi_pool)
    rng.shuffle(hg_pool)

    # 50/50 split per language
    def _half(items: List[str], lang_tag: str) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
        mid = len(items) // 2
        dev = [(lang_tag, t) for t in items[:mid]]
        test = [(lang_tag, t) for t in items[mid:]]
        return dev, test

    en_dev, en_test = _half(en_all, "english")
    hi_dev, hi_test = _half(hi_pool, "hindi")
    hg_dev, hg_test = _half(hg_pool, "hinglish")

    dev_tagged = en_dev + hi_dev + hg_dev
    test_tagged = en_test + hi_test + hg_test
    rng.shuffle(dev_tagged)
    rng.shuffle(test_tagged)

    dev_rows = [(f"dev_{i + 1:03d}", t) for i, (_, t) in enumerate(dev_tagged)]
    test_rows = [(f"test_{i + 1:03d}", t) for i, (_, t) in enumerate(test_tagged)]

    # Copy 100 dev rows to second_rater.csv (stratified by language, fixed seed)
    second_indices: List[int] = []
    by_lang_idx: Dict[str, List[int]] = {"english": [], "hindi": [], "hinglish": []}
    for i, (lang, _) in enumerate(dev_tagged):
        by_lang_idx[lang].append(i)
    for lang, quota in SECOND_RATER_PER_LANG.items():
        idxs = list(by_lang_idx[lang])
        rng.shuffle(idxs)
        second_indices.extend(idxs[:quota])
    second_indices.sort()
    second_rows = [dev_rows[i] for i in second_indices]

    out_dir = ROOT / "labels"
    _write_csv(out_dir / "dev.csv", dev_rows)
    _write_csv(out_dir / "test.csv", test_rows)
    _write_csv(out_dir / "second_rater.csv", second_rows)

    print(
        f"Done (seed={SEED}): "
        f"EN={len(en_all)} (tw={len(en_tw_pool)}, b77={len(en_b77_pool)}, cfpb={len(en_cfpb_pool)}), "
        f"HI={len(hi_pool)}, HG={len(hg_pool)}, marathi_skipped={marathi_skipped}"
    )
    print(f"Wrote labels/dev.csv ({len(dev_rows)}), labels/test.csv ({len(test_rows)}), labels/second_rater.csv ({len(second_rows)})")
    print(
        f"Split counts -> dev: EN={len(en_dev)} HI={len(hi_dev)} HG={len(hg_dev)} | "
        f"test: EN={len(en_test)} HI={len(hi_test)} HG={len(hg_test)} | "
        f"second_rater: {SECOND_RATER_PER_LANG}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
