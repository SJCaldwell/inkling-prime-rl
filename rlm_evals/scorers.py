"""Paper-faithful scorers for all 5 RLM paper benchmarks."""

from __future__ import annotations

import ast
from collections import Counter
import re
import string
from typing import Any
import unicodedata

from rlm_evals.types import EvalTask

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_PAIR_PAREN_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)")
_PAIR_LINE_RE = re.compile(r"^\s*[-*]?\s*(\d+)\s*[,:\s]+\s*(\d+)\s*$")
_ANSWER_TAG_RE = re.compile(r"(?:^|\n)\s*(?:FINAL\s+ANSWER|ANSWER|Label|User)\s*[:=]\s*(.+)", re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")


def _normalize_text(text: str) -> str:
    # Fold Unicode diacritics (e.g. "Rodríguez" -> "Rodriguez") before lowercasing
    s = "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if unicodedata.category(ch) != "Mn"
    )
    s = s.lower().strip()
    s = s.replace("**", "").replace("`", "").replace('"', "").replace("'", "")
    s = _ARTICLES_RE.sub(" ", s)
    s = s.translate(str.maketrans({p: " " for p in string.punctuation}))
    return " ".join(s.split())


def _extract_marked_answer(text: str) -> str:
    """Extract the most likely final answer span from an agent response."""
    raw = text.strip()
    if not raw:
        return ""
    boxed = _BOXED_RE.findall(raw)
    if boxed:
        return boxed[-1].strip()
    tags = _ANSWER_TAG_RE.findall(raw)
    if tags:
        cand = tags[-1].strip()
        cand = cand.strip("*`\"' .")
        if cand:
            return cand
    # Fall back to last non-empty line
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    return lines[-1].strip("*`\"' .") if lines else ""


def _parse_gold_list(gold: Any) -> list[str]:
    if isinstance(gold, list):
        return [str(x).strip() for x in gold]
    if isinstance(gold, str):
        s = gold.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                parsed = ast.literal_eval(s)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed]
            except (SyntaxError, ValueError):
                pass
        return [s]
    return [str(gold).strip()]


def score_s_niah(task: EvalTask, prediction: str) -> tuple[float, float, dict[str, Any]]:
    gold = str(task.gold).strip()
    extracted = _extract_marked_answer(prediction)
    norm_gold = _normalize_text(gold)
    exact = float(_normalize_text(extracted) == norm_gold)
    # Also accept exact substring of the unique needle token in the extracted answer or full prediction
    contains = float(bool(gold) and (gold.lower() in extracted.lower() or gold.lower() in prediction.lower()))
    score = max(exact, contains)
    return score, exact, {"extracted": extracted, "gold": gold, "contains": bool(contains)}


def score_oolong(task: EvalTask, prediction: str) -> tuple[float, float, dict[str, Any]]:
    """Official OOLONG scoring (Bertsch et al. 2025 / rlm.pdf Table 1).

    - ANSWER_TYPE.NUMERIC: 0.75 ** abs(pred_int - gold_int)
    - ANSWER_TYPE.LABEL / COMPARISON / USER / DATE: normalized exact match against gold set
    """
    gold_items = _parse_gold_list(task.gold)
    answer_type = str(task.metadata.get("answer_type", "")).upper()
    extracted = _extract_marked_answer(prediction)

    if "NUMERIC" in answer_type:
        gold_nums = re.findall(r"-?\d+", " ".join(gold_items))
        gold_val = int(gold_nums[0]) if gold_nums else 0
        pred_nums = re.findall(r"-?\d+", extracted.replace(",", ""))
        if not pred_nums:
            # Try scanning the last 5 lines if the final line had no digits
            tail = "\n".join(prediction.strip().splitlines()[-5:])
            pred_nums = re.findall(r"-?\d+", tail.replace(",", ""))
        if not pred_nums:
            return 0.0, 0.0, {"extracted": extracted, "gold": gold_val, "pred_num": None}
        pred_val = int(pred_nums[-1])
        diff = abs(pred_val - gold_val)
        score = float(0.75**diff)
        exact = float(diff == 0)
        return score, exact, {"extracted": extracted, "gold": gold_val, "pred_num": pred_val, "abs_diff": diff}

    norm_golds = [_normalize_text(g) for g in gold_items]
    norm_pred = _normalize_text(extracted)
    if norm_pred in norm_golds:
        return 1.0, 1.0, {"extracted": extracted, "gold": gold_items}

    # Handle verbose formatting like "Label: numeric value" or "human being is more common than ..."
    if "USER" in answer_type:
        pred_ids = re.findall(r"\b\d{4,7}\b", extracted)
        if pred_ids and _normalize_text(pred_ids[-1]) in norm_golds:
            return 1.0, 1.0, {"extracted": pred_ids[-1], "gold": gold_items}
    elif "COMPARISON" in answer_type:
        for phrase in ("more common than", "less common than", "same frequency as"):
            if phrase in norm_pred and phrase in norm_golds:
                return 1.0, 1.0, {"extracted": phrase, "gold": gold_items}
    elif "LABEL" in answer_type:
        # Match longest valid label present inside the extracted answer span
        labels = [
            "description and abstract concept",
            "numeric value",
            "human being",
            "abbreviation",
            "location",
            "entity",
        ]
        found = [lbl for lbl in labels if lbl in norm_pred]
        if len(found) == 1 and found[0] in norm_golds:
            return 1.0, 1.0, {"extracted": found[0], "gold": gold_items}

    return 0.0, 0.0, {"extracted": extracted, "gold": gold_items}


def parse_predicted_pairs(text: str) -> set[tuple[int, int]]:
    """Parse `(user_id_1, user_id_2)` pairs into a canonical set of `(lo, hi)` with `lo < hi`."""
    pairs: set[tuple[int, int]] = set()
    for a_str, b_str in _PAIR_PAREN_RE.findall(text):
        a, b = int(a_str), int(b_str)
        if a != b:
            pairs.add((a, b) if a < b else (b, a))
    if not pairs:
        for line in text.splitlines():
            m = _PAIR_LINE_RE.match(line)
            if m:
                a, b = int(m.group(1)), int(m.group(2))
                if a != b:
                    pairs.add((a, b) if a < b else (b, a))
    return pairs


def score_oolong_pairs(task: EvalTask, prediction: str) -> tuple[float, float, dict[str, Any]]:
    """Pair-set F1 score (rlm.pdf Table 1 & Appendix D.1)."""
    gold_pairs: set[tuple[int, int]] = {
        (min(int(a), int(b)), max(int(a), int(b)))
        for a, b in task.gold
        if int(a) != int(b)
    }
    pred_pairs = parse_predicted_pairs(prediction)
    if not gold_pairs and not pred_pairs:
        return 1.0, 1.0, {"tp": 0, "pred_count": 0, "gold_count": 0, "precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not pred_pairs or not gold_pairs:
        return 0.0, 0.0, {
            "tp": 0,
            "pred_count": len(pred_pairs),
            "gold_count": len(gold_pairs),
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        }
    tp = len(pred_pairs & gold_pairs)
    precision = tp / len(pred_pairs)
    recall = tp / len(gold_pairs)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    exact = float(pred_pairs == gold_pairs)
    return f1, exact, {
        "tp": tp,
        "pred_count": len(pred_pairs),
        "gold_count": len(gold_pairs),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def score_codeqa(task: EvalTask, prediction: str) -> tuple[float, float, dict[str, Any]]:
    """Exact multiple-choice accuracy (`A`/`B`/`C`/`D`) for LongBench-v2 CodeQA."""
    gold = str(task.gold).strip().upper()
    raw = prediction.strip()
    pred_letter = ""

    # 1. Explicit Answer: X / \boxed{X} / The correct answer is (X)
    patterns = [
        r"(?:FINAL\s+ANSWER|ANSWER)\s*[:=]\s*[\(\[\*\`]*([A-D])[\)\]\*\`]*(?:\b|$)",
        r"\\boxed\{\s*([A-D])\s*\}",
        r"(?:correct\s+answer|choice|option)\s+(?:is|would\s+be)\s*[:=]?\s*[\(\[\*\`]*([A-D])[\)\]\*\`]*(?:\b|$)",
    ]
    for pat in patterns:
        matches = re.findall(pat, raw, flags=re.IGNORECASE)
        if matches:
            pred_letter = matches[-1].upper()
            break

    # 2. Standalone letter on final non-empty line
    if not pred_letter:
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        if lines:
            m = re.match(r"^[\(\[\*\`]*([A-D])[\)\]\*\`\.:]*$", lines[-1])
            if m:
                pred_letter = m.group(1).upper()

    exact = float(pred_letter == gold)
    return exact, exact, {"predicted_choice": pred_letter, "gold_choice": gold}


def score_browsecomp_plus(task: EvalTask, prediction: str) -> tuple[float, float, dict[str, Any]]:
    """Normalized exact / token-F1 / containment scorer for BrowseComp-Plus."""
    gold = str(task.gold).strip()
    extracted = _extract_marked_answer(prediction)
    norm_gold = _normalize_text(gold)
    norm_pred = _normalize_text(extracted)

    exact = float(bool(norm_gold) and norm_pred == norm_gold)
    contains = float(
        bool(norm_gold)
        and (norm_gold in norm_pred or (len(norm_gold) >= 4 and norm_gold in _normalize_text(prediction)))
    )

    gold_toks = norm_gold.split()
    pred_toks = norm_pred.split()
    if gold_toks and pred_toks:
        common = sum((Counter(gold_toks) & Counter(pred_toks)).values())
        prec = common / len(pred_toks)
        rec = common / len(gold_toks)
        tok_f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    else:
        tok_f1 = 0.0

    # Primary binary accuracy matches exact or clean normalized answer containment
    score = max(exact, contains)
    return score, exact, {
        "extracted": extracted,
        "gold": gold,
        "contains": bool(contains),
        "token_f1": round(tok_f1, 4),
    }


def score_task(task: EvalTask, prediction: str) -> tuple[float, float, dict[str, Any]]:
    if task.benchmark == "s_niah":
        return score_s_niah(task, prediction)
    if task.benchmark == "oolong":
        return score_oolong(task, prediction)
    if task.benchmark == "oolong_pairs":
        return score_oolong_pairs(task, prediction)
    if task.benchmark == "codeqa":
        return score_codeqa(task, prediction)
    if task.benchmark == "browsecomp_plus":
        return score_browsecomp_plus(task, prediction)
    raise ValueError(f"Unknown benchmark: {task.benchmark}")
