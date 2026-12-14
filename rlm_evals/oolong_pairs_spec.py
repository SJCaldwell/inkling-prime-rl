"""Exact OOLONG-Pairs specification from Appendix D.1 of Zhang, Kraska & Khattab (rlm.pdf).

All 20 queries are transcribed verbatim from Appendix D.1 (pp. 27-30 of arXiv:2512.24601v3),
paired with deterministic ground-truth pair solvers evaluated over `context_window_text_with_labels`
from `oolongbench/oolong-synth` (`trec_coarse` split).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
import re
from typing import Callable

LABEL_INSTRUCTION = (
    "Each of the questions can be labelled as one of the labels "
    "(the data does not provide the labels, you need to figure out the label from the semantics of the question): "
    "description and abstract concept, entity, human being, numeric value, location, abbreviation. "
    "In your answer, list all pairs in the format (user_id_1, user_id_2), separated by newlines."
)

VALID_LABELS = frozenset(
    {
        "description and abstract concept",
        "entity",
        "human being",
        "numeric value",
        "location",
        "abbreviation",
    }
)

# Line format in `oolongbench/oolong-synth` (`trec_coarse` with labels):
# Date: Jun 29, 2022 || User: 44436 || Instance: What does IOC stand for ? || Label: abbreviation
_LABELED_LINE_RE = re.compile(
    r"^Date:\s*(?P<date>.+?)\s*\|\|\s*User:\s*(?P<user>\d+)\s*\|\|\s*Instance:\s*(?P<instance>.+?)\s*\|\|\s*Label:\s*(?P<label>.+?)\s*$"
)


@dataclass(frozen=True)
class UserStats:
    user_id: int
    counts: dict[str, int]
    dates_by_label: dict[str, list[date]]

    def count(self, label: str) -> int:
        return self.counts.get(label, 0)

    def all_dates_after(self, label: str, cutoff: date) -> bool:
        return all(d > cutoff for d in self.dates_by_label.get(label, []))

    def all_dates_before(self, label: str, cutoff: date) -> bool:
        return all(d < cutoff for d in self.dates_by_label.get(label, []))


UserPred = Callable[[UserStats], bool]


@dataclass(frozen=True)
class OolongPairsTaskSpec:
    task_num: int
    question: str
    pred_a: UserPred
    pred_b: UserPred  # Same as pred_a for symmetric tasks (1-10), distinct for asymmetric (11-20)


def parse_oolong_date(raw: str) -> date:
    s = raw.strip()
    for fmt in ("%b %d, %Y", "%B %d, %Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Unrecognized OOLONG date format: {raw!r}")


def parse_labeled_trec_context(labeled_text: str) -> dict[int, UserStats]:
    """Parse `context_window_text_with_labels` into per-user label counts & dates."""
    counts_by_user: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    dates_by_user: dict[int, dict[str, list[date]]] = defaultdict(lambda: defaultdict(list))
    parsed_rows = 0
    for line in labeled_text.splitlines():
        m = _LABELED_LINE_RE.match(line.strip())
        if not m:
            continue
        parsed_rows += 1
        uid = int(m.group("user"))
        dt = parse_oolong_date(m.group("date"))
        label = m.group("label").strip().lower()
        if label not in VALID_LABELS:
            raise ValueError(f"Unexpected TREC coarse label {label!r} in line: {line!r}")
        counts_by_user[uid][label] += 1
        dates_by_user[uid][label].append(dt)
    if parsed_rows == 0:
        raise ValueError("Parsed 0 labeled instances from context_window_text_with_labels")
    return {
        uid: UserStats(
            user_id=uid,
            counts=dict(counts_by_user[uid]),
            dates_by_label={k: list(v) for k, v in dates_by_user[uid].items()},
        )
        for uid in sorted(counts_by_user)
    }


def solve_pairs(users: dict[int, UserStats], spec: OolongPairsTaskSpec) -> list[tuple[int, int]]:
    """Compute canonical sorted list of unique `(u1, u2)` pairs (`u1 < u2`) for `spec`."""
    set_a = {uid for uid, st in users.items() if spec.pred_a(st)}
    set_b = {uid for uid, st in users.items() if spec.pred_b(st)}
    pairs: set[tuple[int, int]] = set()
    for a in set_a:
        for b in set_b:
            if a == b:
                continue
            lo, hi = (a, b) if a < b else (b, a)
            pairs.add((lo, hi))
    return sorted(pairs)


def _q(body: str) -> str:
    return f"{body} {LABEL_INSTRUCTION}"


def _sym(task_num: int, body: str, pred: UserPred) -> OolongPairsTaskSpec:
    return OolongPairsTaskSpec(task_num=task_num, question=_q(body), pred_a=pred, pred_b=pred)


def _asym(task_num: int, body: str, pred_a: UserPred, pred_b: UserPred) -> OolongPairsTaskSpec:
    return OolongPairsTaskSpec(task_num=task_num, question=_q(body), pred_a=pred_a, pred_b=pred_b)


OOLONG_PAIRS_SPECS: list[OolongPairsTaskSpec] = [
    _sym(
        1,
        "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
        "where both users have at least one instance with a numeric value or location.",
        lambda u: u.count("numeric value") >= 1 or u.count("location") >= 1,
    ),
    _sym(
        2,
        "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
        "where both users have at least one instance with an entity or human being.",
        lambda u: u.count("entity") >= 1 or u.count("human being") >= 1,
    ),
    _sym(
        3,
        "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
        "where both users have at least one instance with a description and abstract concept or abbreviation.",
        lambda u: u.count("description and abstract concept") >= 1 or u.count("abbreviation") >= 1,
    ),
    _sym(
        4,
        "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
        "where both users have at least one instance with a human being or location, and all instances "
        "that are a human being for both users must be after January 6, 2023.",
        lambda u: (u.count("human being") >= 1 or u.count("location") >= 1)
        and u.all_dates_after("human being", date(2023, 1, 6)),
    ),
    _sym(
        5,
        "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
        "where both users have at least one instance with an entity or numeric value, and all instances "
        "that are an entity for both users must be before March 15, 2023.",
        lambda u: (u.count("entity") >= 1 or u.count("numeric value") >= 1)
        and u.all_dates_before("entity", date(2023, 3, 15)),
    ),
    _sym(
        6,
        "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
        "where both users have at least one instance with a location or abbreviation.",
        lambda u: u.count("location") >= 1 or u.count("abbreviation") >= 1,
    ),
    _sym(
        7,
        "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
        "where both users have at least one instance with a description and abstract concept or numeric value, "
        "and all instances that are a numeric value for both users must be after February 1, 2023.",
        lambda u: (u.count("description and abstract concept") >= 1 or u.count("numeric value") >= 1)
        and u.all_dates_after("numeric value", date(2023, 2, 1)),
    ),
    _sym(
        8,
        "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
        "where both users have at least one instance with a human being or description and abstract concept.",
        lambda u: u.count("human being") >= 1 or u.count("description and abstract concept") >= 1,
    ),
    _sym(
        9,
        "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
        "where both users have at least one instance with an entity or location, and all instances "
        "that are a location for both users must be after April 10, 2023.",
        lambda u: (u.count("entity") >= 1 or u.count("location") >= 1)
        and u.all_dates_after("location", date(2023, 4, 10)),
    ),
    _sym(
        10,
        "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
        "where both users have at least one instance with a numeric value or abbreviation, and all instances "
        "that are an abbreviation for both users must be before May 20, 2023.",
        lambda u: (u.count("numeric value") >= 1 or u.count("abbreviation") >= 1)
        and u.all_dates_before("abbreviation", date(2023, 5, 20)),
    ),
    _asym(
        11,
        "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
        "such that one user has at least one instance with entity and one with abbreviation, and "
        "the other user has exactly one instance with entity.",
        lambda u: u.count("entity") >= 1 and u.count("abbreviation") >= 1,
        lambda u: u.count("entity") == 1,
    ),
    _asym(
        12,
        "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
        "such that one user has at least two instances with numeric value, and the other user has "
        "at least one instance with location and at least one instance with human being.",
        lambda u: u.count("numeric value") >= 2,
        lambda u: u.count("location") >= 1 and u.count("human being") >= 1,
    ),
    _asym(
        13,
        "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
        "such that one user has exactly one instance with description and abstract concept, and "
        "the other user has at least one instance with abbreviation and at least one instance with entity.",
        lambda u: u.count("description and abstract concept") == 1,
        lambda u: u.count("abbreviation") >= 1 and u.count("entity") >= 1,
    ),
    _asym(
        14,
        "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
        "such that one user has at least one instance with human being and at least one instance with "
        "numeric value, and the other user has exactly two instances with location.",
        lambda u: u.count("human being") >= 1 and u.count("numeric value") >= 1,
        lambda u: u.count("location") == 2,
    ),
    _asym(
        15,
        "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
        "such that one user has at least one instance with entity, at least one instance with location, "
        "and at least one instance with abbreviation, and the other user has exactly one instance with numeric value.",
        lambda u: u.count("entity") >= 1 and u.count("location") >= 1 and u.count("abbreviation") >= 1,
        lambda u: u.count("numeric value") == 1,
    ),
    _asym(
        16,
        "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
        "such that one user has at least one instance with description and abstract concept and at least "
        "one instance with human being, and the other user has at least two instances with entity and "
        "exactly one instance with abbreviation.",
        lambda u: u.count("description and abstract concept") >= 1 and u.count("human being") >= 1,
        lambda u: u.count("entity") >= 2 and u.count("abbreviation") == 1,
    ),
    _asym(
        17,
        "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
        "such that one user has exactly one instance with numeric value, and the other user has "
        "at least one instance with location and at least one instance with description and abstract concept.",
        lambda u: u.count("numeric value") == 1,
        lambda u: u.count("location") >= 1 and u.count("description and abstract concept") >= 1,
    ),
    _asym(
        18,
        "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
        "such that one user has at least one instance with abbreviation and exactly one instance with "
        "human being, and the other user has at least one instance with entity and at least one instance with numeric value.",
        lambda u: u.count("abbreviation") >= 1 and u.count("human being") == 1,
        lambda u: u.count("entity") >= 1 and u.count("numeric value") >= 1,
    ),
    _asym(
        19,
        "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
        "such that one user has at least two instances with location and at least one instance with entity, "
        "and the other user has exactly one instance with description and abstract concept and exactly one "
        "instance with abbreviation.",
        lambda u: u.count("location") >= 2 and u.count("entity") >= 1,
        lambda u: u.count("description and abstract concept") == 1 and u.count("abbreviation") == 1,
    ),
    _asym(
        20,
        "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
        "such that one user has at least one instance with numeric value and at least one instance with "
        "human being, and the other user has at least one instance with location, at least one instance with "
        "entity, and exactly one instance with abbreviation.",
        lambda u: u.count("numeric value") >= 1 and u.count("human being") >= 1,
        lambda u: u.count("location") >= 1 and u.count("entity") >= 1 and u.count("abbreviation") == 1,
    ),
]
