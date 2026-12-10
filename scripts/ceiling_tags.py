"""M3.5 Step A: ceiling analysis of test-human. Tags every scored question with what it would take to answer it.

    python scripts/ceiling_tags.py      # -> reports/m3.5-diagnostics/ceiling.csv + ceiling_summary.json

Tags (hand-assigned below by Claude; Ankit reviews and corrects the CSV):
    wording          an M3 template produces exactly the gold SQL's shape (and columns): only the phrasing is new.
                     `pattern` names that template.
    missing_pattern  the gold SQL needs a shape no template teaches; `pattern` names it.
    ambiguous        the gold SQL rests on a convention the question doesn't fix (which denominator, ties at the
                     top...), so a different reasonable answer would also be right.
The ceiling = share of `wording`: the best a model could do if it understood English perfectly but only knew the
M3 SQL patterns. m3_correct = whether the best M3 model (SQL pretrain -> fine-tune, seed 1337) got it right.
"""

import csv
import json
from collections import Counter

from nanosql.data.human_test import load_human
from nanosql.paths import ROOT, RUNS_DIR

OUT = ROOT / "reports" / "m3.5-diagnostics"
BEST_M3 = RUNS_DIR / "nl2sql" / "E1" / "finetune" / "s1337" / "eval" / "nl2sql.json"


def W(template):
    return ("wording", template)


def M(pattern):
    return ("missing_pattern", pattern)


def AMB(reason):
    return ("ambiguous", reason)


# missing-pattern names (kept to a small vocabulary so they can be counted)
JOIN_PROJ = "join projection, no filter/aggregate"
GROUP_JOIN = "GROUP BY over a join (key not in templates)"
ARGMAX_JOIN = "ORDER BY aggregate LIMIT 1 over a join"
TOPN_GROUP = "top-n groups (ORDER BY aggregate LIMIT n)"
HAVING_JOIN = "HAVING on an aggregate over a join"
DATE_GROUP = "group by month/year/quarter (strftime)"
DATE_CMP = "date comparison (>, <, arithmetic)"
WINDOW = "window function (OVER)"
PERCENT = "percentage / share of total"
RATIO = "ratio or arithmetic on aggregates"
NTH = "n-th highest (OFFSET / MAX below MAX)"
DIVISION = "relational division ('every')"
UNIVERSAL = "universal condition ('only' / 'every row')"
AGG_OF_AGG = "aggregate of an aggregate (CTE / subquery)"
COLS = "different column list from the template"
JOIN_AGG = "aggregate over a join, no grouping"
CNT_SUB = "COUNT over a grouped subquery / anti-join"
SUBQ_CMP = "comparison with a subquery over a join"
SELF = "self-join / same-table EXISTS"
MULTI_FILTER = "filter + ORDER BY/LIMIT, or join filter not in templates"
PER_GROUP_MAX = "per-group max (correlated subquery)"
COUNT_DISTINCT = "COUNT(DISTINCT ...)"
TWO_AGG = "two aggregates in one SELECT"
RATE = "rate per group (AVG of a condition)"
ANTI_OTHER = "anti-join on other tables"
COL_CMP = "column-to-column comparison"
TIES = "ties at the extreme (= MAX/MIN subquery)"

# Tags for the v2 human test set (H1..H100, Ankit 2026-12-10; the 200-question v1 set and its tags are in git at m3).
PLAIN = "plain projection / SELECT * FROM t, no filter"
TWO_COND = "two conditions in one WHERE"
IN_LIST = "IN (...) / != filter"
LIKE_PREFIX = "LIKE on a letter prefix"
ORDER_ALL = "ORDER BY without LIMIT (full sorted list)"
MIN_ROW = "row with the minimum (= MIN subquery)"

TAGS = {
    # ---- 1-30 single table
    "H1": W("filter_cat"), "H2": W("names_cat"), "H3": W("num_gt"), "H4": W("filter_cat"), "H5": M(PLAIN),
    "H6": W("filter_cat"), "H7": W("num_gt"), "H8": W("num_lt"), "H9": W("year"), "H10": W("filter_cat"),
    "H11": M(PLAIN), "H12": M(DATE_CMP), "H13": M(IN_LIST), "H14": M(IN_LIST), "H15": W("num_between"),
    "H16": M("month filter (strftime '%m')"), "H17": W("filter_cat"), "H18": M(LIKE_PREFIX), "H19": W("distinct"),
    "H20": W("distinct"), "H21": M(LIKE_PREFIX), "H22": M("numeric filter on order_items"), "H23": W("filter_cat"),
    "H24": M(TWO_COND), "H25": M(TWO_COND), "H26": M(IN_LIST), "H27": M(IN_LIST), "H28": M(PLAIN), "H29": M(PLAIN),
    "H30": M(DATE_CMP),
    # ---- 31-60 counting, sorting, grouping
    "H31": W("topn_high"), "H32": W("count"), "H33": W("agg"), "H34": W("count_cat"), "H35": W("max_row"),
    "H36": W("topn_low"), "H37": W("group_count"), "H38": W("group_agg"), "H39": W("group_count"), "H40": W("agg"),
    "H41": W("group_most"), "H42": W("recent"), "H43": M(MIN_ROW), "H44": M(ORDER_ALL), "H45": W("agg"),
    "H46": W("having"), "H47": M("HAVING with >= (templates only use >)"), "H48": W("group_count"),
    "H49": M("GROUP BY + ORDER BY aggregate"), "H50": M(DATE_GROUP), "H51": M(DATE_GROUP), "H52": W("max_row"),
    "H53": W("agg"), "H54": M(ORDER_ALL), "H55": M(COUNT_DISTINCT), "H56": M(TWO_AGG), "H57": W("agg"),
    "H58": W("recent"), "H59": M(DATE_GROUP), "H60": M("HAVING on AVG"),
    # ---- 61-80 two tables
    "H61": M(JOIN_PROJ), "H62": M(JOIN_PROJ), "H63": W("dept_staff"), "H64": M(MULTI_FILTER), "H65": M(GROUP_JOIN),
    "H66": W("dept_count"), "H67": W("dept_agg"), "H68": M(MULTI_FILTER), "H69": M(GROUP_JOIN), "H70": W("cust_status"),
    "H71": M("GROUP BY over a join + ORDER BY aggregate"), "H72": M(ARGMAX_JOIN), "H73": M(TWO_COND),
    "H74": M(JOIN_PROJ), "H75": W("orders_per_city"), "H76": M(TOPN_GROUP), "H77": W("dept_city_staff"),
    "H78": M(JOIN_PROJ), "H79": M(MULTI_FILTER), "H80": M(ARGMAX_JOIN),
    # ---- 81-100 subqueries, multi-joins
    "H81": W("above_avg"), "H82": W("above_avg"), "H83": W("no_orders"), "H84": W("never_sold"), "H85": M(GROUP_JOIN),
    "H86": W("top_spenders"), "H87": M(JOIN_AGG), "H88": W("revenue_cat"), "H89": M(ARGMAX_JOIN),
    "H90": W("above_dept_avg"), "H91": M(PER_GROUP_MAX), "H92": M(MULTI_FILTER),
    "H93": M("HAVING COUNT(DISTINCT) on one table"), "H94": AMB("monthly salary vs yearly budget: which period?"),
    "H95": M(PER_GROUP_MAX), "H96": M(CNT_SUB), "H97": M(AGG_OF_AGG), "H98": M(COL_CMP),
    "H99": M("IN subquery across tables"), "H100": W("top_spenders"),
}


def main():
    rows = load_human()
    missing = {r["id"] for r in rows} - set(TAGS)
    extra = set(TAGS) - {r["id"] for r in rows}
    assert not missing and not extra, f"untagged {sorted(missing)} / unknown {sorted(extra)}"
    correct = set(json.loads(BEST_M3.read_text())["test_human"].get("correct_ids", []))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "ceiling.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question_id", "question", "tag", "pattern", "m3_correct", "gold_sql"])
        for r in rows:
            tag, pattern = TAGS[r["id"]]
            w.writerow([r["id"], r["question"], tag, pattern, int(r["id"] in correct), r["sql"]])

    n = len(rows)
    by_tag = Counter(TAGS[r["id"]][0] for r in rows)
    acc = {t: sum(r["id"] in correct for r in rows if TAGS[r["id"]][0] == t) for t in by_tag}
    top = Counter(TAGS[r["id"]][1] for r in rows if TAGS[r["id"]][0] == "missing_pattern").most_common()
    summary = {"n": n, "counts": dict(by_tag), "m3_correct": acc,
               "m3_acc_within_tag": {t: acc[t] / by_tag[t] for t in by_tag},
               "ceiling_wording_share": by_tag["wording"] / n, "missing_patterns": top}
    (OUT / "ceiling_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "missing_patterns"}, indent=2))
    print("missing patterns:")
    for p, c in top:
        print(f"  {c:3d}  {p}")


if __name__ == "__main__":
    main()
