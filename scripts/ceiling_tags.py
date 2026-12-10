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

TAGS = {
    # ---- set A: SQL exercises
    "A1": W("topn_high"), "A2": M("COUNT over a join filter"), "A3": W("filter_cat"), "A4": M(COLS),
    "A5": M("plain projection, no filter"), "A6": W("topn_low"), "A7": W("filter_cat"), "A8": W("count"),
    "A9": M(DATE_CMP), "A10": W("distinct"), "A11": W("agg"), "A12": M(TWO_AGG), "A13": W("group_count"),
    "A14": W("agg"), "A15": W("dept_count"), "A16": W("group_agg"), "A17": W("group_count"), "A18": M(PER_GROUP_MAX),
    "A19": W("group_agg"), "A20": M(COLS), "A21": M(JOIN_PROJ), "A22": AMB("LEFT JOIN (keep customers without orders) or JOIN"),
    "A23": M(JOIN_PROJ), "A24": M(JOIN_PROJ), "A25": W("dept_city_staff"), "A26": W("dept_count"),
    "A27": M("join, no filter (semi-join)"), "A28": W("no_orders"), "A29": W("never_sold"), "A30": M(JOIN_PROJ),
    "A31": W("above_avg"), "A32": W("max_row"), "A33": W("above_avg"), "A34": M(HAVING_JOIN),
    "A35": M("HAVING compared with a subquery"), "A36": M(NTH), "A37": M(SELF), "A38": M(PER_GROUP_MAX),
    "A39": M(DATE_CMP), "A40": M(DATE_CMP), "A41": M(GROUP_JOIN), "A42": M(GROUP_JOIN), "A43": M(GROUP_JOIN),
    "A44": W("revenue_cat"), "A45": M(GROUP_JOIN), "A46": M(HAVING_JOIN), "A47": M(ARGMAX_JOIN), "A48": W("dept_agg"),
    "A49": M(COLS), "A50": M(ARGMAX_JOIN), "A51": M(TOPN_GROUP), "A52": M(TOPN_GROUP), "A53": M(TOPN_GROUP),
    "A54": W("recent"), "A55": W("recent"), "A56": M(MULTI_FILTER), "A57": M(TOPN_GROUP), "A58": M(WINDOW),
    "A59": M(ARGMAX_JOIN), "A60": M(TOPN_GROUP), "A61": W("cust_status"), "A62": M(COL_CMP), "A63": M(HAVING_JOIN),
    "A64": M("HAVING COUNT(DISTINCT) (set logic)"), "A65": W("above_dept_avg"), "A66": M(UNIVERSAL),
    "A67": M(DATE_GROUP), "A68": M(MULTI_FILTER), "A69": AMB("share department AND city with another employee?"),
    "A70": M(ANTI_OTHER), "A71": M(DATE_GROUP), "A72": M(DATE_GROUP), "A73": M(DATE_GROUP), "A74": M(DATE_GROUP),
    "A75": M(DATE_GROUP), "A76": M(DATE_GROUP), "A77": M(GROUP_JOIN), "A78": M(GROUP_JOIN), "A79": M(GROUP_JOIN),
    "A80": AMB("denominator: all customers or only those who ordered"), "A81": AMB("same denominator choice as A80"),
    "A82": M(NTH), "A83": M(SUBQ_CMP), "A84": M(DIVISION), "A85": M(DIVISION), "A86": M(NTH), "A87": M(SUBQ_CMP),
    "A88": M(UNIVERSAL), "A89": M(AGG_OF_AGG), "A90": M("correlated subquery on another key"), "A91": M(PERCENT),
    "A92": M(PERCENT), "A93": M(WINDOW), "A94": M(WINDOW), "A95": M(WINDOW), "A96": M(WINDOW), "A97": M(GROUP_JOIN),
    "A98": M(WINDOW), "A99": M(WINDOW), "A100": M(PERCENT),
    # ---- set B: business questions (only the 76 with gold SQL)
    "B1": M(JOIN_AGG), "B2": W("count"), "B3": M(AGG_OF_AGG), "B4": M(COUNT_DISTINCT), "B5": M(PERCENT),
    "B6": M(JOIN_AGG), "B7": M(JOIN_AGG), "B8": M(JOIN_AGG), "B9": M(ARGMAX_JOIN), "B10": M(ARGMAX_JOIN),
    "B11": M(TOPN_GROUP), "B12": M(TOPN_GROUP), "B13": AMB("'which products' with no count: Claude's 'all tied at the minimum' convention"),
    "B14": W("never_sold"), "B15": AMB("'average selling price': AVG(price) or weighted by quantity sold"),
    "B17": M(PERCENT), "B18": M(WINDOW), "B19": M(ARGMAX_JOIN), "B21": AMB("'which customers' with no count: ties-at-max convention"),
    "B22": W("top_spenders"), "B23": M(CNT_SUB), "B24": M(CNT_SUB), "B25": M(CNT_SUB), "B26": M(PERCENT),
    "B28": M(AGG_OF_AGG), "B29": M("argmax over a subquery filter"), "B30": AMB("denominator: all customers or buyers"),
    "B31": M(DATE_GROUP), "B32": M(DATE_GROUP), "B33": M(DATE_GROUP), "B37": M(WINDOW), "B38": M(DATE_GROUP),
    "B40": M(RATIO), "B41": AMB("'which cities' with no count: ties-at-max convention"),
    "B43": AMB("'which cities' with no count: ties-at-min convention"), "B44": M(AGG_OF_AGG), "B45": M(WINDOW),
    "B46": M(RATE), "B47": M(RATE), "B48": W("group_count"), "B51": M(PERCENT), "B52": M(PERCENT), "B53": M(DATE_GROUP),
    "B54": AMB("ties-at-max convention"), "B55": AMB("ties-at-max convention"), "B56": M(GROUP_JOIN),
    "B57": W("cust_status"), "B58": M(RATIO), "B61": M(ARGMAX_JOIN), "B62": W("agg"), "B63": M(PERCENT),
    "B64": M(ARGMAX_JOIN), "B65": M(ARGMAX_JOIN), "B66": M(ARGMAX_JOIN), "B68": AMB("ties-at-max convention"),
    "B70": M(RATIO), "B71": M(COLS), "B72": M(TIES), "B73": M(PERCENT), "B74": M(HAVING_JOIN), "B75": M(RATIO),
    "B77": M(RATIO), "B78": W("agg"), "B79": M(ANTI_OTHER), "B80": M(RATIO), "B81": AMB("ties-at-max convention"),
    "B82": M(PERCENT), "B83": M(PERCENT), "B88": M(AGG_OF_AGG), "B89": M(RATIO),
    "B90": AMB("ties-at-max convention"), "B91": M(JOIN_AGG), "B93": M(RATIO),
    "B95": AMB("trick question: 'every customer spends the average' = total revenue"),
    "B98": M(RATIO), "B99": AMB("'relative to total revenue' divides by a constant: same order as total salary"),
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
