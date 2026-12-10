# M3: first question → SQL

**Result: the model answers questions phrased like its training templates almost perfectly (97–98%) and turns
"give me top 10 rows of highest salary" into the right SQL. On 176 questions written by hand it gets 9%. It learned
which sentence pattern maps to which SQL template, not what the words mean.**

Tag `m3`. Model: nanoLLaMA from [M2](../m2-nanollama/), 11M params, trained on (schema, question, SQL) examples with
the loss on the SQL only.

```
> give me top 10 rows of highest salary
SQL: SELECT * FROM employees ORDER BY salary DESC LIMIT 10
  id  | name            | department_id | city      | salary   | hire_date
  54  | Prakash Magar   | 6             | Kathmandu | 299500.0 | 2025-06-14
  ...                                                         (10 rows)
```

## What was built

| piece | file |
|---|---|
| `departments` and `employees` tables; the 4 shop tables are unchanged (fingerprint test) | [`data/shop_db.py`](../../src/nanosql/data/shop_db.py) |
| 41 SQL templates × 3–5 English phrasings, synonyms, real values, 10% noise, 3 generated splits | [`data/nl2sql.py`](../../src/nanosql/data/nl2sql.py) |
| tokenizer v2: BPE on SQL + questions, vocab 4096, `<\|schema\|>` `<\|question\|>` `<\|sql\|>` | [`tokenizer/bpe.py`](../../src/nanosql/tokenizer/bpe.py) |
| whole-example batches, loss masked to the SQL (`-100` on schema, question and padding) | [`training/examples.py`](../../src/nanosql/training/examples.py) |
| execution accuracy (order-aware, ties allowed), exact match, valid SQL, by level | [`evaluation/nl2sql_eval.py`](../../src/nanosql/evaluation/nl2sql_eval.py) |
| demo: question in, SQL and rows out | [`scripts/ask.py`](../../scripts/ask.py) |
| 200 hand-written questions (176 with gold SQL) | [`data/human_test/questions.tsv`](../../data/human_test/questions.tsv) |

**Prompt format:** the full schema, one line per table and read from the database, then the question, then the SQL.

```
<|schema|>customers(id, name, city, signup_date) ... employees(id, name, department_id, city, salary, hire_date)
<|question|>give me top 10 rows of highest salary<|sql|>SELECT * FROM employees ORDER BY salary DESC LIMIT 10<|endoftext|>
```

**Keeping the human test honest:** Ankit wrote his questions without seeing any generated ones. I committed the
templates (`2d9aab3`) *before* opening his file and drafted the gold SQL afterwards. 24 of the 200 questions have
no gold SQL: they are subjective, use relative dates ("this month") or have a tie at the top. Each has its reason
in the file.

## Data

| split | pairs | what it tests |
|---|---|---|
| train | 31,498 | |
| val | 1,010 | random held-out pairs |
| test-phrasing | 9,814 | each template's last phrasing, never trained on: **new wording** |
| test-template | 1,531 | held-out (template, table/column/aggregate) combinations: **new query shape** |
| test-human | 176 | Ankit's own questions: **real English** |

- **Only 43k unique questions.** The first build produced 160k pairs, but that was inflated: it deduplicated
  *after* adding noise. Templates with few distinct questions then filled their quota with typo variants, and the
  noise rate came out about 3× too high. Deduplicating on the clean question fixed it and showed that the 41
  templates only produce about 43k unique questions. Adding templates after reading the human questions would have
  contaminated that test, so the data stays small.
- **Tokenizer v2:** questions take 6.7 tokens on average (20.4 with the SQL-only tokenizer). Examples are at most
  168 tokens, so `block_size` is 256 instead of the planned 512.

## Results

Execution accuracy, with a sample of 1000 per generated split. The first two arms are E1, the "no masking" arms
are E2, and the 25M arms are E3.

![results](results.png)

| arm | seeds | val | test-phrasing | test-template | **test-human** |
|---|---|---|---|---|---|
| from scratch | 2 | 97.9 | 34.6 | 57.7 (51–64) | 7.1 (6.8, 7.4) |
| **SQL pretrain → fine-tune** | 2 | 97.7 | 35.1 | 61.0 (60–62) | **9.4** (9.1, 9.7) |
| scratch, no masking | 2 | 97.7 | 31.6 | 66.6 (63–70) | 7.4 |
| fine-tune, no masking | 2 | 97.0 | 38.9 | 55.6 (51–61) | 9.1 |
| scratch, 25M | 1 | 97.8 | 35.2 | 58.3 | 8.0 |
| fine-tune, 25M | 1 | 97.3 | 38.6 | 69.2 | 8.0 |

By level (SQL pretrain → fine-tune):

| level | test-phrasing | test-template | test-human |
|---|---|---|---|
| L1 single table | 16% | 58% | 29% |
| L2 aggregates | 77% | 52% | 17% |
| L3 joins | 66% | 94% | 8% |
| L4 multi-join / subquery | 51% | 100% | 3% |

- **E1: SQL pretraining helps a little on human questions.** It scores 9.4% vs 7.1%, about 4 more questions,
  ahead in both seeds. On the template splits, the gap is smaller than the spread between seeds (test-template
  ranges 51–64% for the *same* recipe).
- **E2: loss masking made no measurable difference** to accuracy. The "trains faster" half of the prediction
  wasn't measured: val loss means something different with and without masking, so it can't be compared.
- **E3: 25M params didn't help on human questions** (8.0% vs 9.4% for the 11M model). Size can't supply English
  the data doesn't contain.

## Why test-human is so low

1. **It learned sentence patterns, not meaning.** Unseen wording is the clearest proof. "PAY OVER 44K: WHICH
   WORKERS?" became `SELECT MIN(salary) … WHERE city = 'Lalitpur'`: in training, the only colon sentences belonged
   to the aggregate template. Level 1 is the worst there (16%) because its phrasings differ the most in form.
2. **Words it never saw.** "cheapest", "registered", "salaries" and "expense" never occur in the templates. So
   "Find the 5 cheapest products" produced the never-ordered-products query.
3. **The human questions are much harder.** 74% are L3–4 and use constructs no template teaches: window functions
   (10), CTEs (10), percentages (13), month or year grouping (16), "every" (relational division). L4 human is 3%.
4. **Copying values breaks on unfamiliar phrasings.** `price > 1000` came out as `> 1500`, and a lower-case
   "laxmi upreti" came out as another person, "Rabin Gurung".
5. **No English pretraining.** Everything the model knows about English comes from about 43k questions built from
   a few hundred distinct words.

**What it gets right** (14/176 for the 25M fine-tune) are the questions that look like a template: "top 10
employees with the highest salary", "average salary of employees in each city", "customers who have never placed
an order", "total revenue by product category".

## Examples

| question | generated SQL | |
|---|---|---|
| give me top 10 rows of highest salary | `SELECT * FROM employees ORDER BY salary DESC LIMIT 10` | ✓ |
| how many employees work in each department? | `SELECT d.name, COUNT(*) FROM employees e JOIN departments d ON … GROUP BY d.name` | ✓ |
| Count how many employees work in each department. *(human)* | same as above | ✓ |
| How many employees work in the IT department? *(human)* | `SELECT e.name FROM … WHERE d.name = 'IT'` (lists them instead of counting) | ✗ |
| which customers never ordered anything? | customers who bought `electronics` | ✗ |
| average salary in IT | `SELECT AVG(salary) FROM employees WHERE city = 'IT'` (treats the department as a city) | ✗ |
| Info on client Shreya Pokhrel *(unseen wording)* | her orders instead of her row | ✗ |

## Predictions vs results

| prediction | result |
|---|---|
| val and test-phrasing > 90% | ✓ val 97–98% · ✗ **test-phrasing 32–39%** |
| test-template 50–80%, worst on L3–4 | ✓ 56–69% · ✗ worst on **L1** (58%); L3–4 are 94–100% |
| test-human 30–60% | ✗ **7–9%** |
| E1: pretraining helps most on test-template and L3–4 | ~ only clearly on test-human (+2.3 points); template gap within noise |
| E2: same accuracy, masking trains faster | ✓ same accuracy · not measured |
| E3: bigger helps a little on test-human | ✗ no gain |

## Spot check: 22 simple questions (after the main eval)

Asked after the results were in: everyday questions like "how many cities are there?". Not part of the scored test
sets, and not used for any change.

| model | correct |
|---|---|
| SQL pretrain → fine-tune, 11M | 12/22 (55%) |
| SQL pretrain → fine-tune, 25M | 14/22 (64%) |

- **Works when a template exists:** how many employees, customers, products or orders; customers in Kathmandu;
  average, highest and total salary; customers per city; the city with the most customers; cancelled orders;
  names of employees in IT.
- **Fails when none does:**

| question | what's missing |
|---|---|
| how many cities are there? | no `COUNT(DISTINCT …)` template → `COUNT(*) FROM departments` |
| what percentage of customers live in Kathmandu? | no percentage template |
| list all departments / show all products | no plain `SELECT * FROM t`: the model always adds a WHERE |
| cheapest / most expensive product | "cheapest" and "expensive" never appear in the templates |
| list the product categories | the `DISTINCT` template only has "list the different category values of …" wordings |
| budget of the finance department | no "one column of a named row" template |

The model forces every question into its nearest template. Adding templates would fix these, but it would
also make test-human non-blind. Instead, Phase 3 tests whether English pretraining fixes them with the M3 data
left frozen.

## Reproduce

```bash
python scripts/build_data.py && python scripts/build_nl2sql.py
python scripts/train_tokenizer.py --input data/sql_corpus/train.txt data/nl2sql/bpe_text.txt \
  --vocab-size 4096 --name nl2sql_4096 --specials nl2sql
python scripts/ablate.py --suite nl2sql pretrain E1 E2 E3        # ~2 T4-hours; evaluates val + 2 test splits
python scripts/eval_nl2sql.py <run>/checkpoints/best.pt --splits test_human
python scripts/plot_nl2sql.py
python scripts/ask.py --ckpt artifacts/runs/nl2sql/E1/finetune/s1337/checkpoints/best.pt
```
