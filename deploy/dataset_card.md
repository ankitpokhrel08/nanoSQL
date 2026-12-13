---
license: apache-2.0
language: [en]
task_categories: [text-generation]
tags: [text-to-sql, sql, sqlite]
pretty_name: nanoSQL data
configs:
  - config_name: shop
    data_files:
      - {split: train, path: shop/train.jsonl}
      - {split: validation, path: shop/val.jsonl}
      - {split: test_phrasing, path: shop/test_phrasing.jsonl}
      - {split: test_template, path: shop/test_template.jsonl}
---

# nanoSQL data

The data behind [nanoSQL](https://github.com/ankitpokhrel08/nanoSQL) and its final model,
[nanoSQL-Coder-1.5B-RL](https://huggingface.co/ankitpokhrel/nanoSQL-Coder-1.5B-RL).

| path | what |
|---|---|
| `shop/shop.db` | the toy SQLite shop database: customers, orders, order_items, products, employees, departments |
| `shop/train.jsonl` · `val.jsonl` | 31,498 / 1,010 question → SQL pairs on that database, generated from 41 templates with varied wording; every SQL runs |
| `shop/test_phrasing.jsonl` | 9,814 pairs: templates seen in training, wordings that are not |
| `shop/test_template.jsonl` | 1,531 pairs from 11 templates never seen in training |
| `human_test/questions.tsv` | 100 hand-written questions on the shop database (levels 1-4), each with a reference answer. Test only |
| `human_test/simple22.tsv` | 22 simple hand-written questions. Test only |
| `demos/` | the demo databases of the Space: coffee chain, library, online shop (made-up data) |

Each pair: `{"question", "sql", "level" (1 one table, 2 grouping, 3 one join, 4 several joins or nesting), "template",
"phrasing", "combo"}`.

The model was fine-tuned on **Spider** train (8,656 questions over 146 databases) plus an equal-sized random sample of
`shop/train.jsonl`, then trained with reinforcement learning on Spider train. Spider is not copied here: get it from
[xlangai/spider](https://huggingface.co/datasets/xlangai/spider) or [the Spider site](https://yale-lily.github.io/spider)
(Yu et al., 2018, CC BY-SA 4.0).
