"""M1 recipe on the bursty corpus: 30% of documents are 3-5 related queries (same city or same table).
Question: does in-context copying emerge from data structure alone? (Chan et al. 2022)
Run: python scripts/build_bursty.py && python scripts/train.py configs/pretrain/bursty_sql.py
"""

train_path = "data/sql_corpus_bursty/train.txt"
val_path = "data/sql_corpus_bursty/val.txt"
doc_format = "docs"  # documents separated by a blank line; queries inside a document by "\n"

max_steps = 1500
checkpoint_steps = (500,)
