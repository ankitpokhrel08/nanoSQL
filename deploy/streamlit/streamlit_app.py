"""Streamlit Community Cloud entry point for the public nanoSQL demo.

Deploy from share.streamlit.io: repository ankitpokhrel08/nanoSQL, branch main, main file
deploy/streamlit/streamlit_app.py (requirements.txt next to it is picked up). Python 3.11 or 3.12.

It runs the normal app (src/nanosql/app/web.py) in hosted mode with the 8-bit merged model from the Hugging Face Hub,
which fits the free tier's 2.7 GB of memory without torch.
"""

import os
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

os.environ.setdefault("NANOSQL_HOSTED", "1")
os.environ.setdefault("NANOSQL_DEMOS", str(HERE / "demos"))
os.environ.setdefault("NANOSQL_ADAPTER", "ankitpokhrel/nanoSQL-Coder-1.5B-RL/nanoSQL-Coder-1.5B-RL-Q8_0.gguf")
os.environ.setdefault("NANOSQL_ARTIFACTS", "/tmp/nanosql")
os.environ.setdefault("NANOSQL_THREADS", "2")  # the free tier's 2 cores; the host may report many more

runpy.run_path(str(ROOT / "src" / "nanosql" / "app" / "web.py"), run_name="__main__")
