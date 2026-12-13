"""Publish the final model, its data and the demo app to the Hugging Face Hub.

    python scripts/build_demos.py                 # demo databases first
    git clone --depth 1 https://github.com/ggml-org/llama.cpp /tmp/llama.cpp   # its converter (+ pip install sentencepiece)
    python scripts/publish_hf.py gguf             # merge the LoRA, convert to an 8-bit GGUF (local only)
    python scripts/publish_hf.py model dataset space
    python scripts/publish_hf.py space --dry-run  # stage into artifacts/hf/ only

gguf     (local)                              LoRA merged into the base, 8-bit GGUF for llama.cpp: 1.65 GB
model    ankitpokhrel/nanoSQL-Coder-1.5B-RL   the M7 LoRA adapter, its 8-bit merged GGUF (if built), deploy/model_card.md
dataset  ankitpokhrel/nanoSQL-data            shop database + pairs, hand-written tests, demo databases
space    ankitpokhrel/nanoSQL                 Docker Space running src/nanosql/app/web.py (NANOSQL_HOSTED=1)

Everything is staged under artifacts/hf/<what>/ first, so what goes up can be checked on disk.
"""

import argparse
import json
import shutil
from pathlib import Path

from nanosql.paths import ARTIFACTS, DATA_DIR, ROOT, RUNS_DIR

USER = "ankitpokhrel"
REPOS = {"model": (f"{USER}/nanoSQL-Coder-1.5B-RL", "model"),
         "dataset": (f"{USER}/nanoSQL-data", "dataset"),
         "space": (f"{USER}/nanoSQL", "space")}
ADAPTER = RUNS_DIR / "anyschema" / "coder15_rl" / "adapter"
DEMOS = ARTIFACTS / "demo"
DEPLOY = ROOT / "deploy"
STAGE = ARTIFACTS / "hf"
GGUF = STAGE / "nanoSQL-Coder-1.5B-RL-Q8_0.gguf"


def copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, dst)


def stage_model(out: Path):
    for f in ["adapter_model.safetensors", "adapter_config.json", "prompt.json"]:
        copy(ADAPTER / f, out / f)
    copy(DEPLOY / "model_card.md", out / "README.md")
    if GGUF.exists():  # built by `python scripts/publish_hf.py gguf`; the public demo runs this file
        copy(GGUF, out / GGUF.name)


def build_gguf(llama_cpp: Path):
    """Merge the LoRA into Qwen2.5-Coder-1.5B, save bf16, convert to Q8_0 with llama.cpp's converter."""
    import os
    import subprocess
    import sys

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = json.loads((ADAPTER / "adapter_config.json").read_text())["base_model_name_or_path"]
    merged = STAGE / "merged"
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
    model = PeftModel.from_pretrained(model, ADAPTER).merge_and_unload().to(torch.bfloat16)
    model.save_pretrained(merged, safe_serialization=True)
    AutoTokenizer.from_pretrained(base).save_pretrained(merged)
    env = {**os.environ, "PYTHONPATH": str(llama_cpp / "gguf-py")}
    subprocess.run([sys.executable, str(llama_cpp / "convert_hf_to_gguf.py"), str(merged), "--outtype", "q8_0",
                    "--outfile", str(GGUF)], env=env, check=True)
    shutil.rmtree(merged)
    print(f"gguf: {GGUF.stat().st_size / 1e9:.2f} GB in {GGUF}")


def stage_dataset(out: Path):
    copy(DEPLOY / "dataset_card.md", out / "README.md")
    copy(DATA_DIR / "shop.db", out / "shop" / "shop.db")
    for split in ["train", "val", "test_phrasing", "test_template"]:
        copy(DATA_DIR / "nl2sql" / f"{split}.jsonl", out / "shop" / f"{split}.jsonl")
    for f in ["questions.tsv", "simple22.tsv"]:
        copy(ROOT / "data" / "human_test" / f, out / "human_test" / f)
    for db in sorted(DEMOS.glob("*.sqlite")):
        copy(db, out / "demos" / db.name)


def stage_space(out: Path):
    shutil.copytree(DEPLOY / "space", out, dirs_exist_ok=True)
    shutil.copytree(ROOT / "src" / "nanosql", out / "src" / "nanosql", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__"))
    for db in sorted(DEMOS.glob("*.sqlite")):
        copy(db, out / "demos" / db.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="+", choices=["gguf", *REPOS])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--llama-cpp", type=Path, default=Path("/tmp/llama.cpp"), help="gguf: a llama.cpp checkout")
    args = ap.parse_args()
    if "gguf" in args.what:
        build_gguf(args.llama_cpp)
    for what in [w for w in args.what if w != "gguf"]:
        out = STAGE / what
        shutil.rmtree(out, ignore_errors=True)
        {"model": stage_model, "dataset": stage_dataset, "space": stage_space}[what](out)
        files = sorted(p for p in out.rglob("*") if p.is_file())
        print(f"{what}: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.1f} MB in {out}")
        if args.dry_run:
            continue
        from huggingface_hub import HfApi

        api = HfApi()
        repo, kind = REPOS[what]
        api.create_repo(repo, repo_type=kind, exist_ok=True, **({"space_sdk": "docker"} if kind == "space" else {}))
        api.upload_folder(repo_id=repo, repo_type=kind, folder_path=out, commit_message=f"nanoSQL {what}")
        print(f"  -> https://huggingface.co/{'' if kind == 'model' else kind + 's/'}{repo}")


if __name__ == "__main__":
    main()
