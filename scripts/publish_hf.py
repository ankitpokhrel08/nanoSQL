"""Publish the final model, its data and the demo app to the Hugging Face Hub.

    python scripts/build_demos.py                 # demo databases first
    python scripts/publish_hf.py model dataset space
    python scripts/publish_hf.py space --dry-run  # stage into artifacts/hf/ only

model    ankitpokhrel/nanoSQL-Coder-1.5B-RL   the M7 LoRA adapter + deploy/model_card.md
dataset  ankitpokhrel/nanoSQL-data            shop database + pairs, hand-written tests, demo databases
space    ankitpokhrel/nanoSQL                 Docker Space running src/nanosql/app/web.py (NANOSQL_HOSTED=1)

Everything is staged under artifacts/hf/<what>/ first, so what goes up can be checked on disk.
"""

import argparse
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


def copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, dst)


def stage_model(out: Path):
    for f in ["adapter_model.safetensors", "adapter_config.json", "prompt.json"]:
        copy(ADAPTER / f, out / f)
    copy(DEPLOY / "model_card.md", out / "README.md")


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
    ap.add_argument("what", nargs="+", choices=list(REPOS))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    for what in args.what:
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
