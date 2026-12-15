"""Create the Hugging Face Space and upload the deployment files.

Fill hf-space/.env (HF_USERNAME and HF_TOKEN), then run from the repo root:

    python hf-space/upload_space.py

The 1.7 GB checkpoint is read from the Python project and uploaded separately
as model/retriever.pt so this repository stays small and easy to inspect.
"""
import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

BASE = Path(__file__).resolve().parent
# Same portable default as build_index.py; override with CR_PROJECT_DIR.
DEFAULT_PROJECT = Path(os.environ.get("CR_PROJECT_DIR") or Path.home() / "Documents" / "APCS" / "Information Retrieval" / "project")
DEFAULT_CHECKPOINT = DEFAULT_PROJECT / "kaggle_results" / "project" / "artifacts" / "retriever.pt"


def read_env(path: Path) -> dict:
    values = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default=None, help="Default: <HF_USERNAME>/<HF_SPACE_NAME> from .env")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--token", default=None)
    args = parser.parse_args()

    env = read_env(BASE / ".env")
    token = args.token or env.get("HF_TOKEN") or os.environ.get("HF_TOKEN")
    repo_id = args.repo_id or (
        f"{env.get('HF_USERNAME')}/{env.get('HF_SPACE_NAME', 'photo-asset-finder')}"
        if env.get("HF_USERNAME")
        else None
    )
    if not repo_id:
        raise SystemExit("Set HF_USERNAME in hf-space/.env (or pass --repo-id).")
    if not token:
        raise SystemExit("Set HF_TOKEN in hf-space/.env (write access token from https://huggingface.co/settings/tokens).")
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint}")

    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="space", space_sdk="gradio", exist_ok=True)
    api.upload_folder(
        folder_path=str(BASE),
        repo_id=repo_id,
        repo_type="space",
        ignore_patterns=[
            "model/*",
            ".env",
            ".gitignore",
            "__pycache__",
            "*.pyc",
            ".venv",
            "upload_space.py",
            "build_index.py",
        ],
    )
    print(f"Uploading {checkpoint} ({checkpoint.stat().st_size / 1e9:.2f} GB) to model/retriever.pt ...")
    api.upload_file(
        path_or_fileobj=str(checkpoint),
        path_in_repo="model/retriever.pt",
        repo_id=repo_id,
        repo_type="space",
    )
    print(f"Done: https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
