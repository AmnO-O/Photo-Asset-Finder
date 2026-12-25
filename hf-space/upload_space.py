"""Upload the deployment files into the Hugging Face Space.

Fill hf-space/.env (HF_USERNAME and HF_TOKEN), create the Space in the Hugging
Face web UI with the Blank Gradio template and Space hardware = ZeroGPU (Free),
then run from the repo root:

    python hf-space/upload_space.py

Why the web UI first: creating a Gradio Space through the API on the CPU size
needs a PRO plan (HTTP 402). ZeroGPU is free, but the API has no option to pick
it, so the Space must be created in the UI.

The 1.7 GB checkpoint is read from the Python project and uploaded separately
as model/retriever.pt so this repository stays small and easy to inspect.
"""
import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError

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
    parser.add_argument("--zerogpu", action="store_true", help="Run the model under spaces.GPU (ZeroGPU quota applies); default is CPU")
    parser.add_argument("--skip-checkpoint", action="store_true", help="Do not re-upload retriever.pt to the model repo (only push the Space files, e.g. after rebuilding the gallery)")
    args = parser.parse_args()

    env = read_env(BASE / ".env")
    token = args.token or env.get("HF_TOKEN") or os.environ.get("HF_TOKEN")
    space_name = env.get("HF_SPACE_NAME", "photo-asset-finder")
    repo_id = args.repo_id or (f"{env.get('HF_USERNAME')}/{space_name}" if env.get("HF_USERNAME") else None)
    if not repo_id:
        raise SystemExit("Set HF_USERNAME in hf-space/.env (or pass --repo-id).")
    if not token:
        raise SystemExit("Set HF_TOKEN in hf-space/.env (write access token from https://huggingface.co/settings/tokens).")
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint}")

    api = HfApi(token=token)
    if not api.repo_exists(repo_id, repo_type="space"):
        try:
            api.create_repo(repo_id, repo_type="space", space_sdk="gradio", exist_ok=True)
        except HfHubHTTPError as exc:
            if getattr(exc.response, "status_code", None) == 402:
                owner, name = repo_id.split("/", 1)
                raise SystemExit(
                    "Hugging Face requires PRO to create a Gradio Space on CPU, but ZeroGPU is free.\n"
                    f"Create it in the web UI first: New Space -> Blank (Gradio) -> owner '{owner}', name '{name}' -> "
                    "Space hardware: ZeroGPU (Free) -> Create Space.\n"
                    "Then run this script again; it uploads the files into that Space."
                )
            raise

    # Free Spaces have a 1 GB repo limit. Keep the 1.7 GB checkpoint in a model repo.
    owner = repo_id.split("/", 1)[0]
    model_repo = env.get("HF_MODEL_REPO") or f"{owner}/{space_name}-model"
    api.create_repo(model_repo, repo_type="model", exist_ok=True)
    if args.skip_checkpoint:
        print(f"Skipping checkpoint upload; using existing {model_repo}/retriever.pt")
    else:
        print(f"Uploading {checkpoint} ({checkpoint.stat().st_size / 1e9:.2f} GB) to {model_repo} ...")
        api.upload_file(
            path_or_fileobj=str(checkpoint),
            path_in_repo="retriever.pt",
            repo_id=model_repo,
            repo_type="model",
        )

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
            "build_sketch.py",
            "eval_sketch.py",
        ],
    )
    api.add_space_variable(repo_id, key="USE_ZEROGPU", value="1" if args.zerogpu else "0")
    api.add_space_variable(repo_id, key="MODEL_REPO", value=model_repo)
    print(f"Set Space variables USE_ZEROGPU={'1' if args.zerogpu else '0'} and MODEL_REPO=" + model_repo)
    print(f"Done: https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
