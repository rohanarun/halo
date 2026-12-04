"""Publish trained multi-task checkpoint to private HF repo rohanarun/Super-Vision (and optional README)."""
import os
from pathlib import Path
import modal

app = modal.App("halo-super-vision-publish")
volume = modal.Volume.from_name("halo-gemma4-seg")
image = modal.Image.debian_slim().pip_install("huggingface_hub")
CKPT = "/mnt/halo/checkpoints/gemma4-e4b-multitask-vision-sft-fc80131b/checkpoint-954"
REPO = "rohanarun/Super-Vision"


@app.function(image=image, volumes={"/mnt/halo": volume}, secrets=[modal.Secret.from_name("huggingface-secret")], timeout=3600)
def publish(readme_text: str = ""):
    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    api = HfApi(token=token)
    api.create_repo(REPO, repo_type="model", private=True, exist_ok=True)
    print(sorted(p.name for p in Path(CKPT).iterdir()))
    api.upload_folder(folder_path=CKPT, repo_id=REPO, repo_type="model",
                      commit_message="Upload Super-Vision 8-task checkpoint", ignore_patterns=["README.md"])
    if readme_text:
        api.upload_file(path_or_fileobj=readme_text.encode(), path_in_repo="README.md", repo_id=REPO, repo_type="model",
                        commit_message="Add model card")
    print("published", REPO)


@app.local_entrypoint()
def main(readme: str = ""):
    publish.remote(Path(readme).read_text() if readme else "")
