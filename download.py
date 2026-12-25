"""Download only the four files for silent T2V and I2V, after reviewing upstream terms."""
import argparse
from pathlib import Path

from run import FILES, HERE, digest

REVISION = "7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, default=HERE / "models")
    p.add_argument("--download", action="store_true", help="Download about 41.43 GB")
    args = p.parse_args()
    if not args.download:
        p.print_help()
        print("Review https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE")
        return
    from huggingface_hub import hf_hub_download
    for item in FILES.values():
        dest = args.models / item["path"]
        if not dest.exists():
            hf_hub_download(repo_id="Comfy-Org/MiniMax-H3", filename=item["path"],
                            revision=REVISION, local_dir=args.models)
        if dest.stat().st_size != item["size"] or digest(dest) != item["sha256"]:
            raise SystemExit(f"Verification failed. Inspect the file before retrying: {dest}")
        print("Verified", dest)


if __name__ == "__main__":
    main()
