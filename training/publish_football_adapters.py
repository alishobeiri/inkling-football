"""Upload a prepared Inkling football adapter bundle to the signed-in user's Hugging Face account."""
import argparse
import hashlib
import json
from pathlib import Path


def publish(bundle, name, public=False):
    from huggingface_hub import HfApi, hf_hub_download
    from safetensors import safe_open

    bundle = bundle.resolve()
    manifest = json.loads((bundle/"checksums.json").read_text())
    files = ["README.md", "LICENSE", "checksums.json"]
    source_files = ("player_context.py", "passing_target_comparison.py", "tactics.txt",
                    "example-pass.json", "football-controller.zip")
    files.extend(name for name in source_files if (bundle / name).is_file())
    digests = {}
    for role, prefix in (("main",""),("defense","defense/")):
        tensors = prefix+"adapter_model.safetensors"
        cfg = prefix+"adapter_config.json"
        config = json.loads((bundle/cfg).read_bytes())
        if config["base_model_name_or_path"] != "thinkingmachines/Inkling-2-Mini" or config["peft_type"] != "LORA":
            raise ValueError(f"Wrong adapter configuration for {role}")
        with safe_open(str(bundle/tensors),framework="np") as weights:
            if len(weights.keys()) != manifest[role]["tensors"]:
                raise ValueError(f"Wrong tensor count for {role}")
        with (bundle/tensors).open("rb") as handle:
            sha = hashlib.file_digest(handle,"sha256").hexdigest()
        if sha != manifest[role]["sha256"]:
            raise ValueError(f"Checksum mismatch for {role}")
        digests[tensors] = sha
        files.extend((cfg,tensors))
    if any(not (bundle/f).is_file() for f in files):
        raise ValueError("Missing adapter release file")
    api = HfApi()
    repo = f"{api.whoami()['name']}/{name}"
    api.create_repo(repo,repo_type="model",private=not public,exist_ok=True)
    info = api.model_info(repo,files_metadata=True)
    if info.private == public:
        raise ValueError(f"Existing repository {repo} has different visibility")
    previous = {f.rfilename for f in info.siblings if f.rfilename != ".gitattributes"}
    if previous:
        if "checksums.json" not in previous:
            raise ValueError(f"{repo} already contains other files")
        old = hf_hub_download(repo,"checksums.json",revision=info.sha)
        if json.loads(Path(old).read_bytes()) != manifest:
            raise ValueError(f"{repo} already contains a different adapter release")
    commit = api.upload_folder(repo_id=repo,folder_path=bundle,allow_patterns=files,
                               parent_commit=info.sha,commit_message="Add the Inkling football policy adapters")
    actual = api.model_info(repo,revision=commit.oid,files_metadata=True)
    metadata = {f.rfilename:f for f in actual.siblings}
    if not set(files) <= metadata.keys() or any(metadata[f].lfs.sha256 != sha for f,sha in digests.items()):
        raise RuntimeError("The uploaded adapter files did not verify")
    return f"https://huggingface.co/{repo}/tree/{commit.oid}"


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle",type=Path,help="Directory with the main adapter, defense/ and checksums.json")
    parser.add_argument("--name",default="ronaldo-mini-2",help="Model repository name in your personal account (default: ronaldo-mini-2)")
    parser.add_argument("--public",action="store_true",help="Use a publicly visible model repository")
    args=parser.parse_args()
    if not args.name or "/" in args.name:
        parser.error("--name takes a model name without an account prefix")
    print(publish(args.bundle,args.name,args.public))
