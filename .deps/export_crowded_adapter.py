"""Keep a local copy of the trained weights and verify the adapter tensor file."""
from hashlib import sha256
import json
import subprocess

from dotenv import load_dotenv
from safetensors import safe_open

from compare_dribble_pursuit import ROOT
from match_store import save
from train_crowded_run_rl import OUT


def main():
    load_dotenv(ROOT/".env")
    cp=(OUT/"training-checkpoint.txt").read_text().strip()
    folder=OUT/"local-weights";folder.mkdir(exist_ok=True)
    files=list(folder.rglob("adapter_model.safetensors"))
    if not files:
        subprocess.run([str(ROOT/".training/bin/tinker"),"checkpoint","download",cp,"--output",str(folder)],check=True)
        files=list(folder.rglob("adapter_model.safetensors"))
    assert len(files)==1
    f=files[0];config=json.loads((f.parent/"adapter_config.json").read_text())
    digest=sha256()
    with f.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):digest.update(chunk)
    with safe_open(str(f),framework="pt",device="cpu") as weights:
        names=weights.keys()
        assert any("lora_A" in n for n in names) and any("lora_B" in n for n in names)
        assert all(len(weights.get_slice(n).get_shape())>0 for n in names)
    record=dict(file=str(f.relative_to(OUT)),sha256=digest.hexdigest(),tensors=len(names),bytes=f.stat().st_size,
                peft_type=config.get("peft_type"),rank=config.get("r"))
    save(OUT/"local-weights.json",record);print(record,flush=True)


if __name__=="__main__":main()
