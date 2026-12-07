"""Replay the recalled-keeper decisions, then test a revised cue on the same medium games."""
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate_inkling import DecisionCache
from match_store import load_match, save
from player_context import messages_at


def main():
    runs = ROOT / "runs/reliability"
    source = runs / "keeper-and-runs/keeper-with-original-defense"
    dest = runs / "keeper-and-runs/keeper-timing"
    dest.mkdir(parents=True, exist_ok=True)
    cfg = {**json.loads((source/"features.json").read_text()), "keeper_timing":{"cooldown_ticks":12}}
    save(dest/"features.json",cfg)
    shutil.copyfile(source/"tactics.txt",dest/"tactics.txt")
    seeds = [*range(42,70),*range(1701,1721)]
    save(dest/"design.json",dict(seeds=seeds,source=str(source.relative_to(ROOT)),medium_only=True,
         replay_seeds=list(range(42,50)),screen="Play full matches if a majority of still-threatened immediate recalls change and every sampled ended threat still offers and chooses the release."))
    cache_path = runs/"v03/hosted-actions.sqlite"
    counts = Counter()
    changes = Counter()
    cache = None
    try:
        for seed in range(42,50):
            game = load_match(source/f"match-{seed}.json")
            if cache is None:
                cache = DecisionCache(cache_path,game["system_prompt"])
            for i, row in enumerate(game["decisions"]):
                if row["reply"]!="G" or not i or game["decisions"][i-1]["reply"]!="g":
                    continue
                old = messages_at(game,i)[-1]["content"]
                ongoing = "unscreened breakaway" in old
                instruction, request = messages_at(dict(game,features=cfg),i)
                key=cache.choose(request["content"],instruction["content"])
                case = "threat_ongoing" if ongoing else "threat_ended"
                counts[case]+=1
                changes[case]+=int(key!="G")
    finally:
        if cache:
            cache.db.close()
    passed = counts["threat_ongoing"]>0 and 2*changes["threat_ongoing"]>counts["threat_ongoing"] and counts["threat_ended"]>0 and not changes["threat_ended"]
    save(dest/"recall-replay.json",dict(cases=dict(counts),changed_to_continue=dict(changes),passed=passed))
    print(counts, changes, "screen passed", passed, flush=True)
    if passed:
        subprocess.run([str(ROOT/".training/bin/python"),str(ROOT/"evaluate_inkling.py"),str(dest),
                        "--view","12","--interval","2","--cache",str(cache_path),"--seeds",*map(str,seeds)],check=True)


if __name__=="__main__":
    main()
