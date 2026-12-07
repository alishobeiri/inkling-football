"""Choose two independent historical medium cohorts before inspecting any pass outcomes."""
from hashlib import sha256
import json
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT
from probe_moving_short_target import OUT,folder,plan

def main():
    cp=(folder('focal')/'sampler-checkpoint.txt').read_bytes();known={}
    for p in sorted((ROOT/'runs/hard-development').glob('**/medium/usual/match-*.json')):
        s=int(p.stem[6:])
        if 14200<=s<16785 and (p.parent/'sampler-checkpoint.txt').read_bytes()==cp:known.setdefault(s,p)
    seeds=sorted(known,key=lambda s:sha256(f'queued receiver medium {s}'.encode()).digest())
    halves=[seeds[::2],seeds[1::2]]
    assert len(known)>=300 and not set(halves[0])&set(halves[1])
    frozen_json(OUT/'archived-medium-fixtures.json',{k:[str(known[s]) for s in v] for k,v in zip(('archive_a','archive_b'),halves)})
    frozen_json(OUT/'archived-medium-design.json',dict(method="After an illustrative concession and only one opportunity in each recent 20-game sample, apply the identical geometric rule and hosted correction to both seed-disjoint halves of all unique older medium usual fixtures from seeds 14200 through 16784 with the identical model checkpoint. Each fixture uses its archived context for every later decision. The split is a deterministic seed hash, before checking actions or outcomes. Count every eligible kick, including successes. Require fewer first offside outcomes, no fewer completions, no extra goals conceded, no fewer goals scored and at least five changed first actions in each half. Use the promoted incumbent for any subsequent live game."))
    for stage in ('archive_a','archive_b'):print(stage,len(plan(stage)),flush=True)
if __name__=='__main__':main()
