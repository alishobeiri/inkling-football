import hashlib, json, sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import football_loop as loop
from match_store import save, write_match
p=Path('runs/11v11-local-match')
cfg=json.loads((p/'config.json').read_text())
rows=[json.loads(line) for line in (p/'decisions.jsonl').read_text().splitlines()]
segment=[r for r in rows if r['frame']<668]
idx=0
def choose(opts,messages):
    global idx
    r=segment[idx]
    val=hashlib.sha256(json.dumps(messages,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    if val!=r['prompt']:raise RuntimeError(f"Actual prompt differs on replay at step {r['frame']}, decision {idx+1}")
    idx+=1
    return r['key']
original=loop.football.create_environment
def with_render(*args,**kw):
    kw['render']=True
    kw['other_config_options'].update(render_resolution_x=960,render_resolution_y=540)
    return original(*args,**kw)
with patch.object(loop,'choose_action',choose),patch.object(loop.football,'create_environment',with_render):
    g=loop.play(SimpleNamespace(**{**cfg,'max_frames':668},view=cfg['player_view']),cfg['seed'],cfg['initial_tactics'])
assert len(g['decisions'])==idx==len(segment) and g['frames']==668
g.update(segment='opening 20 in-game minutes',player='tinker',opening_player='local',local_decisions=16,model=cfg['model'])
write_match(p/'round-01/match-01.json',g)
(p/'decisions-20min.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in segment))
save(p/'config.json',dict(cfg,evaluation_frames=668,evaluation_in_game_minutes=20))
print(f"Verified all {idx} original decision hashes. Segment score: {g['score']}",flush=True)
