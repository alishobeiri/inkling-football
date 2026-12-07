"""Export a verified full hard clean win from the prospective outlet-uncertainty comparison."""
from pathlib import Path
import json
import subprocess

from evaluate_inkling import simulator_slot
from match_store import load_match,save
from play_crowded_warning import read
from play_uncertain_regain_outlet import TRIAL
from qualify_inkling import ROOT
from render_delivery_full_game import attacks


def main():
    candidates=[]
    for pair in read(TRIAL/'screen.json')['pairs']:
        a,b=pair['current'],pair['challenger']
        if pair['first'] is None or not b[0]>b[1]==0 or a[1]==0:continue
        path,=TRIAL.glob(f"screen-*/challenger/match-{pair['seed']}.json")
        g=load_match(path)
        for chain in attacks(g) or [dict(touches=[],requests=[],goal=None)]:
            distinct=len({n for _,n in chain['touches']})
            candidates.append(((distinct,len(chain['requests']),-pair['seed']),pair,path,chain))
    if not candidates:return
    _,pair,path,chain=max(candidates,key=lambda x:x[0])
    proof=next(q for q in read(path.parent/'verified-decisions.json') if q['seed']==pair['seed'])
    assert proof['verified_decisions']==3001 and proof['score']==pair['challenger']
    dest=path.with_suffix('.mp4')
    if not dest.exists():
        with simulator_slot():
            subprocess.run([str(ROOT/'.football/bin/python'),str(ROOT/'replay.py'),str(path)],check=True)
    stream=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=codec_name,width,height,nb_frames,duration','-of','json',str(dest)]))['streams'][0]
    assert stream['codec_name']=='h264' and int(stream['nb_frames'])==3011
    save(TRIAL/'full-match-replay.json',dict(seed=pair['seed'],current=pair['current'],score=pair['challenger'],
        video=str(dest.relative_to(TRIAL)),touch_sequence=chain,prompt_tick=pair['first'],stream=stream))
    print(pair['seed'],pair['challenger'],chain,dest,flush=True)


if __name__=='__main__':main()
