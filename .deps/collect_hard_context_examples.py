"""Record the reference's full button ranking on actual hard positions visited by Inkling."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
import json
import subprocess
import sys

import numpy as np

from audit_contested_first_touches import sources
from compare_clean_defenses import frozen_json
from evaluate_tamakeri import SOURCE as REF
from label_hard_carrier_decisions import engine as stream
from match_store import load_match
from player_context import ACTION_KEYS
from qualify_inkling import ROOT,file_hash
from study_second_defender import LEDGER

OUT=LEDGER/'hard-demonstrations-on-inkling-positions'
_MODEL=None


def folders():
    original=sources()
    held=sorted(original['confirmation'],key=lambda p:int(p.stem[6:]))
    # Shuffle once by fixture; never partition adjacent observations of one game.
    Random(735102).shuffle(held)
    return dict(train=original['screen']+original['new'],tune=held[:20],test=held[20:])


def selected(path):
    g=load_match(path)
    rng=Random(g['seed']+90135)
    groups={}
    for tick in range(7,len(g['decisions']),4):
        s=g['decisions'][tick]['state']
        if any(r['reply'] not in ACTION_KEYS for r in g['decisions'][max(0,tick-8):tick]):
            continue
        side=s['possession'][0]
        phase='restart' if s['mode']!='normal' else 'ours' if side==0 else 'defend' if side==1 else 'loose'
        groups.setdefault((phase,s['ball'][0]<0),[]).append(tick)
    picks=[]
    for (phase,home),ticks in groups.items():
        rng.shuffle(ticks)
        cap=9 if phase=='restart' else 20
        chosen=[]
        for tick in ticks:
            if all(abs(tick-i)>=10 for i in chosen):
                chosen.append(tick)
                if len(chosen)>=cap:break
        picks.extend(chosen)
    return set(picks)


def label(job):
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0,str(REF))
    from football_ikki import Environment
    group,path=job
    out=OUT/group/(path.stem+'.npz')
    if out.exists():return
    ref=Environment(dict(limit_steps=3002))
    global _MODEL
    if _MODEL is None:
        _MODEL=ref.net()(ref)
        _MODEL.load_state_dict(torch.load(REF/'models/1679.pth',map_location='cpu',weights_only=True))
        _MODEL.eval()
    ts=[];rankings=[];follow=[]
    with subprocess.Popen([str(ROOT/'.football/bin/python'),'-u',__file__,'--engine',str(path)],text=True,stdout=subprocess.PIPE) as sub:
        with torch.inference_mode():
            for line in sub.stdout:
                tick,h=json.loads(line);ref.states=[]
                for obs,prior in h:
                    ref.play_info([dict(observation=dict(controlled_players=1,players_raw=[obs]),action=[prior]),None])
                logits,_,_,_=_MODEL.inference(ref.observation(0),None)
                native=np.full(19,-1000,dtype=np.float32)
                aims=np.full(19,-1,dtype=np.int8)
                for joint in ref.legal_actions(0):
                    button,aim=ref.special_to_actions(joint)
                    if logits[joint]>native[button]:
                        native[button]=logits[joint]
                        aims[button]=-1 if aim is None else aim
                assert native.max()>-1000
                ts.append(tick);rankings.append(native-native.max());follow.append(aims)
        if sub.wait():raise RuntimeError(path)
    assert ts==sorted(selected(path))
    pending=out.with_suffix('.pending.npz')
    np.savez_compressed(pending,ticks=ts,logits=np.asarray(rankings,dtype=np.float16),aim=np.stack(follow))
    pending.replace(out)


def main():
    data=folders()
    OUT.mkdir(exist_ok=True)
    for group in data:(OUT/group).mkdir(exist_ok=True)
    frozen_json(OUT/'design.json',dict(groups={k:[p.name for p in v] for k,v in data.items()},
        teacher='TamakEriFever 1679',sha256=file_hash(REF/'models/1679.pth'),
        method='Replay the archived native hard game, verify each full observed state before querying the offline reference with the exact preceding eight observations and actions, and record the best legal joint-plan logit per first button. Sample across phase and field half. Split by complete hard fixtures. The reference never acts for Inkling. Compare the existing medium-trained advice with a correction fitted to hard states against an independent test split. Actual promotion requires new paired full hard games chosen by hosted Inkling.'))
    jobs=[(g,p) for g in ('train','tune','test') for p in data[g]]
    with ProcessPoolExecutor(2) as pool:
        for i,_ in enumerate(pool.map(label,jobs),1):
            if i%20==0:print('Teacher-labeled hard games',i,flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        path=Path(sys.argv[2]);stream(path,'hard',selected(path))
    else:main()
