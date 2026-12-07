"""Fit the pre-contact movement estimates and qualify the frozen prompt on fresh hard matches."""
from concurrent.futures import ThreadPoolExecutor
from random import Random
import shutil

import numpy as np

from collect_contested_touch_directions import OUT,PARENT,fixtures
from compare_clean_defenses import frozen_json
from contested_touch_direction import SYSTEM,offer
from match_store import load_match,save
from play_counterattack_assignment import stage
from play_crowded_warning import read
from qualify_inkling import ROOT,file_hash
from study_second_defender import LEDGER
from test_counterattack_outlet_context import cached_player


def samples(group):
    return [r for f in sorted((OUT/group).glob('seed-*.json')) for r in read(f)['records']]


def fit(rows,penalty):
    items=[a for r in rows for a in r['arms'].values()]
    x=np.array([a['features'] for a in items]);y=np.array([[a['secure'],a['exposed']] for a in items],float)
    m=x.mean(0);s=np.maximum(.12,x.std(0));z=np.clip((x-m)/s,-4,4)
    bias=y.mean(0);ws=np.linalg.solve(z.T@z+penalty*np.eye(z.shape[1]),z.T@(y-bias))
    return dict(mean=m.tolist(),scale=s.tolist(),bias=bias.tolist(),weights=ws.T.tolist())


def predict(r,model):
    ks=list(r['arms']);x=np.array([r['arms'][k]['features'] for k in ks])
    q=np.clip(np.clip((x-model['mean'])/model['scale'],-4,4)@np.array(model['weights']).T+model['bias'],0,1)
    utilities=q[:,0]-q[:,1];best=utilities.argmax();return ks[best],utilities[best]-utilities[ks.index(r['original'])]


def objective(r,k):
    a=r['arms'][k];return int(a['secure'])-int(a['exposed'])


def freeze():
    rows=samples('screen');seed_ids=sorted({r['seed'] for r in rows});Random(95181).shuffle(seed_ids)
    folds={s:i%5 for i,s in enumerate(seed_ids)};tuning=[]
    for penalty in (25,100,400):
        cv={}
        for fold in range(5):
            model=fit([r for r in rows if folds[r['seed']]!=fold],penalty)
            for r in rows:
                if folds[r['seed']]==fold:cv[r['seed'],r['tick']]=predict(r,model)
        for margin in (.08,.16,.24):
            delta=changes=0
            for r in rows:
                k,gain=cv[r['seed'],r['tick']]
                if gain<margin:continue
                delta+=objective(r,k)-objective(r,r['original']);changes+=1
            tuning.append(dict(penalty=penalty,margin=margin,delta=delta,changes=changes))
    chosen=max(tuning,key=lambda x:(x['delta'],x['penalty'],x['margin']))
    cfg=dict(system=SYSTEM,model=fit(rows,chosen['penalty']),margin=chosen['margin'])
    frozen_json(OUT/'training.json',dict(selected=chosen,grouped_cross_validation=tuning,fixtures=len(seed_ids),positions=len(rows)))
    return cfg


def check(cfg):
    rs={(r['seed'],r['tick']):r for r in samples('confirmation')};pack=[]
    for path in fixtures('confirmation'):
        game=load_match(path)
        for (seed,t),r in rs.items():
            if seed!=game['seed']:continue
            choice=offer(game['decisions'],t,r['original'],cfg)
            pack.append((r,choice))
    assert len(pack)==len(rs)
    c=cached_player(PARENT)
    try:
        def choose(pair):
            r,proposal=pair;key=c.choose(proposal[0],SYSTEM) if proposal else r['original']
            if proposal:assert key in proposal[1]['options']
            return dict(seed=r['seed'],tick=r['tick'],original=r['original'],picked=key,
                        offered=bool(proposal),ordinary=r['arms'][r['original']],selected=r['arms'][key])
        with ThreadPoolExecutor(6) as pool:results=list(pool.map(choose,pack))
    finally:
        c.db.close()
        for sp in c.specialists.values():sp.db.close()
    def stats(arm):return {k:sum(v[arm][k] for v in results) for k in ('secure','exposed','gained','lost_after_gaining','gf','ga')}
    save(OUT/'held-out-choices.json',results)
    save(OUT/'held-out-result.json',dict(positions=len(results),offered=sum(v['offered'] for v in results),
        changed=sum(v['picked']!=v['original'] for v in results),current=stats('ordinary'),trial=stats('selected')))


def main():
    assert read(OUT/'screen.json')['positions']==len(samples('screen'))
    assert read(OUT/'confirmation.json')['positions']==len(samples('confirmation'))
    cfg=freeze();player=OUT/'player';player.mkdir(exist_ok=True)
    fs=read(PARENT/'features.json');fs['lead_contact']['contested_touch_direction']=cfg
    frozen_json(player/'features.json',fs)
    for name in ('tactics.txt','sampler-checkpoint.txt'):
        if not (player/name).exists():shutil.copyfile(PARENT/name,player/name)
        assert file_hash(player/name)==file_hash(PARENT/name)
    manifest=OUT/'fresh-match-design.json'
    if not manifest.exists():
        used={int(p.stem[6:]) for p in (ROOT/'runs').rglob('match-*.json') if p.stem[6:].isdigit()}
        rng=Random('football before a contested touch 11v11 hard');seeds=[]
        while len(seeds)<80:
            n=rng.randrange(30000000,1900000000)
            if n not in used and n%2==len(seeds)%2:seeds.append(n);used.add(n)
        frozen_json(manifest,dict(screen=[sorted(seeds[:20]),sorted(seeds[20:40])],
            confirmation=[sorted(seeds[40:60]),sorted(seeds[60:])],parent_hash=file_hash(PARENT/'features.json'),
            method='The first forty old games fit a ridge forecast for each turn. Cross-validation by fixture selects the penalty and required advantage without looking at held outcomes. Show the best qualifying turn and the ordinary action at most once every six seconds, at a contested arrival while still clean. Check actual held-out button choices and test from new kickoffs. Promote only after both new forties maintain wins, clean wins, goals against and goal difference, and improve clean wins or goals against.'))
    design=read(manifest);outcomes={}
    with ThreadPoolExecutor(1) as pool:
        held=pool.submit(check,cfg)
        for group in ('screen','confirmation'):
            result=stage(group,design[group],root=OUT/'fresh',participant=player,incumbent=PARENT,tag_name='contested_touch_direction')
            outcomes[group]=result['totals']
            if not result['passed']:break
        held.result()
    qualified=len(outcomes)==2 and result['passed']
    decision=dict(qualified=qualified,stages=outcomes,held=read(OUT/'held-out-result.json'))
    save(OUT/'decision.json',decision)
    ledger=read(LEDGER/'selection.json')
    if qualified and (LEDGER/ledger['player']).resolve()==PARENT.resolve():
        ledger.update(player=str(player.relative_to(LEDGER)),prior_player=str(PARENT.relative_to(LEDGER)),
            selected='Learned movement before a contested touch',feature_sha256=file_hash(player/'features.json'),
            paired_report=str((OUT/'decision.json').relative_to(LEDGER)),reason='Improved clean wins or goals conceded on two independent paired hard-match sets while preserving wins and goal difference.')
    ledger['latest_contested_touch_direction']=str((OUT/'decision.json').relative_to(LEDGER))
    save(LEDGER/'selection.json',ledger)
    print(decision,flush=True)


if __name__=='__main__':main()
