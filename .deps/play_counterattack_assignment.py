"""Play from kickoff on previously unused hard opponents with a frozen defensive assignment."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from random import Random
import shutil
import numpy as np

from compare_clean_defenses import frozen_json
from confirm_spaced_clean_results import qualifies
from counterattack_assignment import SYSTEM,SWITCH_SYSTEM
from counterattack_exposure import threat
from fit_counterattack_exposure import OUT as STUDY
from match_analysis import score_totals
from match_store import load_match,save
from play_crowded_warning import read
from play_secure_regain_matches import CURRENT
from qualify_full_time_pass_value import play
from qualify_inkling import ROOT,file_hash
from report_hard_outlet_iteration import differences
from study_second_defender import LEDGER

INITIAL=STUDY/'defend-the-interception'
OUT=INITIAL/'with-switch-key'


def prepare():
    (OUT/'player').mkdir(parents=True,exist_ok=True)
    model=read(STUDY/'model.json')
    learned=read(STUDY/'design.json')['seeds']['train']
    risk=[threat(r,model)[1] for seed in learned for r in read(STUDY/'turnovers'/f'match-{seed}.json')]
    cut=float(np.percentile(risk,75))
    dest=OUT/'player'
    if (dest/'features.json').is_file():
        saved=read(dest/'features.json')['lead_contact']['counterattack_assignment']['risk_cut']
        assert abs(cut-saved)<1e-12
        cut=saved
    config=dict(system=SYSTEM,switch_system=SWITCH_SYSTEM,model=model,risk_cut=cut,follow_ticks=3)
    profile=read(CURRENT/'features.json')
    profile['lead_contact']['counterattack_assignment']=config
    frozen_json(dest/'features.json',profile)
    for name in ('tactics.txt','sampler-checkpoint.txt'):
        if not (dest/name).exists():shutil.copyfile(CURRENT/name,dest/name)
        assert file_hash(dest/name)==file_hash(CURRENT/name)
    manifest=OUT/'design.json'
    if not manifest.exists():
        if (INITIAL/'design.json').exists():
            original=read(INITIAL/'design.json')
        else:
            used={int(p.stem[6:]) for p in (ROOT/'runs').rglob('match-*.json') if p.stem[6:].isdigit()}
            rng=Random('counterattack exposure and assignments on hard opponents');seeds=[]
            while len(seeds)<80:
                n=rng.randrange(1000000,1900000000)
                if n not in used and n%2==len(seeds)%2:seeds.append(n);used.add(n)
            original=dict(screen=[sorted(seeds[:20]),sorted(seeds[20:40])],confirmation=[sorted(seeds[40:60]),sorted(seeds[60:])])
        frozen_json(manifest,dict(screen=original['screen'],confirmation=original['confirmation'],profile=file_hash(dest/'features.json'),
            baseline_screen_root=str(INITIAL),repair='The original evaluation stopped when its menu included the native switch button without registering that button with the decoder. Replay all challenger fixtures on the original locked seeds. Register the switch decoder only on the prompts that display it.',
            incumbent=file_hash(CURRENT/'features.json'),method='Both profiles play from kickoff against identical previously unused hard opponents. At an observed high-risk turnover, let Inkling choose its usual button, close the carrier or block the inside runner. A chosen movement can be reassessed for up to three more ticks if the matchup remains. Verify every action and state. For promotion require preserved wins, clean wins and goal difference, no additional concessions, and strictly more clean wins or fewer concessions on each of two separate forty-game groups.'))
    return read(manifest)


def stage(name,seeds,root=OUT,participant=None,tag_name='counterattack_assignment',baseline_root=None,incumbent=None):
    profile=participant or root/'player'
    reference=incumbent or CURRENT
    with ThreadPoolExecutor(2) as pool:
        jobs=[pool.submit(play,name,arm,p,seeds,baseline_root if arm=='current' and baseline_root else root) for arm,p in [('current',reference),('challenger',profile)]]
        for job in jobs:job.result()
    pairs=[];counts=Counter()
    for index,block in enumerate(seeds,1):
        folders=[(baseline_root or root)/f'{name}-{index}'/'current',root/f'{name}-{index}'/'challenger']
        for folder,p in zip(folders,[reference,profile],strict=True):
            verified=read(folder/'verified-decisions.json')
            assert sorted(r['seed'] for r in verified if r['verified_decisions']==3001)==block
            assert file_hash(folder/'features.json')==file_hash(p/'features.json')
        for seed in block:
            a,b=[load_match(d/f'match-{seed}.json') for d in folders]
            for row in b['decisions']:
                if tag:=row.get(tag_name):
                    assert row['reply'] in tag['options']
                    counts['offers']+=1;counts['changes']+=row['reply']!=tag['original']
                    counts['followups']+=bool(tag.get('age'))
                    counts['runner_offered']+=tag.get('runner') is not None
            first=None
            for tick,(u,v) in enumerate(zip(a['decisions'],b['decisions'],strict=True)):
                assert u['state']==v['state']
                if u['reply']!=v['reply']:
                    current_menu=u.get(tag_name)
                    if current_menu:
                        assert u['reply'] in current_menu['options']
                        assert v[tag_name]['original']==current_menu['original']
                    else:
                        assert v[tag_name]['original']==u['reply']
                    first=tick;break
            if first is None:assert a['score']==b['score']
            pairs.append(dict(seed=seed,first=first,current=a['score'],challenger=b['score']))
    totals={k:score_totals([r[k] for r in pairs]) for k in ('current','challenger')}
    result=dict(pairs=pairs,totals=totals,actions=counts,changed_matches=sum(r['first'] is not None for r in pairs),
        intervals=differences([dict(current=r['current'],early_pass=r['challenger']) for r in pairs]),
        passed=bool(counts['changes'] and qualifies(*totals.values())))
    frozen_json(root/(name+'.json'),result)
    print(name,totals,counts,result['passed'],flush=True)
    return result


def main():
    config=prepare();results={}
    for name in ('screen','confirmation'):
        results[name]=stage(name,config[name],baseline_root=INITIAL if name=='screen' else None)
        if not results[name]['passed']:break
    ok=len(results)==2 and all(r['passed'] for r in results.values())
    saved=dict(promoted=ok,stages={name:r['totals'] for name,r in results.items()})
    frozen_json(OUT/'decision.json',saved)
    selection=read(LEDGER/'selection.json')
    if ok and (LEDGER/selection['player']).resolve()==CURRENT.resolve():
        dest=OUT/'player'
        selection.update(selected='Assign the press and the inside runner at a dangerous turnover',
            player=str(dest.relative_to(LEDGER)),prior_player=str(CURRENT.relative_to(LEDGER)),
            feature_sha256=file_hash(dest/'features.json'),paired_report=str((OUT/'decision.json').relative_to(LEDGER)),
            reason='Preserved wins and goal difference and improved defensive outcomes in two independent groups of forty new hard games.')
    selection['latest_counterattack_assignment']=str((OUT/'decision.json').relative_to(LEDGER))
    save(LEDGER/'selection.json',selection)
    print(saved,flush=True)


if __name__=='__main__':main()
