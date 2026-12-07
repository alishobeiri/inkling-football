"""Compare the covering-defender context across complete paired hard games."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from random import Random
from pathlib import Path
import shutil
import sys

from compare_clean_defenses import frozen_json
from confirm_spaced_clean_results import qualifies
from match_analysis import score_totals
from match_store import load_match,save
from play_crowded_warning import read
from qualify_full_time_pass_value import play
from qualify_inkling import ROOT,file_hash
from report_hard_outlet_iteration import differences
from second_defender import SYSTEM
from study_second_defender import OUT as STUDY,BASE,LEDGER,files


def plan(kind,config):
    out=STUDY/(kind+'-full-matches');out.mkdir(parents=True,exist_ok=True);dest=out/'player';dest.mkdir(exist_ok=True)
    base=BASE/'full-hard-matches/player';f=read(base/'features.json');f['lead_contact']['second_defender']=config
    frozen_json(dest/'features.json',f)
    for name in ('sampler-checkpoint.txt','tactics.txt'):
        if not (dest/name).exists():shutil.copyfile(base/name,dest/name)
        assert file_hash(dest/name)==file_hash(base/name)
    manifest=out/'design.json'
    if not manifest.exists():
        source_group={'factual':'validation','narrow-lead':'train'}.get(kind,'confirmation')
        paths=files()[source_group];d=sorted({p.parent for p in paths})
        blocks=[sorted(int(p.stem[6:]) for p in paths if p.parent==folder) for folder in d];assert list(map(len,blocks))==[20,20]
        used={int(p.stem[6:]) for p in (ROOT/'runs').rglob('match-*.json') if p.stem[6:].isdigit()};rng=Random('second-defender '+kind+' locked hard repeat');seeds=[]
        while len(seeds)<40:
            n=rng.randrange(1000000,1900000000)
            if n not in used and n%2==len(seeds)%2:seeds.append(n);used.add(n)
        frozen_json(manifest,dict(baseline_folders=[str(f.relative_to(ROOT)) for f in d],screen=blocks,repeat=[sorted(seeds[:20]),sorted(seeds[20:])],
            profile=[file_hash(p/'features.json') for p in (base,dest)],method='Forty paired hard games from kickoff on the same verified pass-risk player, allowing a new context at most once per 18 ticks. Check on every first divergence that only the new prompt changed a button. Require wins, clean wins and goal difference to be preserved, no extra goals conceded, and strict improvement in clean wins or concessions. Repeat on forty previously unused seeded opponents before selection.'))
    return out,base,dest,read(manifest)


def evaluate(out,base,dest,design,stage):
    ss=design[stage]
    if stage=='screen':play(stage,'support',dest,ss,out)
    else:
        with ThreadPoolExecutor(2) as pool:
            jobs=[pool.submit(play,stage,a,p,ss,out) for a,p in [('current',base),('support',dest)]]
            for job in jobs:job.result()
    pairs=[];moves=Counter()
    for j,block in enumerate(ss):
        old=ROOT/design['baseline_folders'][j] if stage=='screen' else out/f'{stage}-{j+1}'/'current';new=out/f'{stage}-{j+1}'/'support'
        for seed in block:
            name=f'match-{seed}.json';a,b=[load_match(p/name) for p in (old,new)];changed=0;offers=0
            for row in b['decisions']:
                if not (tag:=row.get('second_defender')):continue
                offers+=1;k=row['reply'];assert k in tag['options'];changed+=k!=tag['original']
                moves['step' if k==tag['step'] else 'cover' if k==tag['cover'] else 'original']+=1
            for x,y in zip(a['decisions'],b['decisions'],strict=True):
                assert x['state']==y['state']
                if x['reply']!=y['reply']:
                    assert changed and y['second_defender']['original']==x['reply'];break
            else:assert not changed and a['score']==b['score']
            pairs.append(dict(seed=seed,current=a['score'],support=b['score'],offers=offers,changes=changed))
    totals={k:score_totals([r[k] for r in pairs]) for k in ('current','support')};ok=bool(sum(r['changes'] for r in pairs) and qualifies(*totals.values()))
    report=dict(pairs=pairs,totals=totals,passed=ok,offers=sum(r['offers'] for r in pairs),changed=sum(r['changes'] for r in pairs),
                changed_matches=sum(bool(r['changes']) for r in pairs),moves=moves,paired_intervals=differences([dict(current=r['current'],early_pass=r['support']) for r in pairs]))
    frozen_json(out/(stage+'.json'),report);print(stage,totals,report['changed'],ok,flush=True);return report


def main(kind='factual'):
    config=dict(system=SYSTEM) if kind=='factual' else read(STUDY/(kind+'-config.json'))
    out,base,dest,design=plan(kind,config)
    screen=evaluate(out,base,dest,design,'screen');second=evaluate(out,base,dest,design,'repeat') if screen['passed'] else None
    passed=bool(second and second['passed']);result=dict(promoted=passed,screen=screen['totals'],repeat=second['totals'] if second else None)
    frozen_json(out/'decision.json',result)
    ledger=read(LEDGER/'selection.json')
    if passed and (LEDGER/ledger['player']).resolve()==base.resolve():
        ledger.update(player=str(dest.relative_to(LEDGER)),prior_player=str(base.relative_to(LEDGER)),feature_sha256=file_hash(dest/'features.json'),
            selected='Cover the second ball when a teammate challenges',reason='Improved full-match clean wins or concessions while preserving wins and goal difference in two distinct forty-game hard comparisons.',paired_report=str((out/'decision.json').relative_to(LEDGER)))
    ledger['latest_second_defender_'+kind]=str((out/'decision.json').relative_to(LEDGER));save(LEDGER/'selection.json',ledger)

if __name__=='__main__':main(*sys.argv[1:])
