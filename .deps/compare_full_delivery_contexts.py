"""Compare both pass descriptions on the same reserved hard fixtures and incumbent."""
from collections import Counter
from pathlib import Path
import sys
from compare_clean_defenses import frozen_json
from confirm_spaced_clean_results import qualifies
from match_analysis import score_totals
from match_store import load_match,save
from measure_delivery_alternatives import OUT as STUDY
from play_crowded_warning import read
from qualify_full_time_pass_value import play
from qualify_inkling import file_hash
from report_hard_outlet_iteration import differences

ORIGINAL=STUDY/'full-hard-matches';RANKED=STUDY/'receiver-at-contact/full-hard-matches';OUT=STUDY/'shared-confirmation'


def main():
    OUT.mkdir(exist_ok=True);groups=read(ORIGINAL/'design.json')['groups']['fresh'];candidate=RANKED/'player';profile=ORIGINAL/'player'
    frozen_json(OUT/'design.json',dict(seeds=groups,profiles=[file_hash(p/'features.json') for p in (profile,candidate)],
        method='The learned receiver description had three more clean wins and one fewer concession but two fewer net goals on its original forty-game screen. Measure both descriptions on exactly the same forty newly drawn seeds as the first candidate’s reserved confirmation. Play the additional candidate from kickoff, verify all native actions, and keep the original selection criteria. The ranked version would need another independent confirmation to override its original failed selection gate.'))
    if '--report' not in sys.argv:
        play('fresh','ranked',candidate,groups,OUT);return
    pairs=[];changed=0
    for j,seeds in enumerate(groups,1):
        dirs={'current':ORIGINAL/f'fresh-{j}'/'current','geometry':ORIGINAL/f'fresh-{j}'/'forecast','ranked':OUT/f'fresh-{j}'/'ranked'}
        for d in dirs.values():assert sorted(r['seed'] for r in read(d/'verified-decisions.json') if r['verified_decisions']==3001)==seeds
        for seed in seeds:
            games={k:load_match(d/f'match-{seed}.json') for k,d in dirs.items()};a=games['geometry'];b=games['ranked'];event=None
            for i,(x,y) in enumerate(zip(a['decisions'],b['decisions'],strict=True)):
                assert x['state']==y['state']
                if x['reply']!=y['reply']:
                    assert x.get('pass_delivery') or y.get('pass_delivery');event=i;changed+=1;break
            if event is None:assert a['score']==b['score']
            pairs.append(dict(seed=seed,first_different=event,**{k:g['score'] for k,g in games.items()}))
    totals={k:score_totals([r[k] for r in pairs]) for k in dirs};stats={k:differences([dict(current=r[k],early_pass=r['ranked']) for r in pairs]) for k in ('current','geometry')}
    report=dict(totals=totals,first_different_matches=changed,ranked_meets_both=bool(changed and all(qualifies(totals[k],totals['ranked']) for k in ('current','geometry'))),uncertainty=stats,pairs=pairs)
    frozen_json(OUT/'results.json',report);print(totals,changed,report['ranked_meets_both'],flush=True)

if __name__=='__main__':main()
