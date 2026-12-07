"""Use paired complete trajectories to learn when the defensive reminder earns its attacking cost."""
from compare_clean_defenses import frozen_json
from confirm_spaced_clean_results import qualifies
from match_analysis import score_totals
from match_store import save
from play_crowded_warning import read
from study_second_defender import OUT as STUDY

OUT = STUDY/'when-to-protect-first-lead'


def cases(stage):
    path=STUDY/('narrow-lead-full-matches/screen.json' if stage=='screen' else 'narrow-lead-independent/first.json')
    pairs={g['seed']:g for g in read(path)['pairs']}
    rounds=read(STUDY/'after-first-lead.json')[stage]['cases']
    assert len(rounds)==len(pairs)==40
    for row in rounds:
        a,b=row['current'],row['support']
        assert a['first']==b['first'] and a.get('at_first')==b.get('at_first')
        match=pairs[row['seed']]
        if a['first'] is None:
            assert match['current']==match['support']
        yield dict(seed=row['seed'],first=a['first'],at_first=a.get('at_first'),
                   baseline=match['current'],reminder=match['support'])


def evaluate(rows, rule):
    picks=[]
    for row in rows:
        take=(row['first'] is not None and row['first']>=rule['earliest_tick']
              and (not rule['only_at_one_nil'] or row['at_first']==[1,0]))
        picks.append((row['seed'],take,row['reminder' if take else 'baseline']))
    a=score_totals([r['baseline'] for r in rows])
    b=score_totals([s for _,_,s in picks])
    return dict(matches=len(picks),activated=sum(t for _,t,_ in picks),current=a,rule=b,
                qualifies=qualifies(a,b),goal_difference=b['goals_for']-b['goals_against'],selections=picks)


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/'design.json',dict(method='At the first one-goal lead, choose once whether to enable the covering reminder whenever one goal ahead for the rest of the match. Both archived full trajectories have identical state and controls until this decision. Examine only the current score and elapsed ticks. Consider minimum elapsed time of 0, 15, 30, 45 or 60 match minutes and optionally require the score to be 1-0. On the older forty, keep rules covering at least ten games, preserving wins, clean wins and goal difference, and reducing concessions or increasing clean wins. Rank by clean wins, wins, fewer concessions, then goal difference. Freeze one rule before evaluating the other forty. Both cohorts have previously been used to evaluate the unconditional tactic, so prospective new games would be required for adoption.'))
    train=list(cases('screen'))
    candidates=[]
    for tick in (0,500,1000,1500,2000):
        for restrict in (False,True):
            rule=dict(earliest_tick=tick,only_at_one_nil=restrict)
            r=evaluate(train,rule)
            candidates.append(dict(rule=rule,training={k:v for k,v in r.items() if k!='selections'}))
    eligible=[x for x in candidates if x['training']['qualifies'] and x['training']['activated']>=10]
    if not eligible:
        save(OUT/'decision.json',dict(qualifies=False,reason='No first-lead rule qualified on training.',candidates=candidates))
        print('No training rule qualified.',flush=True)
        return
    def key(item):
        r=item['training']
        s=r['rule']
        return (s['clean_wins'],s['wins'],-s['goals_against'],r['goal_difference'],r['activated'])
    selected=max(eligible,key=key)['rule']
    frozen_json(OUT/'rule.json',selected)
    checked=evaluate(list(cases('first')),selected)
    save(OUT/'decision.json',dict(qualifies=checked['qualifies'],selected=selected,candidates=candidates,
                                  training=evaluate(train,selected),replication=checked))
    print(selected,{k:v for k,v in checked.items() if k!='selections'},flush=True)


if __name__=='__main__':main()
