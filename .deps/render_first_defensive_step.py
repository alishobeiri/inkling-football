"""Render the paired hard-game turnover where the new response led to two completed passes."""
from finish_ground_outlet_matches import state_hash
from match_store import load_match,save
from play_crowded_warning import read
from qualify_first_defender_at_loss import OUT
from render_receiver_place_decision import render_pair


def main():
    seed=1028405099
    pair=next(r for r in read(OUT/'screen.json')['pairs'] if r['seed']==seed)
    src=next(OUT.glob(f'screen-*/current/match-{seed}.json'))
    t=pair['first'];n=55
    case=dict(tick=t,seed=seed,arms={})
    paths=[]
    for arm in ('current','challenger'):
        p=src.parent.parent/arm/src.name
        paths.append(str(p))
        assert any(r['seed']==seed and r['verified_decisions']==3001 for r in read(p.parent/'verified-decisions.json'))
        g=load_match(p)
        assert g['score']==pair[arm]
        rs=g['decisions']
        case['arms'][arm]=dict(buttons=''.join(r['reply'] for r in rs[t:t+n+1]),
                               checks={str(j):state_hash(rs[t+j]['state']) for j in range(-5,n+1)})
        if arm=='challenger':
            assert [rs[t+j]['state']['possession'] for j in (9,26,40)]==[[0,2],[0,8],[0,5]]
    assert [case['arms'][p]['buttons'][0] for p in ('current','challenger')]==['6','1']
    dest=OUT/'first-defensive-step-and-two-passes.mp4'
    render_pair(src,case,('current','challenger'),('Usual response | First step right','Turnover prompt | First step back and left'),
                dest,headline='A defensive step opens two passes',mark_decision=True,post_ticks=n,show_actor=True)
    save(dest.with_suffix('.json'),dict(seed=seed,tick=t,files=paths,final_scores=[pair['current'],pair['challenger']],
         verified_states_per_side=n+6,controlled_shirts_on_receipts=[2,8,5]))


if __name__=='__main__':
    main()
