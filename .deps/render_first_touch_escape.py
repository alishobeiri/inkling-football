"""Show the first changed touch from a pair of actual full-game agents."""
from bootstrap_support_role import wait
from finish_ground_outlet_matches import state_hash
from match_store import load_match,save
from play_crowded_warning import read
from play_first_touch_escape_lane import ROOT_TRIAL
from player_context import KEY_TO_ACTION
from render_receiver_place_decision import render_pair


def lost(rows):
    initial=rows[0]['state']
    for i,r in enumerate(rows[1:],1):
        s=r['state']
        if s['mode']!='normal' or s['score']!=initial['score']:return
        if s['possession'][0]==1:return i if s['ball'][0]<0 else None


def main():
    wait(ROOT_TRIAL/'screen.json')
    examples={}
    for pair in sorted(read(ROOT_TRIAL/'screen.json')['pairs'],key=lambda r:r['seed']):
        t,seed=pair['first'],pair['seed']
        if t is None or t<5 or t>2940:continue
        paths=[next(ROOT_TRIAL.glob(f'screen-*/{arm}/match-{seed}.json')) for arm in ('current','challenger')]
        spans=[load_match(p)['decisions'][t:t+56] for p in paths]
        a,b=[lost(rs[:51]) for rs in spans]
        if (a is None)==(b is None):continue
        name='turn-keeps-possession' if a is not None else 'turn-loses-possession'
        if name in examples:continue
        detail=spans[1][0]['first_touch_escape_lane'];assert detail['turn']==spans[1][0]['reply']
        end=min(54,(a or b)+12)
        arms={arm:dict(buttons=''.join(r['reply'] for r in rs),
                  checks={str(i):state_hash(r['state']) for i,r in enumerate(rs)})
              for arm,rs in zip(('current','turn'),spans)}
        target=ROOT_TRIAL/(name+'.mp4')
        heading=KEY_TO_ACTION[detail['turn']].replace('_',' ')
        render_pair(paths[0],dict(seed=seed,tick=t,arms=arms),('current','turn'),
              ('Current player','Inkling chooses a turn'),target,
              headline=f"@ #{detail['actor']} receives under pressure and can turn {heading}",
              mark_decision=True,post_ticks=end,decision_label='FIRST DIFFERENT BUTTON')
        examples[name]=dict(seed=seed,tick=t,own_half_loss_ticks=[a,b],full_time=[pair['current'],pair['challenger']],video=target.name)
        if len(examples)==2:break
    save(ROOT_TRIAL/'first-touch-replays.json',dict(clips=examples,
        selection='First different button between actual players from identical kickoffs. For each direction of effect, select the lowest-numbered seed where only one player lost possession in our half within five seconds.'))


if __name__=='__main__':main()
