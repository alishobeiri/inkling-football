"""Render one checked pass/carry fork with the same reactive player until the final whistle."""
from hashlib import sha256

from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from finish_own_half_outlet_returns import OUT, PASS
from football_loop import state
from match_store import load_match, save
from play_crowded_warning import read
from render_receiver_place_decision import render_pair


def main():
    seed=161912132
    path=next(PASS.glob(f'screen-*/challenger/match-{seed}.json'))
    assert any(r['seed']==seed and r['verified_decisions']==3001 for r in read(path.parent/'verified-decisions.json'))
    game=load_match(path)
    rows=game['decisions']
    record=read(OUT/'screen'/f'seed-{seed}.json')['records'][0]
    at=record['tick']
    arms={}
    events={}
    first_buttons={}
    with simulator_slot():
        env,keys,ids=setup(game,path)
        try:
            raw=env.reset()[0]
            for row in rows[:at]:
                raw=env.step(ids[row['action']])[0][0]
            assert state(raw,12,game['features'])==rows[at]['state']
            same=env.get_state()
            sequences={'usual':record['usual_branch_buttons'],'accepted':''.join(r['reply'] for r in rows[at:])}
            for arm,buttons in sequences.items():
                env.set_state(same)
                raw=env.unwrapped.observation()[0]
                checks={}
                digest=sha256()
                observed=[]
                for j,k in enumerate(buttons):
                    before=state(raw,12,game['features'])
                    checks[str(j)]=state_hash(before)
                    if arm=='accepted':
                        assert before==rows[at+j]['state']
                    obs,_,done,_=env.step(ids[keys[k]])
                    raw=obs[0]
                    after=state(raw,12,game['features'])
                    digest.update(bytes.fromhex(state_hash(after)))
                    if after['possession']!=before['possession'] or after['score']!=before['score']:
                        observed.append(dict(age=j+1,possession=after['possession'],score=after['score']))
                    assert bool(done)==(j+1==len(buttons))
                assert after['score']==record[arm]
                if arm=='usual':
                    assert digest.hexdigest()==record['state_digest']
                arms[arm]=dict(checks=checks,buttons=buttons)
                events[arm]=observed
                first_buttons[arm]=keys[buttons[0]]
        finally:
            env.close()
    assert first_buttons==dict(usual='sprint',accepted='short_pass')
    goal=next(e['age'] for e in events['accepted'] if e['score'][0]>record['score_at_choice'][0])
    dest=OUT/'sprint-or-pass-when-leading.mp4'
    render_pair(path,dict(seed=seed,tick=at,arms=arms),('usual','accepted'),
                ('Keep sprinting','Play the short pass'),dest,
                headline='Leading 1-0. What happens if #6 releases the ball?',mark_decision=True,
                post_ticks=min(goal+6,len(arms['accepted']['buttons'])-1),decision_label='DECISION')
    save(dest.with_suffix('.json'),dict(seed=seed,decision=at,first_buttons=first_buttons,goal_seconds=goal/10,
         final={k:record[k] for k in arms},events=events,selection='Illustrative measured fork with a short pass '
         'and a goal before the whistle. Both runs start from the same position and resume the same reacting '
         'policy after the single different button.'))


if __name__=='__main__':
    main()
