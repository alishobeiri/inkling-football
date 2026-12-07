"""Ask Inkling to compare the same two defensive moves in both orders without a favorite."""
from collections import Counter
from math import dist
from pathlib import Path
from random import Random
import sys

from audit_defensive_demonstrations import OUT as AUDIT, MATCHES
from compare_clean_defenses import frozen_json
from defensive_demonstration_context import messages, offer
from delivery_approach import displacement
from lead_reception import ahead, unit
from match_store import save
from measure_first_defender_action_values import OUT as VALUES
from phase_controls import prompt_keys
from play_crowded_warning import read
from player_context import KEY_TO_ACTION
from qualify_inkling import file_hash
from replay_early_midfield_cover import matched_records
from replay_first_defender_at_loss import outcomes
from replay_hard_game_choices import HORIZON
from replay_outlet_options_on_fresh_games import replay_menus
from sampling_protocol import MENU_SUFFIX, displayed_keys
from short_pass_projection import projected
from shot_preparation import metres

OUT = AUDIT/'choose-the-defensive-move-without-a-favorite'
SYSTEM = ('You control @. Defend the left goal. If you can get to the ball, challenge the carrier. '
          'If a teammate can engage sooner, cover the route between the carrier and goal. '
          'Choose the displayed button that best protects our goal.' + MENU_SUFFIX)


def case(game,tick):
    row = game['decisions'][tick]
    old = offer(game,tick,row['reply'])
    if not old:
        return
    _,original_text,_,tag = old
    s = row['state']
    me = metres(s['ours'][s['active']])
    touch = projected(s,'theirs',tag['carrier'],6)
    block = ahead(touch,unit(-54.4-touch[0],-touch[1]),3)
    model = game['features']['defend_wide_delivery']['approach_model']
    labels = {}
    ends = []
    for k in sorted(tag['options']):
        delta = displacement(s,k,6,model)
        if delta is None:
            return
        end = ahead(me,delta,1)
        ends.append(end)
        action = 'keep current movement' if k=='5' else KEY_TO_ACTION[k].replace('_',' ')
        labels[k] = f'{k}={action}, then {dist(end,touch):.1f} m from their touch and {dist(end,block):.1f} m from the block'
    if dist(*ends) < 1:
        return
    feature = dict(original=row['reply'],suggested=tag['options'],strength=tag['strength'])
    copy = dict(game,decisions=[dict(row,defensive_demonstration_context=feature)])
    compact = messages(copy,0)[1]['content']
    assert compact.endswith(original_text)
    intro = compact.removesuffix(original_text) + 'Estimated distances if held for 0.6 s. '
    orders = [list(labels),list(reversed(labels))]
    briefs = [intro+' | '.join(labels[k] for k in order) for order in orders]
    assert [list(displayed_keys(t,prompt_keys(SYSTEM))) for t in briefs] == orders
    return tick,'different reachable positions',*briefs,tag


def cases(game):
    ticks = list(range(0,len(game['decisions'])-HORIZON,8))
    Random(517265+game['seed']).shuffle(ticks)
    selected = []
    for tick in ticks:
        if all(abs(tick-v[0])>=HORIZON for v in selected) and (v:=case(game,tick)):
            selected.append(v)
        if len(selected)==2:
            break
    return sorted(selected)


def both_buttons(tag):
    return dict(first_demonstrated=tag['options'][0],second_demonstrated=tag['options'][1])


def main():
    OUT.mkdir(exist_ok=True)
    plan = read(VALUES/'design.json')
    groups = {k:plan[k] for k in ('screen','confirmation','fresh')}
    frozen_json(OUT/'design.json',dict(groups=groups,features=file_hash(MATCHES/'player/features.json'),
        system=SYSTEM,method='On eligible every-eighth-tick observations, retain the same two original native suggestions when they project at least one metre apart after 0.6 s. Hide which is preferred. Show the same field facts and each projected distance to the carrier and goal-side block. Ask Inkling in both orders. Use the agreed button when both orders select it and the ordinary Inkling reply otherwise. Sample up to two disjoint positions per fixture before reading outcomes. Play both native buttons once with identical reacting follow-up and verify each state over eight seconds. Require five consensus changes, no additional goals against or worse goal difference, plus fewer concessions or fewer box entries with no fewer stable regains, on each independent set.'))
    report = {}
    for name,blocks in groups.items():
        records = matched_records(name,blocks,OUT,__file__)
        totals = {arm:Counter() for arm in ('usual','consensus','ascending','descending')}
        usage = Counter()
        for row in records:
            picks = row['choices']
            agreed = picks['basic']==picks['valued']
            usage['same_in_both_orders'] += agreed
            choice = picks['basic'] if agreed else picks['usual']
            usage['changed_by_consensus'] += choice!=picks['usual']
            a,b = (row['arms'][picks[k]]['outcomes'] for k in ('first_demonstrated','second_demonstrated'))
            for metric in ('goals_against','their_box_entry','stable_regain_by_8s'):
                usage['buttons_differ_on_'+metric] += a[metric]!=b[metric]
            for arm,key in dict(usual=picks['usual'],consensus=choice,ascending=picks['basic'],descending=picks['valued']).items():
                totals[arm].update(row['arms'][key]['outcomes'])
        a,b = totals['usual'],totals['consensus']
        passed = (usage['changed_by_consensus']>=5 and b['goals_against']<=a['goals_against'] and
                  b['goals_for']-b['goals_against']>=a['goals_for']-a['goals_against'] and
                  (b['goals_against']<a['goals_against'] or
                   (b['their_box_entry']<a['their_box_entry'] and b['stable_regain_by_8s']>=a['stable_regain_by_8s'])))
        report[name] = dict(positions=len(records),totals=totals,usage=usage,passed=passed)
        save(OUT/'results.json',report)
        print(name,usage,a['goals_against'],b['goals_against'],passed,flush=True)
        if not passed:
            break
    save(OUT/'decision.json',dict(advance=len(report)==3 and all(v['passed'] for v in report.values())))


if __name__ == '__main__':
    if sys.argv[1:2] == ['--engine']:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,cases,(SYSTEM,SYSTEM),outcomes,extra_buttons=both_buttons)
    else:
        main()
