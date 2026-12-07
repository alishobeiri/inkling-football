"""Plot outcomes for distinct hard opponents and the paired tactical changes."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from fit_counterattack_exposure import OUT
from match_analysis import score_totals
from play_crowded_warning import read


def main():
    series = read(OUT / 'selected-hard-series.json')
    report = read(OUT / 'iteration-results.json')
    cohorts = [score_totals([r['score'] for r in rows]) for rows in series['cohorts'].values()]
    assert all(sum(c[k] for k in ('wins', 'draws', 'losses')) == 40 for c in cohorts)
    trials = report['full_match_trials']
    ordinary = trials['defensive_assignment']['stages']['screen']['totals']['current']
    defense = trials['defensive_assignment']['stages']['screen']['totals']['challenger']
    passing = trials['one_progressive_pass']['stages']['screen']['totals']['challenger']
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.2, 4.65), gridspec_kw={'width_ratios': [1.16, 1]})
    fig.subplots_adjust(left=.072, right=.97, bottom=.22, top=.74, wspace=.27)
    fig.text(.057, .92, 'How often Inkling wins on hard', fontsize=18, weight='bold', color='#173342')
    fig.text(.057, .846, 'Full 11v11 matches against the built-in opponent.', fontsize=11, color='#405c68')
    left.set_title('Selected player by group of 40 matches', loc='left', fontsize=11.2, weight='semibold', pad=10)
    for field, label, color in [('wins', 'Win', '#215b79'), ('clean_wins', 'Win without conceding', '#b46828')]:
        left.plot(range(1, len(cohorts)+1), [c[field]*2.5 for c in cohorts], '-o', color=color, label=label)
    left.set_xticks(range(1, len(cohorts)+1))
    left.set_xlim(.72, len(cohorts)+.28)
    left.set_ylim(0, 104)
    left.set_yticks(range(0, 101, 25), [f'{n}%' for n in range(0,101,25)])
    left.set_xlabel('Evaluation group, in study order', fontsize=9)
    left.legend(loc='lower left', fontsize=8, frameon=False)
    right.set_title('Three prompts on the same 40 opponents', loc='left', fontsize=11.2, weight='semibold', pad=10)
    for n, (label, row) in enumerate([('Selected at start', ordinary), ('Defensive roles', defense), ('One pass option', passing)]):
        y=2-n
        right.barh(y, row['wins'], height=.44, color='#d6e3e9')
        right.barh(y, row['clean_wins'], height=.44, color='#215b79')
        right.text(.7,y,str(row['clean_wins'])+' clean',va='center',color='white',fontsize=9)
        right.text(row['wins']+.45,y,str(row['wins'])+' wins',va='center',color='#214153',fontsize=9)
    right.set_yticks([2,1,0], ['Selected at start','Defensive roles','One pass option'], fontsize=8.8)
    right.set_xlim(0, 42)
    right.set_xticks(range(0, 41, 10))
    right.set_xlabel('Games won out of 40', fontsize=9)
    for ax, direction in [(left, 'y'), (right, 'x')]:
        ax.set_axisbelow(True)
        ax.grid(axis=direction, color='#e2e9ec', linewidth=.8)
        ax.tick_params(length=0, labelcolor='#304552', pad=5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.057,.055,'Each opponent appears once in the left panel. Each prompt faces the same seeds in the right panel.',fontsize=8.5,color='#48606b')
    fig.savefig(OUT/'hard-match-results.png',dpi=165,facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
