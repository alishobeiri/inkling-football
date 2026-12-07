"""Render the football archive and the completed paired Hard experiments on their respective clocks."""
from datetime import datetime
from math import ceil
import json
from pathlib import Path
from shutil import copyfile
from subprocess import run
import sys
from tempfile import TemporaryDirectory
from xml.sax.saxutils import escape

from match_store import save
from plot_all_match_history import DEST, ROOT, TZ, collect
from plot_football_difficulty_phases import phase_svg, publish


DATA = DEST/"full-match-timeline-data.json"
STUDY = ROOT/"runs/hard-evals/defender-trailing-ball-v1"
DARK, MUTED = "#183747", "#536b76"
LEFT, RIGHT = 80, 1072


def cohorts():
    points = []
    for path in STUDY.glob("full-matches-*/scorecard.json"):
        card = json.loads(path.read_text())
        name = path.parent.name.removeprefix("full-matches-")
        n = card["matches"]
        totals = card["totals"]
        assert all(sum(a[k] for k in ("wins","draws","losses"))==n for a in totals.values())
        points.append(dict(name=name,time=path.stat().st_mtime,matches=n,totals=totals,
                           fresh=name.endswith("-confirmation"),path=str(path.relative_to(ROOT))))
    direct=STUDY.parent/"compare-box-entry-movements-v1"
    path=direct/"scorecard.json"
    if path.is_file():
        for phase,card in json.loads(path.read_text())["stages"].items():
            finish=max(Path(p["traces"]["challenger"]).stat().st_mtime for p in card["pairs"])
            points.append(dict(name="compare-box-entry-movements-"+phase,time=finish,matches=card["matches"],
                               totals=card["totals"],fresh=phase=="confirmation",path=str(path.relative_to(ROOT))))
    separate=direct/"separate-scorecard.json"
    if separate.is_file():
        card=json.loads(separate.read_text())
        points.append(dict(name="compare-box-entry-movements-archive",time=separate.stat().st_mtime,
                           matches=card["matches"],totals=card["totals"],fresh=False,path=str(separate.relative_to(ROOT))))
    return sorted(points, key=lambda c:(c["time"],c["name"]))


def rolling(rows, window=100):
    result = []
    totals = [0]*4
    for i, r in enumerate(rows):
        for sign, game in [(1,r)]+([(-1,rows[i-window])] if i>=window else []):
            a,b = game["score"]
            for j, value in enumerate((a>b,a>b==0,a,b)):
                totals[j] += sign*value
        if i+1 >= window:
            result.append((r["time"],*[v/window for v in totals]))
    return result


def render(phases, trials):
    # Embed the phase chart itself so both published views exclude precisely the same early games.
    upper = phase_svg(phases, ("win", "clean"))
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="1050">',
             '<rect width="100%" height="100%" fill="white"/>',upper,
             '<g font-family="Arial, sans-serif">']
    def label(x,y,s,size=14,color=MUTED,anchor="start",bold=False):
        parts.append(f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" text-anchor="{anchor}" font-size="{size}" font-weight="{700 if bold else 400}">{escape(s)}</text>')
    def line(x1,y1,x2,y2,color,width=1):
        parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}"/>')
    def x(i):
        return LEFT+(RIGHT-LEFT)*i/max(1,len(trials)-1)
    def difference(c,metric):
        a,b=(c["totals"][k][metric] for k in ("current","challenger"))
        return 100*(b-a)/c["matches"]
    cap=max(10,10*ceil(max(abs(difference(c,k)) for c in trials for k in ("wins","clean_wins"))/10))
    line(48,654,1080,654,"#dbe3e7")
    label(48,695,"How each new tactic changed Hard results",26,DARK,bold=True)
    label(49,722,f'{len(trials)} paired tests in completion order. Each compares two players from the same 40 or 60 kickoffs.',16)
    label(49,746,"Above zero favors the new tactic. Diamonds mark tests on fresh kickoffs.",14)
    for metric,title,center in (("wins","Win rate",820),("clean_wins","Clean-win rate",938)):
        label(49,center-43,title,17,DARK,bold=True)
        def y(v):
            return center-32*v/cap
        for value in (-cap,0,cap):
            line(LEFT,y(value),RIGHT,y(value),"#98a8af" if value==0 else "#e2e7e9")
            label(LEFT-9,y(value)+4,f"{value:+d}" if value else "0",12,anchor="end")
        for i,c in enumerate(trials):
            px,py=x(i),y(difference(c,metric))
            color="#a64926"
            line(px,center,px,py,color,1.5)
            if c["fresh"]:
                parts.append(f'<path d="M {px:.1f} {py-5:.1f} l 5 5 -5 5 -5 -5 z" fill="{color}"/>')
            else:
                parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.3" fill="{color}"/>')
    for i in sorted({0,len(trials)//3,2*len(trials)//3,len(trials)-1}):
        label(x(i),996,datetime.fromtimestamp(trials[i]["time"],TZ).strftime("%b %-d, %-I:%M %p"),13,
              anchor="start" if i==0 else "end" if i==len(trials)-1 else "middle")
    label(49,1029,"Differences are in percentage points. Development kickoffs recur across tests. Times are Pacific.",14)
    parts.append("</g></svg>")
    with TemporaryDirectory() as tmp:
        svg=Path(tmp)/"chart.svg"
        svg.write_text("\n".join(parts))
        run(["rsvg-convert","--zoom","1.5","-o",str(DEST/"archive-and-paired-hard-experiments.png"),str(svg)],check=True)


def main():
    if "--refresh" in sys.argv or not DATA.exists():
        games,excluded,_=collect()
        save(DATA,dict(as_of=datetime.now(TZ).isoformat(timespec="seconds"),
                       rows=[g for g in games if g["level"]!="Academy"],excluded=excluded))
    data=json.loads(DATA.read_text())
    trials=cohorts()
    phases=publish(data["rows"])
    render(phases,trials)
    final=rolling(data["rows"][-100:])[-1]
    copyfile(DEST/"win-rate-by-evaluation-phase.png",DEST/"win-and-clean-win-over-time.png")
    save(DEST/"hard-trials-over-time.json",dict(cohorts=trials,latest_archive_window=final))
    print(len(data["rows"]),len(trials),final,trials[-1]["name"])


if __name__=="__main__":
    main()
