"""Show the opening benchmark and the subsequent per-difficulty match history."""
from collections import defaultdict
from datetime import datetime, timedelta
from math import ceil
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
from xml.sax.saxutils import escape

from match_store import save
from plot_all_match_history import DEST, TZ


LEVELS = ("Easy", "Medium", "Hard")
COLORS = {"Easy": "#007c61", "Medium": "#2266aa", "Hard": "#b04a24"}
INK, MUTED, GRID = "#192e3e", "#4d616e", "#dbe3e7"
LEFT, BREAK, MAIN, RIGHT = 82, 248, 285, 1080


def stats(rows):
    scores = [r["score"] for r in rows]
    n = len(rows)
    return dict(n=n, time=sum(r["time"] for r in rows)/n,
                win=sum(a>b for a,b in scores)/n, clean=sum(a>b==0 for a,b in scores)/n,
                gf=sum(a for a,b in scores)/n, ga=sum(b for a,b in scores)/n)


def phases(rows):
    easy = [r for r in rows if Path(r["source"]).parent.as_posix()=="runs/difficulty-benchmark/easy"]
    pilot = [r for r in rows if Path(r["source"]).parent.as_posix()=="runs/difficulty-benchmark/hard"]
    end_opening = max(r["time"] for r in easy+pilot)
    start = {k:next(r["time"] for r in rows if r["level"]==k and r["time"]>end_opening)
             for k in ("Medium","Hard")}
    start["Easy"] = easy[0]["time"]
    groups = defaultdict(list)
    omitted = 0
    for r in rows:
        k = r["level"]
        if k=="Medium" and r["time"]<start[k]:
            omitted += 1
        elif r["time"]>end_opening:
            when = datetime.fromtimestamp(r["time"],TZ)
            bucket = when.replace(hour=when.hour//6*6,minute=0,second=0,microsecond=0)
            groups[k,bucket.timestamp()].append(r)
    # All completed games must appear exactly once or be explicitly removed as early Medium.
    points = {k:[dict(bucket=t,**stats(g)) for (level,t),g in sorted(groups.items()) if level==k] for k in LEVELS}
    assert omitted+len(easy)+len(pilot)+sum(p["n"] for series in points.values() for p in series)==len(rows)
    last_medium = max(r["time"] for r in rows if r["level"]=="Medium")
    return dict(starts=start,pilot_start=pilot[0]["time"],early_medium_excluded=omitted,
                opening={"Easy":stats(easy),"Hard":stats(pilot)},points=points,
                hard_only=next(r["time"] for r in rows if r["time"]>last_medium
                               and r["level"]=="Hard"),last=rows[-1]["time"])


def phase_svg(d, metrics):
    rates = metrics[0]=="win"
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="650">',
             '<rect width="100%" height="100%" fill="white"/><g font-family="Arial, sans-serif">']
    def text(x,y,s,size=15,color=INK,bold=False,anchor="start"):
        parts.append(f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}" text-anchor="{anchor}" font-size="{size}" font-weight="{700 if bold else 400}">{escape(s)}</text>')
    def line(x1,y1,x2,y2,color=GRID,width=1,dash=""):
        parts.append(f'<line x1="{x1:.2f}" x2="{x2:.2f}" y1="{y1:.2f}" y2="{y2:.2f}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>')
    def dot(x,y,color,r=4):
        parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}" stroke="white" stroke-width="1.25"/>')
    def rect(x,y,w,h,color):
        parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{color}"/>')
    def clock(t):
        return datetime.fromtimestamp(t,TZ).strftime("%b %-d, %-I:%M %p")
    medium = d["starts"]["Medium"]
    end = d["last"]
    x = lambda t: MAIN+(RIGHT-MAIN)*(t-medium)/(end-medium)
    title = "Win rate by opponent difficulty" if rates else "Goals per game by opponent difficulty"
    text(48,49,title,34,bold=True)
    text(49,80,"Inkling Mini 2  ·  Full 11v11 matches  ·  Six-hour averages within each difficulty",17,MUTED)
    for i,k in enumerate(LEVELS):
        dot(56+i*112,111,COLORS[k],5.5)
        text(68+i*112,116,k,15,bold=True)
    left_x = {"Easy":108,"Hard":198}
    hard_x = x(d["starts"]["Hard"])
    only_x = x(d["hard_only"])
    for where, top, bottom, col in (
        (left_x["Easy"],"Easy starts",datetime.fromtimestamp(d["starts"]["Easy"],TZ).strftime("%-I:%M %p"),COLORS["Easy"]),
        (left_x["Hard"],"Hard preview",datetime.fromtimestamp(d["pilot_start"],TZ).strftime("%-I:%M %p"),COLORS["Hard"]),
        (MAIN,"Medium starts",clock(medium),COLORS["Medium"]),
        (hard_x,"Hard runs start",clock(d["starts"]["Hard"]),COLORS["Hard"]),
        (only_x,"Hard only",clock(d["hard_only"]),MUTED)):
        align = "middle" if where < MAIN else "start"
        pad = 0 if where < MAIN else 4
        text(where+pad,151,top,14,col,True,align)
        text(where+pad,171,bottom,12,MUTED,anchor=align)
    labels = {"win":"Wins","clean":"Clean wins","gf":"Goals scored","ga":"Goals conceded"}
    for index,(field,top,bottom) in enumerate(zip(metrics,(225,423),(340,538),strict=True)):
        text(48,top-20,labels[field],21,bold=True)
        if field=="clean":
            text(173,top-20,"Victory with zero goals conceded",14,MUTED)
        high = 1 if rates else max(1,ceil(max(p[field] for ps in [list(d["opening"].values()),*d["points"].values()] for p in ps)))
        y = lambda value: bottom-value/high*(bottom-top)
        rect(LEFT,top,BREAK-LEFT,bottom-top,"#f4f7f8")
        ticks = (0,.5,1) if rates else list(range(0,high+1,1 if high<=4 else 2))
        for value in ticks:
            for a,b in ((LEFT,BREAK),(MAIN,RIGHT)):
                line(a,y(value),b,y(value))
            text(LEFT-9,y(value)+4,f"{value:.0%}" if rates else str(value),13,MUTED,anchor="end")
        for where,col in [(left_x["Easy"],COLORS["Easy"]),(left_x["Hard"],COLORS["Hard"]),
                          (MAIN,COLORS["Medium"]),(hard_x,COLORS["Hard"]),(only_x,"#70808c")]:
            line(where,top-6,where,bottom,col,1,"3 4")
        for k,record in d["opening"].items():
            px,py=left_x[k],y(record[field])
            dot(px,py,COLORS[k],5.5)
            text(px+9,py+5,f'{record[field]:.0%}' if rates else f'{record[field]:.1f}',13,COLORS[k],True)
        for k,series in d["points"].items():
            previous=None
            for p in series:
                px,py=x(p["time"]),y(p[field])
                if previous and p["bucket"]-previous["bucket"]<=6*3600:
                    line(x(previous["time"]),y(previous[field]),px,py,COLORS[k],2.6)
                dot(px,py,COLORS[k],4)
                previous=p
            if rates and k=="Hard" and previous and previous["n"]<=100:
                n=previous["n"]
                text(x(previous["time"])-3,y(previous[field])+19,f"{round(n*previous[field])}/{n}",
                     13,COLORS[k],True,"end")
        if index==1:
            text((LEFT+BREAK)/2,bottom+23,"Dec 1 benchmark",14,MUTED,True,"middle")
            for i in range(1,(datetime.fromtimestamp(end,TZ).date()-datetime.fromtimestamp(medium,TZ).date()).days+1):
                day=datetime.fromtimestamp(medium,TZ).replace(hour=0,minute=0,second=0,microsecond=0)+timedelta(days=i)
                text(x(day.timestamp()),bottom+23,day.strftime("%b %-d"),14,MUTED,anchor="middle")
            for a in (-4,2):
                line((BREAK+MAIN)/2+a-3,bottom+3,(BREAK+MAIN)/2+a+3,bottom-5,MUTED,1.4)
    n=d["early_medium_excluded"]
    text(49,600,f"The opening benchmark included {d['opening']['Easy']['n']} Easy and {d['opening']['Hard']['n']} Hard games. The main timeline begins after that benchmark. Times are Pacific.",15,MUTED)
    latest_n = d["points"]["Hard"][-1]["n"]
    text(49,624,f"Excluded {n:,} early Medium games. Dots include completed games across policy versions. The latest Hard dot has {latest_n:,} games.",14,MUTED)
    parts.append("</g></svg>")
    return "\n".join(parts)


def render(d, metrics, out):
    with TemporaryDirectory() as tmp:
        src=Path(tmp)/"figure.svg"
        src.write_text(phase_svg(d, metrics))
        run(["rsvg-convert","--zoom","1.5","-o",str(out),str(src)],check=True)


def publish(rows):
    d=phases(rows)
    render(d,("win","clean"),DEST/"win-rate-by-evaluation-phase.png")
    render(d,("gf","ga"),DEST/"goals-by-evaluation-phase.png")
    save(DEST/"difficulty-phase-timeline.json",d)
    return d


if __name__=="__main__":
    import json
    publish(json.loads((DEST/"full-match-timeline-data.json").read_text())["rows"])
