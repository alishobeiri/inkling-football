"""Run the archived football scripts with the relative paths used to record matches."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
WORK = ROOT / ".work"
SOURCE_DIRS = ("agent", "analysis", "evaluation", "experiments", "replays", "tests", "training")


def archive_paths():
    paths = {}
    for directory in SOURCE_DIRS:
        for source in (ROOT / directory).rglob("*"):
            if source.suffix not in {".py", ".mjs"}:
                continue
            relative = Path(".deps", source.name) if directory == "experiments" else Path(source.name)
            if relative in paths:
                raise ValueError(f"Two archived scripts use {relative}: {source} and {paths[relative]}")
            paths[relative] = source
    return paths


def install_copy(source, dest, staging):
    if source.is_symlink():
        target = WORK / source.resolve(strict=True).name
        if dest.is_symlink() and dest.resolve() == target:
            return
        (staging / "next").symlink_to(os.path.relpath(target, dest.parent))
    else:
        if dest.is_file() and not dest.is_symlink():
            orig, copy = source.stat(), dest.stat()
            if orig.st_size == copy.st_size and orig.st_mtime_ns == copy.st_mtime_ns:
                return
        shutil.copy2(source, staging / "next")
    (staging / "next").replace(dest)


def prepare(paths):
    (WORK / ".deps").mkdir(parents=True, exist_ok=True)
    with (WORK / ".lock").open("a") as lock, TemporaryDirectory(dir=WORK) as staging:
        fcntl.flock(lock, fcntl.LOCK_EX)
        staging = Path(staging)
        manifest = WORK / ".managed.json"
        names = sorted(str(name) for name in paths)
        previous = json.loads(manifest.read_text()) if manifest.exists() else []
        for name in set(previous).difference(names):
            relative = Path(name)
            if relative.parent in (Path("."), Path(".deps")) and relative.suffix in (".py", ".mjs"):
                (WORK / relative).unlink(missing_ok=True)
        for name, source in paths.items():
            install_copy(source, WORK / name, staging)
        (staging / "manifest").write_text(json.dumps(names))
        (staging / "manifest").replace(manifest)
        links = {WORK / name: ROOT / name for name in
                 ("runs", ".env", ".football", ".training", "environment.yml", "start-inkling.sh")}
        links[WORK / "match-15152.mp4"] = ROOT / "media" / "match-15152.mp4"
        deps = ROOT / ".deps"
        if deps.is_dir():
            links.update({WORK / ".deps" / path.name: path for path in deps.iterdir()
                          if Path(".deps", path.name) not in paths})
        for dest, source in links.items():
            if not dest.exists() and not dest.is_symlink():
                dest.symlink_to(source)


def main(args):
    if not args or args[0] in ("-h", "--help"):
        print("Usage: python run.py PATH/TO/SCRIPT.py [args] | -m MODULE [args] | --prepare")
        return
    paths = archive_paths()
    prepare(paths)
    if args == ["--prepare"]:
        print(WORK)
        return
    if not args[0].startswith("-"):
        source = (ROOT / args[0]).absolute()
        by_source = {original: WORK / name for name, original in paths.items()}
        if source in by_source:
            args[0] = str(by_source[source])
        elif Path(args[0]) not in paths:
            sys.exit(f"Unknown archived script: {args[0]}")
    search = [str(WORK), str(WORK / ".deps")]
    if os.environ.get("PYTHONPATH"):
        search.append(os.environ["PYTHONPATH"])
    os.environ["PYTHONPATH"] = os.pathsep.join(search)
    os.chdir(WORK)
    os.execv(sys.executable, [sys.executable, *args])


if __name__ == "__main__":
    main(sys.argv[1:])
