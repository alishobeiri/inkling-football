"""Build a separate research engine with an explicit setter for GRF's serialized gameplay RNG."""
from pathlib import Path
import shlex
import subprocess

from build_referee_touch_observer import BUILD,ROOT

DEST=ROOT/'.deps/regain-random-stream'
SOURCE=r"""
#include "main.hpp"
extern "C" int football_set_replay_stream(unsigned int seed) {
  if (!GetGame()) return 0;
  // This generator is serialized by GameContext::ProcessState. Leave the
  // scenario, physical simulation, AI, and rendering generator untouched.
  GetContext().rng.engine().seed(seed);
  return 1;
}
"""


def main():
    DEST.mkdir(exist_ok=True)
    src=DEST/'replay_stream.cpp';src.write_text(SOURCE)
    flags=[]
    for line in (BUILD/'CMakeFiles/gamelib.dir/flags.make').read_text().splitlines():
        if line.startswith(('CXX_INCLUDES =','CXX_FLAGS =','CXX_DEFINES =')):
            flags.extend(shlex.split(line.split('=',1)[1]))
    link=shlex.split((BUILD/'CMakeFiles/game.dir/link.txt').read_text().strip())
    obj=DEST/'replay_stream.o'
    subprocess.run([link[0],*flags,'-iquote',str(ROOT/'.deps/football/third_party/gfootball_engine/src'),
                    '-c',str(src),'-o',str(obj)],check=True)
    link.insert(link.index('libgamelib.a'),str(obj))
    link[link.index('-o')+1]=str(DEST/'_gameplayfootball.so')
    subprocess.run(link,cwd=BUILD,check=True)


if __name__=='__main__':
    main()
