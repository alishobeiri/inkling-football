"""Entry point for the recording worker. The sampler is shared with decision replays."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hosted_inkling import main

if __name__ == "__main__":
    main()
