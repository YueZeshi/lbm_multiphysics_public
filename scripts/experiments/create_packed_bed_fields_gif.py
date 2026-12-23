from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a GIF from 50-second packed-bed full-field snapshots")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--duration-ms", type=int, default=1200)
    args = parser.parse_args()
    root = args.run / "visualizations"
    config=json.loads((args.run/"run_config.json").read_text(encoding="utf-8"))
    dt=float(config["dt_s"])
    milestone_steps=round(50.0/dt)
    candidates=sorted(root.glob("step_*/fields_*.png"), key=lambda p: int(p.parent.name.split("_")[-1]))
    frames=[p for p in candidates if int(p.parent.name.split("_")[-1]) % milestone_steps == 0]
    if not frames:
        raise FileNotFoundError(f"no exact 50-second milestone frames in {root}")
    images = [Image.open(path).convert("RGB") for path in frames]
    try:
        size = images[0].size
        if any(img.size != size for img in images):
            raise ValueError("field snapshot PNG dimensions differ; GIF frames must have matching sizes")
        destination = args.out or (args.run / "packed_bed_fields_every_50s.gif")
        destination.parent.mkdir(parents=True, exist_ok=True)
        images[0].save(destination, save_all=True, append_images=images[1:], duration=args.duration_ms,
                       loop=0, optimize=True, disposal=2)
    finally:
        for image in images:
            image.close()
    times=[]
    for frame in frames:
        times.append(int(frame.parent.name.split("_")[-1]))
    elapsed=(times[-1]-times[0])*dt
    print(f"GIF: {destination} ({len(frames)} frames; simulation span {elapsed:g} s, first frame {times[0]*dt:g} s, last frame {times[-1]*dt:g} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
