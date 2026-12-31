"""Round the 96 angular sampling directions exactly as in the reference NumPy build."""

from pathlib import Path
import numpy as np

angle = np.arange(96, dtype="f") * (np.pi / 48)
with (Path(__file__).resolve().parents[1] / "src/angles.rs").open("w") as f:
    print(
        "// sin and cos of j*pi/48, rounded as in page.py. See tools/angles.py.", file=f
    )
    print("pub const AZIMUTH:[(f32,f32);96]=[", file=f)
    for a, b in zip(np.sin(angle), np.cos(angle)):
        print(f"({str(a)},{str(b)}),", file=f)
    print("];", file=f)
