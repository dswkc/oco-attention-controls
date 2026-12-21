"""Read-only, offline checks of frozen inputs and summary-level estimates."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "base/inputs/study"
REF = ROOT / "reference"


def verify_sources():
    # The refit protocol also hashes a regenerated 4,320-state training set.
    # This optional large output is omitted from the distribution.
    count = 0
    for folder in (STUDY, ROOT / "transfer", ROOT / "run"):
        for manifest in sorted(folder.glob("*.sha256")):
            for line in manifest.read_text(encoding="utf-8").splitlines():
                digest, name = line.split()
                path = folder / name
                if path == STUDY / "states.npz" and not path.exists():
                    continue
                actual = hashlib.sha256(path.read_bytes()).hexdigest()
                if actual != digest:
                    raise ValueError(f"Hash mismatch for {path.relative_to(ROOT)}")
                count += 1
    print(f"Checked {count} source and input digests from the study protocols.")


def verify_primary():
    read = lambda key: pd.read_csv(REF / f"primary_{key}.csv", float_precision="round_trip")
    summary, functions, paired = map(read, ["summary", "function", "paired"])
    draws = np.random.default_rng(20261221).integers(0, 24, (10000, 24))
    for budget in (300, 1200):
        df = functions.query("budget == @budget")
        scores = df.pivot(index="fid", columns="method", values="success")
        assert scores.shape == (24, 15) and list(scores.index) == list(range(1, 25))
        counts = (scores * 45).round().astype(int)
        np.testing.assert_allclose(scores * 45, counts, atol=1e-10)
        assert counts.ge(0).all().all() and counts.le(45).all().all()
        table = summary.query("budget == @budget").set_index("method")
        np.testing.assert_array_equal(counts.sum(), table.loc[scores.columns, "hits"])
        for metric in ("success", "calls", "residual"):
            np.testing.assert_allclose(df.groupby("method")[metric].mean(), table.loc[scores.columns, metric])
        print(f"\n{budget} evaluations, 1,080 matched starts per method")
        print(table[["hits", "success", "calls", "residual"]].round(5).to_string())
        pairs = paired.query("budget == @budget and metric == 'success'")
        assert len(pairs) == 21
        for row in pairs.itertuples():
            difference = (scores[row.method] - scores[row.base]).to_numpy()
            low, high = np.percentile(difference[draws].mean(axis=1), [2.5, 97.5])
            np.testing.assert_allclose([difference.mean(), low, high],
                                       [row.diff, row.lo, row.hi], atol=1e-12)
        print(f"Recomputed {len(pairs)} paired function-block intervals.")
        if budget == 300:
            print("Additional sensitivity analysis: leave one function out.")
            print("Direct minus control, percentage points over 1,035 remaining starts.")
            for control in ("OCO", "Shared", "Permuted", "Rank", "CMAES_auto"):
                delta = counts["Direct"] - counts[control]
                loo = 100 * (delta.sum() - delta) / (23 * 45)
                print(f"{control:12s}  {loo.min():+.2f} to {loo.max():+.2f}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O so validation checks remain enabled.")
    verify_sources()
    verify_primary()
