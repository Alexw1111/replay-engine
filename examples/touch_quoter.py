"""A minimal Python strategy on synthetic data: bid one tick under each venue's own best bid, on both sides, and
lean away from inventory. Run from the repository root after `cargo build --release`:

    python examples/touch_quoter.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
import replay_engine as RE  # noqa: E402

TICK, SIZE, MAX_NET = 0.01, 20.0, 60.0


class TouchQuoter(RE.Strategy):
    def bind(self, ctx) -> None:
        super().bind(ctx)
        a = ctx.a
        self.top = [[a["pf_px0"][:, 0], a["pf_px1"][:, 0]], [a["pm_px0"][:, 0], a["pm_px1"][:, 0]]]

    def side(self, e, v, k, t):
        row = int(e.row[v])
        best = float(self.top[v][k][row])
        net = (e.pos[0, 0] - e.pos[0, 1]) + (e.pos[1, 0] - e.pos[1, 1])   # signed YES shares over both venues
        adding = net > 0 if k == 0 else net < 0
        want = best - TICK * (2 if adding else 1)
        if abs(net) >= MAX_NET and adding:
            want = 0.0                                                    # full: quote the reducing side only
        if e.rest[v, k]:
            return RE.KEEP if abs(e.b[v, k] - want) < 1e-9 else RE.cancel()
        return RE.place(round(want, 4), SIZE) if want >= TICK else RE.KEEP


def synthetic_round(seed: int = 7, minutes: int = 30):
    """Two books of one binary market around a random-walk fair value, with random prints against the bids."""
    rng = np.random.default_rng(seed)
    n = minutes * 60 * 4                                                  # one book row per 250 ms
    t = np.arange(n, dtype=np.int64) * 250
    fair = np.clip(0.5 + np.cumsum(rng.normal(0.0, 0.0015, n)), 0.1, 0.9)
    arrays = {}
    for pre, noise in (("pf", 0.004), ("pm", 0.002)):
        mid = fair + rng.normal(0.0, noise, n)
        yes_bid = np.floor((mid - 0.005) / TICK) * TICK
        no_bid = np.floor((1.0 - mid - 0.005) / TICK) * TICK
        lv = np.arange(5) * TICK                                          # 5 levels per side, best first
        arrays[f"{pre}_t"] = t
        arrays[f"{pre}_px0"] = np.round(yes_bid[:, None] - lv, 4)
        arrays[f"{pre}_px1"] = np.round(no_bid[:, None] - lv, 4)
        arrays[f"{pre}_sz0"] = rng.uniform(50, 400, (n, 5))
        arrays[f"{pre}_sz1"] = rng.uniform(50, 400, (n, 5))
        # prints: time, the side whose bids they hit, price, size
        m = n // 6
        j = np.sort(rng.choice(n - 1, m, replace=False))
        k = rng.integers(0, 2, m)
        px = np.where(k == 0, arrays[f"{pre}_px0"][j, 0], arrays[f"{pre}_px1"][j, 0]) - TICK * rng.integers(0, 3, m)
        tp, tk = ("pf_pt", "pf_pk") if pre == "pf" else ("pm_tt", "pm_tk")
        tx, tq = ("pf_pxp", "pf_pq") if pre == "pf" else ("pm_tpx", "pm_tsz")
        arrays[tp], arrays[tk], arrays[tx], arrays[tq] = t[j] + 100, k, np.round(px, 4), rng.uniform(5, 80, m)
    bid, ask = arrays["pm_px0"][:, 0], 1.0 - arrays["pm_px1"][:, 0]      # venue 1's YES mid is the fair value
    arrays["fyes"], arrays["fspr"] = (bid + ask) / 2, ask - bid
    arrays["pf_dec_t"] = arrays["pm_dec_t"] = t[::4]                      # a decision per venue every second
    params = dict(RE.DEFAULTS, tick=TICK, lo_t=0, hi_t=int(t[-1]) - 60_000, pf_local_see=60, pm_see=160,
                  pf_see=200, pm_local_see=20)
    return params, arrays, fair


if __name__ == "__main__":
    params, arrays, fair = synthetic_round()
    pf, pm, stat = RE.run(TouchQuoter(), params, arrays)
    settle = 1.0 if fair[-1] > 0.5 else 0.0
    pnl = sum(f * ((settle if k == 0 else 1.0 - settle) - px) for fills in (pf, pm) for _, k, px, f, _ in fills)
    print(f"fills: venue 0 {len(pf)}, venue 1 {len(pm)}; settles {'YES' if settle else 'NO'}; P&L {pnl:+.2f}")
    print(stat)
