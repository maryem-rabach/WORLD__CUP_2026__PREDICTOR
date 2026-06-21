"""
Backtester & calibrator for the World Cup model
-----------------------------------------------
What it does, in order:
  1. Builds Elo ratings FROM SCRATCH by walking through ~49,000 real
     international matches (1872-2026) in date order.
  2. For every match in a test window, predicts win/draw/loss BEFORE seeing
     the result, then scores the prediction (log-loss + Brier score).
  3. Grid-searches the tuning constants (home advantage, draw shape) to find
     the values that forecast real matches most accurately.
  4. Compares the model to a naive baseline, prints a calibration check, and
     exports current Elo ratings for the 48 World Cup teams to paste back
     into the predictor.

Run:  python backtest.py
Needs results.csv in the same folder (the martj42 international results dataset).
"""

import csv, math
from collections import defaultdict
from datetime import date

# ----------------------------------------------------------------------------
# Load matches
# ----------------------------------------------------------------------------
def load(path="results.csv"):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["home_score"] in ("", "NA") or r["away_score"] in ("", "NA"):
                continue
            y, m, d = map(int, r["date"].split("-"))
            rows.append({
                "date": date(y, m, d),
                "home": r["home_team"], "away": r["away_team"],
                "hs": int(r["home_score"]), "as": int(r["away_score"]),
                "tourn": r["tournament"],
                "neutral": r["neutral"].strip().upper() == "TRUE",
            })
    rows.sort(key=lambda x: x["date"])
    return rows

# ----------------------------------------------------------------------------
# Elo engine (World-Football-Elo style update)
# ----------------------------------------------------------------------------
ELO_HOME_ADV = 65          # home bump used when UPDATING ratings
START = 1500

def tournament_weight(t):
    t = t.lower()
    if t == "fifa world cup":                       return 60
    if "qualification" in t:                        return 40
    if "nations league" in t:                       return 40
    if any(k in t for k in ["euro", "copa", "cup of nations",
                            "asian cup", "gold cup", "confederations"]):
        return 50
    if "friendly" in t:                             return 20
    return 30

def goal_multiplier(diff):
    diff = abs(diff)
    if diff <= 1: return 1.0
    if diff == 2: return 1.5
    return (11 + diff) / 8.0

def build_elo(rows, test_start):
    """Walk through history; collect (pre-match info) for test-window matches."""
    elo = defaultdict(lambda: START)
    test = []
    for r in rows:
        h, a = r["home"], r["away"]
        eh, ea = elo[h], elo[a]
        dr = eh - ea + (0 if r["neutral"] else ELO_HOME_ADV)
        we_h = 1.0 / (1.0 + 10 ** (-dr / 400))
        if r["hs"] > r["as"]:   w_h, outcome = 1.0, "H"
        elif r["hs"] < r["as"]: w_h, outcome = 0.0, "A"
        else:                   w_h, outcome = 0.5, "D"

        # snapshot BEFORE updating (this is what a real forecaster would know)
        if r["date"] >= test_start:
            test.append((eh, ea, r["neutral"], outcome))

        k = tournament_weight(r["tourn"]) * goal_multiplier(r["hs"] - r["as"])
        elo[h] = eh + k * (w_h - we_h)
        elo[a] = ea + k * ((1 - w_h) - (1 - we_h))
    return elo, test

# ----------------------------------------------------------------------------
# Prediction model (same one used in the predictor) + scoring
# ----------------------------------------------------------------------------
def probs(eh, ea, neutral, home_adv, draw_max, draw_width):
    dr = eh - ea + (0 if neutral else home_adv)
    we = 1.0 / (1.0 + 10 ** (-dr / 400))
    pd = draw_max * math.exp(-((dr / draw_width) ** 2))
    return (1 - pd) * we, pd, (1 - pd) * (1 - we)   # (H, D, A)

def evaluate(test, home_adv, draw_max, draw_width):
    """Return (log_loss, brier) over the test matches."""
    ll = br = 0.0
    eps = 1e-15
    for eh, ea, neutral, outcome in test:
        ph, pd, pa = probs(eh, ea, neutral, home_adv, draw_max, draw_width)
        yh, yd, ya = (outcome == "H"), (outcome == "D"), (outcome == "A")
        p_actual = ph if yh else (pd if yd else pa)
        ll += -math.log(max(p_actual, eps))
        br += (ph-yh)**2 + (pd-yd)**2 + (pa-ya)**2
    n = len(test)
    return ll/n, br/n

# ----------------------------------------------------------------------------
# Run it
# ----------------------------------------------------------------------------
def main():
    rows = load()
    print(f"Loaded {len(rows):,} matches ({rows[0]['date']} to {rows[-1]['date']})")

    test_start = date(2015, 1, 1)
    elo, test = build_elo(rows, test_start)
    print(f"Testing on {len(test):,} matches since {test_start}\n")

    # ---- baseline: always predict the overall base rates (no Elo at all) ----
    nH = sum(1 for *_ , o in test if o == "H")
    nD = sum(1 for *_ , o in test if o == "D")
    nA = len(test) - nH - nD
    bh, bd, ba = nH/len(test), nD/len(test), nA/len(test)
    base_ll = -sum(math.log(bh if o=="H" else bd if o=="D" else ba)
                   for *_ , o in test) / len(test)
    print(f"Baseline (base rates, no model):   log-loss = {base_ll:.4f}")

    # ---- grid search the three constants ----
    best = None
    for home_adv in [40, 55, 70, 85, 100]:
        for draw_max in [0.22, 0.26, 0.30, 0.34]:
            for draw_width in [200, 280, 360, 450]:
                ll, br = evaluate(test, home_adv, draw_max, draw_width)
                if best is None or ll < best[0]:
                    best = (ll, br, home_adv, draw_max, draw_width)
    ll, br, ha, dm, dw = best
    print(f"Best model found:                  log-loss = {ll:.4f}  (Brier {br:.4f})")
    print(f"  -> improvement over baseline: {100*(base_ll-ll)/base_ll:.1f}%\n")
    print("BEST CONSTANTS (paste these into the predictor):")
    print(f"  HOME_ADV   = {ha}")
    print(f"  DRAW_MAX   = {dm}")
    print(f"  DRAW_WIDTH = {dw}\n")

    # ---- calibration check: are predicted probabilities trustworthy? ----
    # bucket the home-win probability, compare predicted vs actually observed
    buckets = defaultdict(lambda: [0, 0.0])   # count, sum_predicted ; plus hits
    hits = defaultdict(int)
    for eh, ea, neutral, outcome in test:
        ph, _, _ = probs(eh, ea, neutral, ha, dm, dw)
        b = int(ph * 10)            # 0..10
        buckets[b][0] += 1
        buckets[b][1] += ph
        hits[b] += (outcome == "H")
    print("Calibration (home-win prob):  predicted vs actual")
    print(f"  {'bucket':<10}{'pred':>8}{'actual':>9}{'n':>8}")
    for b in sorted(buckets):
        cnt, psum = buckets[b]
        print(f"  {b*10:>3}-{b*10+10:<5}{psum/cnt:>8.2f}{hits[b]/cnt:>9.2f}{cnt:>8}")

    # ---- export current Elo for the 48 World Cup teams ----
    name_map = {  # dataset name -> name used in the predictor
        "United States": "USA", "Czech Republic": "Czechia",
        "Turkey": "Turkiye", "Curaçao": "Curacao", "Cape Verde": "Cabo Verde",
    }
    wc_teams = ["Mexico","South Africa","South Korea","Czech Republic","Canada",
        "Bosnia and Herzegovina","Switzerland","Qatar","Brazil","Morocco",
        "Scotland","Haiti","United States","Paraguay","Australia","Turkey",
        "Germany","Curaçao","Ivory Coast","Ecuador","Netherlands","Japan",
        "Sweden","Tunisia","Belgium","Egypt","Iran","New Zealand","Spain",
        "Cape Verde","Saudi Arabia","Uruguay","France","Senegal","Norway",
        "Iraq","Argentina","Algeria","Austria","Jordan","England","Croatia",
        "Ghana","Panama","Portugal","DR Congo","Uzbekistan","Colombia"]
    print("\nCurrent Elo for the 48 WC teams (paste into the predictor's ELO dict):")
    print("ELO = {")
    for t in sorted(wc_teams, key=lambda x: elo[x], reverse=True):
        name = name_map.get(t, t)
        print(f'    "{name}": {round(elo[t])},')
    print("}")

if __name__ == "__main__":
    main()