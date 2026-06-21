"""
2026 World Cup winner predictor  --  FINAL calibrated version
=============================================================
Everything wired together:
  * Elo ratings built from ~49,000 real matches (via backtest.py)
  * all 36 group-stage results played so far (through June 20, 2026)
  * tuning constants fitted by backtesting (16.5% better than baseline,
    and well-calibrated: a predicted 60% really happens ~60% of the time)

To keep it current: add new scores to RESULTS as matches finish, re-run.
To refresh ratings/constants later: re-run backtest.py and paste its output here.
"""

import random
from collections import defaultdict

# ----------------------------------------------------------------------------
# 1. ELO RATINGS  --  built from real history by backtest.py
# ----------------------------------------------------------------------------
ELO = {
    "Argentina": 2196, "Spain": 2183, "France": 2139, "England": 2118,
    "Colombia": 2074, "Brazil": 2063, "Germany": 2040, "Netherlands": 2040,
    "Portugal": 2021, "Morocco": 2018, "Japan": 2014, "Mexico": 2005,
    "Norway": 1995, "Switzerland": 1950, "Ecuador": 1948, "Uruguay": 1946,
    "USA": 1946, "Belgium": 1940, "Croatia": 1936, "Austria": 1921,
    "Australia": 1910, "Canada": 1894, "Paraguay": 1892, "South Korea": 1887,
    "Senegal": 1884, "Iran": 1881, "Turkiye": 1879, "Algeria": 1864,
    "Scotland": 1848, "Ivory Coast": 1843, "Egypt": 1818, "Uzbekistan": 1805,
    "Panama": 1798, "Sweden": 1794, "DR Congo": 1777, "Czechia": 1771,
    "Jordan": 1742, "New Zealand": 1734, "Saudi Arabia": 1717, "Iraq": 1716,
    "Cabo Verde": 1675, "Ghana": 1669, "South Africa": 1668, "Tunisia": 1666,
    "Haiti": 1665, "Bosnia and Herzegovina": 1657, "Curacao": 1615, "Qatar": 1588,
}
DEFAULT_ELO = 1600

# Host home-field bump. Backtesting put full home advantage at ~100 Elo;
# World Cup host advantage is weaker than club home advantage, so discounted.
HOSTS = {"USA": 75, "Canada": 75, "Mexico": 80}

# ----------------------------------------------------------------------------
# 2. TUNING CONSTANTS  --  fitted by backtest.py
# ----------------------------------------------------------------------------
DRAW_MAX, DRAW_WIDTH = 0.30, 450

# ----------------------------------------------------------------------------
# 3. GROUPS
# ----------------------------------------------------------------------------
GROUPS = {
    "A": ["Mexico", "South Africa", "South Korea", "Czechia"],
    "B": ["Canada", "Bosnia and Herzegovina", "Switzerland", "Qatar"],
    "C": ["Brazil", "Morocco", "Scotland", "Haiti"],
    "D": ["USA", "Paraguay", "Australia", "Turkiye"],
    "E": ["Germany", "Curacao", "Ivory Coast", "Ecuador"],
    "F": ["Netherlands", "Japan", "Sweden", "Tunisia"],
    "G": ["Belgium", "Egypt", "Iran", "New Zealand"],
    "H": ["Spain", "Cabo Verde", "Saudi Arabia", "Uruguay"],
    "I": ["France", "Senegal", "Norway", "Iraq"],
    "J": ["Argentina", "Algeria", "Austria", "Jordan"],
    "K": ["England", "Croatia", "Ghana", "Panama"],
    "L": ["Portugal", "DR Congo", "Uzbekistan", "Colombia"],
}

# ----------------------------------------------------------------------------
# 4. RESULTS PLAYED SO FAR  --  all 36 games through June 20, 2026
#    (home, away): (home_goals, away_goals).  Add new scores here & re-run.
# ----------------------------------------------------------------------------
RESULTS = {
    # Group A
    ("Mexico", "South Africa"): (2, 0), ("South Korea", "Czechia"): (2, 1),
    ("Czechia", "South Africa"): (1, 1), ("Mexico", "South Korea"): (1, 0),
    # Group B
    ("Canada", "Bosnia and Herzegovina"): (1, 1), ("Qatar", "Switzerland"): (1, 1),
    ("Switzerland", "Bosnia and Herzegovina"): (4, 1), ("Canada", "Qatar"): (6, 0),
    # Group C
    ("Brazil", "Morocco"): (1, 1), ("Scotland", "Haiti"): (1, 0),
    ("Morocco", "Scotland"): (1, 0), ("Brazil", "Haiti"): (3, 0),
    # Group D
    ("USA", "Paraguay"): (4, 1), ("Australia", "Turkiye"): (2, 0),
    ("USA", "Australia"): (2, 0), ("Paraguay", "Turkiye"): (1, 0),
    # Group E
    ("Germany", "Curacao"): (7, 1), ("Ivory Coast", "Ecuador"): (1, 0),
    ("Germany", "Ivory Coast"): (2, 1), ("Ecuador", "Curacao"): (0, 0),
    # Group F
    ("Netherlands", "Japan"): (2, 2), ("Sweden", "Tunisia"): (5, 1),
    ("Netherlands", "Sweden"): (5, 1), ("Japan", "Tunisia"): (4, 0),
    # Group G  (matchday 1)
    ("Belgium", "Egypt"): (1, 1), ("Iran", "New Zealand"): (2, 2),
    # Group H  (matchday 1)
    ("Spain", "Cabo Verde"): (0, 0), ("Saudi Arabia", "Uruguay"): (1, 1),
    # Group I  (matchday 1)
    ("France", "Senegal"): (3, 1), ("Norway", "Iraq"): (4, 1),
    # Group J  (matchday 1)
    ("Argentina", "Algeria"): (3, 0), ("Austria", "Jordan"): (3, 1),
    # Group K  (matchday 1)
    ("England", "Croatia"): (4, 2), ("Ghana", "Panama"): (1, 0),
    # Group L  (matchday 1)
    ("Portugal", "DR Congo"): (1, 1), ("Colombia", "Uzbekistan"): (3, 1),
}

def played(a, b):
    if (a, b) in RESULTS: return RESULTS[(a, b)]
    if (b, a) in RESULTS:
        gb, ga = RESULTS[(b, a)]; return (ga, gb)
    return None

# ----------------------------------------------------------------------------
# 5. MATCH MODEL
# ----------------------------------------------------------------------------
def elo(t):
    return ELO.get(t, DEFAULT_ELO) + HOSTS.get(t, 0)

def match_probs(a, b):
    dr = elo(a) - elo(b)
    we = 1.0 / (1.0 + 10 ** (-dr / 400))
    pd = DRAW_MAX * pow(2.71828, -((dr / DRAW_WIDTH) ** 2))
    return (1 - pd) * we, pd, (1 - pd) * (1 - we)

def knockout_winner(a, b):
    p_a = 1.0 / (1.0 + 10 ** (-(elo(a) - elo(b)) / 400))
    return a if random.random() < p_a else b

# ----------------------------------------------------------------------------
# 6. GROUP STAGE
# ----------------------------------------------------------------------------
def simulate_group(teams):
    pts, gd = defaultdict(int), defaultdict(int)
    for i in range(len(teams)):
        for j in range(i + 1, len(teams)):
            a, b = teams[i], teams[j]
            res = played(a, b)
            if res is not None:
                ga, gb = res
            else:
                pa, pd_, pb = match_probs(a, b)
                r = random.random()
                if r < pa:        ga, gb = 1, 0
                elif r < pa+pd_:  ga, gb = 0, 0
                else:             ga, gb = 0, 1
            if ga > gb:   pts[a] += 3
            elif ga < gb: pts[b] += 3
            else:         pts[a] += 1; pts[b] += 1
            gd[a] += ga - gb; gd[b] += gb - ga
    ranked = sorted(teams, key=lambda t: (pts[t], gd[t], elo(t)), reverse=True)
    return ranked, pts, gd

# ----------------------------------------------------------------------------
# 7. ONE FULL TOURNAMENT
# ----------------------------------------------------------------------------
def simulate_tournament():
    firsts, seconds, thirds, third_score = {}, {}, {}, {}
    for g, teams in GROUPS.items():
        ranked, pts, gd = simulate_group(teams)
        firsts[g], seconds[g], thirds[g] = ranked[0], ranked[1], ranked[2]
        third_score[g] = (pts[ranked[2]], gd[ranked[2]], elo(ranked[2]))
    best8 = sorted(third_score, key=lambda g: third_score[g], reverse=True)[:8]
    qualifiers = ([firsts[g] for g in GROUPS] + [seconds[g] for g in GROUPS]
                  + [thirds[g] for g in best8])
    bracket = sorted(qualifiers, key=elo, reverse=True)   # seed by strength
    n = len(bracket)
    pairs = [(bracket[i], bracket[n - 1 - i]) for i in range(n // 2)]
    while True:
        winners = [knockout_winner(a, b) for a, b in pairs]
        if len(winners) == 1:
            return winners[0]
        pairs = [(winners[i], winners[i+1]) for i in range(0, len(winners), 2)]

# ----------------------------------------------------------------------------
# 8. MONTE CARLO
# ----------------------------------------------------------------------------
def run(n_sims=50000, seed=42):
    random.seed(seed)
    titles = defaultdict(int)
    for _ in range(n_sims):
        titles[simulate_tournament()] += 1
    print(f"\nFINAL calibrated title probabilities ({n_sims:,} simulations):\n")
    print(f"{'Team':<26}{'Win %':>7}")
    print("-" * 33)
    for team, w in sorted(titles.items(), key=lambda kv: kv[1], reverse=True):
        if w:
            print(f"{team:<26}{100*w/n_sims:>6.1f}%")

if __name__ == "__main__":
    run()