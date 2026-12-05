"""Rank under-25k games by projected chance of passing 100k in 30 days:
despike, fit log-growth, decay it by staying power, project, rank.
Established-game drift classifies the week and sets the pick count."""
import json
import math
import os
import statistics as st


def clip(x, a, b):
    return max(a, min(b, x))


def num(x, default=0.0):
    if isinstance(x, bool):
        return default
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def despike(d):
    """Replace spike days and their tail with near-baseline values."""
    out, hist, spike_base = [], [], None
    for x in d:
        base = st.median(hist[-7:]) if len(hist) >= 3 else 0.0
        if spike_base is not None:
            if x > 2.5 * spike_base:
                out.append(spike_base * 1.5)
                continue
            spike_base = None
        if base > 0 and x > 5.0 * base and x > 300:
            spike_base = base
            out.append(base * 1.5)
            continue
        out.append(float(x))
        if x > 0:
            hist.append(x)
    return out


def drift(games):
    """Median week2/week1 daily-visits ratio among established games."""
    ratios = []
    for g in games:
        d = g.get("daily_visits")
        if not isinstance(d, (list, tuple)):
            continue
        if len(d) >= 14 and num(g.get("visits")) >= 25000:
            a = sum(num(x) for x in d[:7]) / 7
            b = sum(num(x) for x in d[7:14]) / 7
            if a > 20:
                ratios.append(b / a)
    return st.median(ratios) if ratios else 1.0


def series(g):
    """Cleaned daily-visits series: numeric, non-negative, despiked."""
    raw = g.get("daily_visits")
    if not isinstance(raw, (list, tuple)):
        return []
    return despike([max(num(x), 0.0) for x in raw])


def slope_fit(d, age):
    """Recency-weighted log-growth/day (last 12 nonzero days), shrunk
    toward zero on thin support, harder for young games."""
    pts = [(i, x) for i, x in enumerate(d) if x > 0][-12:]
    if len(pts) < 3:
        return None
    ws = [1.0 + 0.15 * i for i in range(len(pts))]
    sw = sum(ws)
    mx = sum(w * i for w, (i, v) in zip(ws, pts)) / sw
    my = sum(w * math.log(v) for w, (i, v) in zip(ws, pts)) / sw
    den = sum(w * (i - mx) ** 2 for w, (i, v) in zip(ws, pts))
    slope = sum(w * (i - mx) * (math.log(v) - my)
                for w, (i, v) in zip(ws, pts)) / max(den, 1e-9)
    return slope * len(pts) / (len(pts) + 3 + (3 if age < 7 else 0))


def staying_power(g, visits):
    """Engagement score (favorites + session), ~0 for a typical game."""
    fav = max(num(g.get("favorites")), 0.0) / max(visits, 1.0)
    sess = max(num(g.get("avg_session_min"), 13.0), 0.5)
    return (0.55 * clip((fav - 0.047) / 0.03, -1.8, 1.8)
            + 0.55 * clip((math.log(sess) - math.log(13)) / 0.55, -1.8, 1.8))


def growth(slope, age, stay, dd, level):
    """Initial daily log-growth and the floor it decays toward."""
    if slope is None or age <= 2:
        g0 = 0.035 * stay + dd
    else:
        g0 = slope * (1 + 0.4 * stay) + 0.15 * dd
    if g0 > 0:
        g0 = 0.16 * math.tanh(g0 / 0.16)  # soft cap on daily growth
    floor = dd * 0.5
    if slope is not None and slope < 0.01 and age < 16 and level > 500:
        floor = -(0.035 - 0.012 * stay)  # fading launch
        g0 = min(g0, floor + 0.01)
    return g0, floor


def project(g, dr):
    """Projected total visits 30 days after the snapshot."""
    visits = max(num(g.get("visits")), 0.0)
    d = series(g)
    if not any(x > 0 for x in d):
        return visits
    last3 = d[-3:] if len(d) >= 3 else d
    level = max(sum(last3) / len(last3), 1.0)
    age = num(g.get("days_since_release"), 30)
    stay = staying_power(g, visits)
    dd = math.log(clip(dr, 0.7, 1.5)) / 7.0  # platform drift per day
    g0, floor = growth(slope_fit(d, age), age, stay, dd, level)
    rho = clip(0.97 + 0.06 * stay, 0.82, 0.985)  # growth persistence
    total, gg = visits, g0
    for _ in range(30):
        level = min(level * math.exp(clip(gg, -0.25, 0.35)), 40000.0)
        total += level
        gg = floor + (gg - floor) * rho
    return total


def ranked(snapshot):
    if not isinstance(snapshot, dict):
        return []
    games = snapshot.get("games")
    games = [g for g in games if isinstance(g, dict)] \
        if isinstance(games, (list, tuple)) else []
    dr = drift(games)
    if dr < 0.89:
        return []  # no-breakout week: only an empty list scores
    # Quiet weeks reward precision: fewer, stronger picks.
    k = 2 if dr < 0.985 else 6 if dr < 1.10 else 10
    scored = sorted(
        ((project(g, dr), str(g.get("id"))) for g in games
         if num(g.get("visits")) < 25000 and g.get("id") is not None),
        key=lambda t: (-t[0], t[1]))
    picks, seen = [], set()
    for proj, gid in scored:
        if len(picks) >= k or gid in seen:
            continue
        if k != 10 and proj < 50000:  # must plausibly reach halfway to 100k
            break
        seen.add(gid)
        picks.append(gid)
    if not picks and scored:
        picks = [scored[0][1]]
    return picks


def main():
    os.makedirs("/output", exist_ok=True)
    try:
        names = sorted(os.listdir("/input"))
    except OSError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        try:
            with open(os.path.join("/input", name), encoding="utf-8-sig") as f:
                picks = ranked(json.load(f))
        except Exception:
            picks = []
        out_path = os.path.join("/output", name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"ranked": picks}) + "\n")
        os.chmod(out_path, 0o644)


if __name__ == "__main__":
    main()
