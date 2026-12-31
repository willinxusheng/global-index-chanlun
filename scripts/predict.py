#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1-B v1 预测层: 缠论结构 + 三信号集成 + ATR 自适应带宽(校准/验证隔离)

相对 v0 的三项专业性修复(全部可 walk-forward 实证):
1. ATR 自适应带宽: hw = k * ATR14 * sqrt(H), k 在训练窗(前70%)按目标终值覆盖率网格求解;
   修复 v0 带宽与波动率脱钩的问题(低波动期带宽虚胖/高波动期覆盖崩)。
2. 三信号集成方向分 s ∈ [-1,1]: 缠论笔结构 0.4 + EMA20/60 趋势 0.3 + 归一动量 0.3;
   预测带按 s 不对称偏斜(看多→上界放宽下界收紧), 聚合多范式证据。
3. 调参/验证物理隔离: k 只用前 70% 历史校准, 后 30% 纯 holdout 评估;
   forecast_eval 同时报告 v0/v1 同窗 A/B 对比, 提不动就如实显示。

判据口径(诊断后修正, 主判据从严):
- 主判据 coverage = 第 10 日收盘终值落入 band(严格, 前端展示口径)
- touch_coverage = 10 日内任一收盘触及 band(宽松, 受首日平凡命中主导, 仅参考)
- ensemble_dir_hit = |s|>=0.6 样本的次日同向率(方向性边际, 独立检验)

输入: data/indices.json   输出: 原地增写 forecast 字段 + data/forecast_eval.json
前端契约不变: forecast{direction,band,levels,...} / eval{coverage,mean_width_pct,samples}
门禁 G7: 方向合法 / band 有限且 lo<hi / levels 全为有限值。失败 REAL_EXIT=1 不改写。
"""
import json
import math
import os
import sys
import traceback
from datetime import date

sys.path.insert(0, "scripts")
from backtest_skeleton import zigzag_pivots  # noqa: E402  客观转折标注(共振条件化用)

HORIZON = 10
PIV_K = 2
PIV_GAP = 5
FIBS_RET = (0.382, 0.618)
FIBS_EXT = (0.618, 1.0)
ATR_N = 14
VAL_RATIO = 0.3          # 后 30% 为 holdout
TARGET_COV = 0.85        # 校准目标覆盖率(训练窗上求解 k)
K_GRID = [round(1.0 + 0.4 * i, 2) for i in range(18)]  # 1.0..8.0 (EWMA σ 口径)
LAMBDA = 0.94            # RiskMetrics EWMA 衰减
RES_ACTIVE_DAYS = 12     # 共振簇活跃窗(自然日, 自簇末 pivot 起)
RES_DECAY = 10           # 偏斜权重线性衰减
RES_SKEW = 1.6           # 共振偏斜并入方向分的系数(A/B + 时间外验证选定, 见 README 2026-12-25)
METHOD = "chan-pivot+ensemble-ewma v3 (res-aware, path-envelope, calibrated/holdout)"
TARGET_PATH_COV = 0.85   # 路径包络带校准目标(未来10日高低价全落入的比例)
K_PATH_GRID = [round(0.6 + 0.3 * i, 2) for i in range(20)]  # 路径带 k 网格(带宽更大)


def fractal_pivots(bars, k=PIV_K, min_gap=PIV_GAP):
    """缠论笔近似: 局部极值(左右 k 根确认) + 交替 + 最小间距。返回 [(idx,'H'|'L'), ...]"""
    n = len(bars)
    piv = []
    for i in range(k, n - k):
        win_h = all(bars[i][3] > bars[j][3] for j in range(i - k, i + k + 1) if j != i)
        win_l = all(bars[i][4] < bars[j][4] for j in range(i - k, i + k + 1) if j != i)
        t = "H" if win_h else ("L" if win_l else None)
        if t is None:
            continue
        if not piv:
            piv.append([i, t])
        elif t == piv[-1][1]:
            li = piv[-1][0]
            if (t == "H" and bars[i][3] >= bars[li][3]) or (t == "L" and bars[i][4] <= bars[li][4]):
                piv[-1] = [i, t]
        elif i - piv[-1][0] >= min_gap:
            piv.append([i, t])
    return piv


def zhongshu(piv, bars):
    """最近 3 段(4 个 pivot)重叠区间; 无重叠返回 None。"""
    if len(piv) < 4:
        return None
    segs = []
    for a, b in zip(piv[-4:-1], piv[-3:]):
        pa, pb = bars[a[0]], bars[b[0]]
        segs.append((min(pa[4], pb[4]), max(pa[3], pb[3])))
    lo = max(s[0] for s in segs)
    hi = min(s[1] for s in segs)
    return (lo, hi) if hi > lo else None


def atr14(bars):
    n = len(bars)
    if n < ATR_N + 1:
        return 0.0
    s = 0.0
    for i in range(n - ATR_N, n):
        h, l, pc = bars[i][3], bars[i][4], bars[i - 1][2]
        s += max(h - l, abs(h - pc), abs(l - pc))
    return s / ATR_N


def ewma_sigma(bars, lam=LAMBDA, span=60):
    """EWMA 日波动率(收益率口径, RiskMetrics λ=0.94)。返回小数, 失败 0。"""
    n = len(bars)
    start = max(1, n - span)
    if n < start + 2:
        return 0.0
    var = None
    for i in range(start, n):
        r = bars[i][2] / bars[i - 1][2] - 1
        if not math.isfinite(r):
            continue
        var = r * r if var is None else lam * var + (1 - lam) * r * r
    return math.sqrt(var) if var else 0.0


def resonance_clusters(payload):
    """全市场 zigzag 转折 → 同向 ±3 自然日聚类 → ≥3 市场 = 共振簇。
    返回 res_map[market] = [(t1_date_str, type, size), ...] 按时间升序。"""
    events = []
    for key, idx in payload["indices"].items():
        for pi, dt, tp in zigzag_pivots(idx["klines"], 0.03, confirmed_only=True):
            events.append({"date": dt, "market": key, "type": tp})
    events.sort(key=lambda e: (e["date"], e["market"]))
    clusters = []
    for e in events:
        if clusters and clusters[-1]["type"] == e["type"] \
                and (date.fromisoformat(e["date"]) - clusters[-1]["t0"]).days <= 3 \
                and e["market"] not in clusters[-1]["members"]:
            clusters[-1]["members"].add(e["market"])
            clusters[-1]["t1"] = max(clusters[-1]["t1"], date.fromisoformat(e["date"]))
        else:
            clusters.append({"t0": date.fromisoformat(e["date"]), "t1": date.fromisoformat(e["date"]),
                             "type": e["type"], "members": {e["market"]}})
    res_map = {}
    for c in clusters:
        if len(c["members"]) < 3:
            continue
        for m in c["members"]:
            res_map.setdefault(m, []).append((c["t1"].isoformat(), c["type"], len(c["members"])))
    return res_map


def res_bias(res_list, cur_date_str):
    """当前日期的共振偏斜 ∈ [-1.5, 1.5]: 底部共振→正(偏多), 顶部→负; 线性衰减。"""
    if not res_list:
        return 0.0
    try:
        d = date.fromisoformat(cur_date_str)
    except ValueError:
        return 0.0
    best = None
    for t1, tp, size in res_list:
        if t1 <= cur_date_str and (d - date.fromisoformat(t1)).days <= RES_ACTIVE_DAYS:
            if best is None or t1 > best[0]:
                best = (t1, tp, size)
    if best is None:
        return 0.0
    age = (d - date.fromisoformat(best[0])).days
    w = max(0.0, 1.0 - age / RES_DECAY)
    return (1.0 if best[1] == "L" else -1.0) * w * min(best[2] / 3.0, 1.5)


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def ema(vals, n):
    if len(vals) < n:
        return None
    a = 2.0 / (n + 1)
    e = sum(vals[:n]) / n
    for v in vals[n:]:
        e = a * v + (1 - a) * e
    return e


def ensemble_score(win):
    """三信号集成方向分 ∈ [-1,1]。只吃历史窗口。"""
    closes = [b[2] for b in win]
    # 1) 缠论结构: 最后确认 pivot 类型
    piv = fractal_pivots(win)
    chan = 0.0
    if len(piv) >= 1:
        chan = 1.0 if piv[-1][1] == "L" else -1.0
    # 2) EMA 趋势
    e20, e60 = ema(closes, 20), ema(closes, 60)
    trend = 0.0
    if e20 is not None and e60 is not None and e60 != 0:
        trend = max(-1.0, min(1.0, (e20 - e60) / (0.02 * e60)))
    # 3) 归一动量 ROC(10)/ATR
    a = atr14(win)
    mom = 0.0
    if a > 0 and len(closes) >= 11 and closes[-11] > 0:
        mom = max(-1.0, min(1.0, (closes[-1] / closes[-11] - 1) * closes[-1] / a / 3.0))
    return 0.4 * chan + 0.3 * trend + 0.3 * mom


def structural(win):
    """v0 结构信息: 方向/锚点/摆幅/中枢(带宽无关部分)。返回 dict 或 None。"""
    piv = fractal_pivots(win)
    if len(piv) < 4:
        return None
    idx, ptype = piv[-1]
    p_px = win[idx][3 if ptype == "H" else 4]
    after = win[idx:]
    if ptype == "L":
        anchor = max(b[3] for b in after)
        swing = anchor - p_px
        if swing <= 0:
            return None
        direction = "up"
    else:
        anchor = min(b[4] for b in after)
        swing = p_px - anchor
        if swing <= 0:
            return None
        direction = "down"
    return {"piv": piv, "idx": idx, "ptype": ptype, "p_px": p_px,
            "anchor": anchor, "swing": swing, "direction": direction,
            "zs": zhongshu(piv, win)}


def band_v0(st):
    """v0 band(与波动率脱钩, 保留作 A/B 基线)。"""
    if st["direction"] == "up":
        lo = st["anchor"] - FIBS_RET[1] * st["swing"]
        hi = st["anchor"] + FIBS_EXT[0] * st["swing"]
    else:
        lo = st["anchor"] - FIBS_EXT[0] * st["swing"]
        hi = st["anchor"] + FIBS_RET[1] * st["swing"]
    return lo, hi


def band_v1(st, close, vol_px, s, k):
    """v1/v2 band: 波动率自适应(vol_px=价格单位日波动) + 集成/共振偏斜。"""
    hw = k * vol_px * math.sqrt(HORIZON)
    lo = close - hw * (1 - 0.25 * s)
    hi = close + hw * (1 + 0.25 * s)
    return lo, hi


def build_levels(st):
    direction, anchor, swing, zs = st["direction"], st["anchor"], st["swing"], st["zs"]
    levels = []
    if direction == "up":
        for f in FIBS_RET:
            levels.append({"price": anchor - f * swing, "label": "回撤 %.1f%%" % (f * 100)})
        levels.append({"price": anchor, "label": "笔起点"})
        for f in FIBS_EXT:
            levels.append({"price": anchor + f * swing, "label": "延伸 %.1f%%" % (f * 100)})
    else:
        for f in FIBS_EXT:
            levels.append({"price": anchor - f * swing, "label": "延伸 %.1f%%" % (f * 100)})
        levels.append({"price": anchor, "label": "笔起点"})
        for f in FIBS_RET:
            levels.append({"price": anchor + f * swing, "label": "反弹 %.1f%%" % (f * 100)})
    if zs:
        levels.append({"price": zs[1], "label": "中枢上沿"})
        levels.append({"price": zs[0], "label": "中枢下沿"})
    return [l for l in levels if math.isfinite(l["price"]) and l["price"] > 0]


def hit_terminal(lo, hi, bars, i):
    """严格判据: 第 HORIZON 日收盘终值落入 band。需要 bars[i+HORIZON] 存在。"""
    c = bars[i + HORIZON][2]
    return lo <= c <= hi


def hit_touch(lo, hi, future):
    """宽松判据: 未来 HORIZON 日内任意收盘触及 band(受首日平凡命中主导, 仅作参考)。"""
    return any(lo <= b[2] <= hi for b in future)


def evaluate_ab(bars, res_list=None):
    """同窗三-way A/B(主判据=第10日收盘终值落入band):
    v2=EWMA σ + 共振偏斜  |  ablation=EWMA σ 无共振  |  v1=ATR  |  v0=Fibonacci。
    k 于训练窗(前70%)各自校准, holdout(后30%)纯验证。另做方向边际多周期扫描。"""
    n = len(bars)
    split = int(n * (1 - VAL_RATIO))
    cal_start = max(200, int(n * 0.3))
    last_eval = n - 1 - HORIZON
    if n < 400 or split <= cal_start + HORIZON or split >= last_eval:
        return None

    states = {}
    for i in range(cal_start, last_eval + 1):
        win = bars[:i + 1][-260:]
        if len(win) < 60:
            continue
        st = structural(win)
        if st is None:
            continue
        a = atr14(win)
        sg = ewma_sigma(win)
        if a <= 0 or sg <= 0:
            continue
        sc = ensemble_score(win)
        bias = res_bias(res_list, bars[i][0]) if res_list else 0.0
        # v3 路径包络: 未来10日高低极值(仅评估用, 校准/验证严格隔离)
        fut = bars[i + 1:i + 1 + HORIZON]
        hi_p = max(b[3] for b in fut) if len(fut) == HORIZON else None
        lo_p = min(b[4] for b in fut) if len(fut) == HORIZON else None
        states[i] = (st, win[-1][2], a, sg * win[-1][2], sc, bias, hi_p, lo_p)

    def calibrate(vol_key):
        curve = []
        for k in K_GRID:
            h = s = 0
            for i in states:
                if i >= split:
                    continue
                st, c, a, vol_px, sc, bias, hi_p, lo_p = states[i]
                # 与 holdout/forecast 统一口径: clamp 到 ±1.3(原此处未 clamp, 校准极端时带宽有偏差)
                lo, hi = band_v1(st, c, states[i][vol_key], clamp(sc + RES_SKEW * bias, -1.3, 1.3), k)
                if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi and lo > 0):
                    continue
                s += 1
                if hit_terminal(lo, hi, bars, i):
                    h += 1
            if s:
                curve.append((k, h / s))
        if not curve:
            return None, None, None
        kb, kc = min(curve, key=lambda t: abs(t[1] - TARGET_COV))
        return kb, kc, curve

    k_ewma, cov_ewma, curve = calibrate(3)          # states[i][3] = ewma vol_px
    k_atr, cov_atr, _ = calibrate(2)                # states[i][2] = ATR(价格单位)
    if k_ewma is None:
        return None

    # ---- v3 路径包络带 k_path: 训练窗(前70%)校准到 TARGET_PATH_COV ----
    def calib_path():
        best = None
        for kp in K_PATH_GRID:
            h = t = 0
            for i in states:
                if i >= split:
                    continue
                st, c, a, vol_px, sc, bias, hp, lp = states[i]
                if hp is None or lp is None:
                    continue
                s_eff = clamp(sc + RES_SKEW * bias, -1.3, 1.3)
                lo, hi = band_v1(st, c, vol_px, s_eff, kp)
                if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi and lo > 0):
                    continue
                t += 1
                if lo <= lp and hp <= hi:
                    h += 1
            cov = h / t if t else 0
            err = abs(cov - TARGET_PATH_COV)
            if best is None or err < best[0]:
                best = (err, kp, cov)
        return best if best else (None, None, None)

    _, k_path, path_train_cov = calib_path()

    v2h = v2s = v0h = v0s = 0
    v1h = v1s = abh = abs_ = 0
    ph = ps = 0              # 路径包络带 holdout
    pterm_hit = 0            # 路径带同时框住终值的次数
    nd1h = nd1s = 0          # 次日带(√1) holdout 收盘覆盖 —— 前端"次日视角"卡真实口径, 独立测算替代硬编码
    v2w, v0w, v1w, abw, pw = [], [], [], [], []
    dir_sweep = {h: [0, 0] for h in (1, 3, 5, 10)}      # |sc|>=0.6 样本: [hits, n]
    # |sc_eff|>=0.6 样本(含共振偏斜, 与前端展示方向同口径) —— 修复"回测口径纯 sc / 前端方向含 bias"不一致
    dir_eff_sweep = {h: [0, 0] for h in (1, 3, 5, 10)}
    # [P0 2026-12-30] watch 档专用: 强信号且"无共振确认"(abs(bias)<0.3)样本上的次日同向命中。
    # 此前前端 watch 档直接套 dir_sweep_eff["1"], 该指标混入共振在场样本(命中显著更高),
    # 独立复算 6/6 市场系统性高估 +4.43~+11.20pp(均值 +6.97pp), 属误导性数字。
    watch_dir = [0, 0]
    # [P0 2026-12-31] trade 档专用: 强信号 ∧ 共振在场 ∧ 原始集成分与 bias 同向(前端 tier='trade' 判据)
    # 的 10 日方向命中。此前前端直接展示 res_dir_hit(全部 |bias|>=0.3 样本按 bias 方向),
    # 分母混入冲突样本与弱信号样本, 与档位判据不符: 独立复算 6/6 偏差 −8.48~+4.21pp,
    # 展示 n=82~165 而真实 trade 样本仅 48~91。与 12-30 修 watch 档属同类"口径修一半"遗留。
    trade_dir = [0, 0]
    res_dir = [0, 0]                                     # |bias|>=0.3 样本 10 日方向
    all_dir = [0, 0]                                     # 全样本 10 日方向基线
    for i in states:
        if i < split:
            continue
        st, c, a, vol_px, sc, bias, hi_p, lo_p = states[i]
        fut = bars[i + 1:i + 1 + HORIZON]
        sc_eff = clamp(sc + RES_SKEW * bias, -1.3, 1.3)
        for h in dir_sweep:
            if abs(sc) >= 0.6 and i + h < n:
                dir_sweep[h][1] += 1
                if (sc > 0 and bars[i + h][2] >= c) or (sc < 0 and bars[i + h][2] <= c):
                    dir_sweep[h][0] += 1
        for h in dir_eff_sweep:
            if abs(sc_eff) >= 0.6 and i + h < n:
                dir_eff_sweep[h][1] += 1
                if (sc_eff > 0 and bars[i + h][2] >= c) or (sc_eff < 0 and bars[i + h][2] <= c):
                    dir_eff_sweep[h][0] += 1
        # watch 档口径: 强信号 ∧ 无共振(|bias|<0.3), 次日(第1日)收盘同向
        if abs(sc_eff) >= 0.6 and abs(bias) < 0.3 and i + 1 < n:
            watch_dir[1] += 1
            if (sc_eff > 0 and bars[i + 1][2] >= c) or (sc_eff < 0 and bars[i + 1][2] <= c):
                watch_dir[0] += 1
        fwd10 = (bars[i + HORIZON][2] / c - 1) if i + HORIZON < n else None
        if fwd10 is not None:
            all_dir[1] += 1
            if fwd10 * (1 if sc >= 0 else -1) > 0:
                all_dir[0] += 1
            if abs(bias) >= 0.3:
                res_dir[1] += 1
                if fwd10 * (1 if bias > 0 else -1) > 0:
                    res_dir[0] += 1
            # trade 档口径: 与前端 nextDayView 的 tier='trade' 判据逐项一致
            # (强信号 |sEff|>=0.6 ∧ |bias|>=0.3 ∧ 原始集成分与 bias 同向), 按展示方向 sEff 判 10 日同向
            if abs(sc_eff) >= 0.6 and abs(bias) >= 0.3 and ((sc >= 0) == (bias >= 0)):
                trade_dir[1] += 1
                if fwd10 * (1 if sc_eff > 0 else -1) > 0:
                    trade_dir[0] += 1
        lo2, hi2 = band_v1(st, c, vol_px, sc_eff, k_ewma)
        loa, hia = band_v1(st, c, vol_px, sc, k_ewma)        # 消融: 无共振偏斜
        lo1, hi1 = band_v1(st, c, a, sc_eff, k_atr)          # v1: ATR
        lo0, hi0 = band_v0(st)
        ok2 = math.isfinite(lo2) and lo2 < hi2 and lo2 > 0
        oka = math.isfinite(loa) and loa < hia and loa > 0
        ok1 = math.isfinite(lo1) and lo1 < hi1 and lo1 > 0
        ok0 = math.isfinite(lo0) and lo0 < hi0 and lo0 > 0
        if ok2:
            v2s += 1
            v2w.append(hi2 / lo2 - 1)
            v2h += hit_terminal(lo2, hi2, bars, i)
        # 次日带(√1): 前端 nextDayView 同口径 hw=k*σ*√1, 判次日(第1日)收盘落入。
        # 与 10 日带 band_v1 的区别仅在于不乘 sqrt(HORIZON)。此处只取 holdout(i>=split)。
        if i >= split and i + 1 < n:
            hw1 = k_ewma * vol_px
            lo1d = c - hw1 * (1 - 0.25 * sc_eff)
            hi1d = c + hw1 * (1 + 0.25 * sc_eff)
            if math.isfinite(lo1d) and math.isfinite(hi1d) and lo1d < hi1d and lo1d > 0:
                nd1s += 1
                if lo1d <= bars[i + 1][2] <= hi1d:
                    nd1h += 1
        # 路径包络带(外层, 用 k_path)
        if k_path is not None and hi_p is not None and lo_p is not None:
            plo, phi = band_v1(st, c, vol_px, sc_eff, k_path)
            if math.isfinite(plo) and math.isfinite(phi) and plo < phi and plo > 0:
                ps += 1
                pw.append(phi / plo - 1)
                if plo <= lo_p and hi_p <= phi:
                    ph += 1
                    if plo <= bars[i + HORIZON][2] <= phi:
                        pterm_hit += 1
        if oka:
            abs_ += 1
            abw.append(hia / loa - 1)
            abh += hit_terminal(loa, hia, bars, i)
        if ok1:
            v1s += 1
            v1w.append(hi1 / lo1 - 1)
            v1h += hit_terminal(lo1, hi1, bars, i)
        if ok0:
            v0s += 1
            v0w.append(hi0 / lo0 - 1)
            v0h += hit_terminal(lo0, hi0, bars, i)
    if v2s == 0:
        return None
    out = {
        "k_ewma": k_ewma, "cal_train_coverage": round(cov_ewma, 4),
        "samples": v2s,
        "coverage": round(v2h / v2s, 4),
        "mean_width_pct": round(sum(v2w) / len(v2w) * 100, 2),
        # 次日带(√1) holdout 真实覆盖/样本 —— 前端"次日视角"卡据此动态展示, 替代硬编码数字
        "next_day_coverage": round(nd1h / nd1s, 4) if nd1s else None,
        "next_day_samples": nd1s,
        "ablation_no_res_coverage": round(abh / abs_, 4) if abs_ else None,
        "ablation_no_res_width_pct": round(sum(abw) / len(abw) * 100, 2) if abw else None,
        "atr_k": k_atr, "atr_coverage": round(v1h / v1s, 4) if v1s else None,
        "atr_width_pct": round(sum(v1w) / len(v1w) * 100, 2) if v1w else None,
        "v0_val_coverage": round(v0h / v0s, 4) if v0s else None,
        "v0_val_width_pct": round(sum(v0w) / len(v0w) * 100, 2) if v0w else None,
        "cal_curve": [[k, round(c, 4)] for k, c in curve],
        "dir_sweep": {str(h): (round(a / b, 4) if b else None) for h, (a, b) in dir_sweep.items()},
        "dir_sweep_n": dir_sweep[1][1],
        "dir_sweep_eff": {str(h): (round(a / b, 4) if b else None) for h, (a, b) in dir_eff_sweep.items()},
        "dir_sweep_eff_n": dir_eff_sweep[1][1],
        # watch 档(强信号 ∧ 无共振)次日同向命中, 前端"观望"卡专用, 不再套用混入共振样本的 dir_sweep_eff
        "watch_dir_hit": round(watch_dir[0] / watch_dir[1], 4) if watch_dir[1] else None,
        "watch_dir_n": watch_dir[1],
        # trade 档(强∧共振∧同向) 10 日同向命中, 前端"可交易"卡专用, 不再套全共振样本的 res_dir_hit
        "trade_dir_hit": round(trade_dir[0] / trade_dir[1], 4) if trade_dir[1] else None,
        "trade_dir_n": trade_dir[1],
        "res_dir_hit": round(res_dir[0] / res_dir[1], 4) if res_dir[1] else None,
        "res_dir_n": res_dir[1],
        "all_dir_hit": round(all_dir[0] / all_dir[1], 4) if all_dir[1] else None,
        # v3 路径包络带(新增信息维度)
        "k_path": k_path,
        "path_train_cov": round(path_train_cov, 4) if path_train_cov is not None else None,
        "path_coverage": round(ph / ps, 4) if ps else None,
        "path_width_pct": round(sum(pw) / len(pw) * 100, 2) if pw else None,
        "path_samples": ps,
    }
    return out


def forecast(bars, k, res_list=None, k_path=None):
    """只吃历史。返回 forecast dict 或 None(结构不足)。"""
    win = bars[-260:]
    if len(win) < 60:
        return None
    st = structural(win)
    if st is None:
        return None
    sg = ewma_sigma(win)
    s = ensemble_score(win)
    if sg <= 0:
        return None
    bias = res_bias(res_list, win[-1][0]) if res_list else 0.0
    s_eff = clamp(s + RES_SKEW * bias, -1.3, 1.3)
    lo, hi = band_v1(st, win[-1][2], sg * win[-1][2], s_eff, k)
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi and lo > 0):
        return None
    # v3 路径包络带(外层): 未来10日高低价大概率落入此区间
    path_band = None
    if k_path is not None:
        plo, phi = band_v1(st, win[-1][2], sg * win[-1][2], s_eff, k_path)
        if math.isfinite(plo) and math.isfinite(phi) and plo < phi and plo > 0:
            path_band = [round(plo, 4), round(phi, 4)]
    return {
        "direction": st["direction"],
        "band": [round(lo, 4), round(hi, 4)],
        "path_band": path_band,
        "levels": build_levels(st),
        "horizon": HORIZON,
        "last_pivot": {"date": win[st["idx"]][0], "type": st["ptype"], "price": round(st["p_px"], 4)},
        "zhongshu": [round(st["zs"][0], 4), round(st["zs"][1], 4)] if st["zs"] else None,
        "ensemble_score": round(s, 3),
        "res_bias": round(bias, 3),
        "ewma_sigma_pct": round(sg * 100, 2),
        "k_vol": k,
        "method": METHOD,
    }


def g7_check(f):
    return (f is not None and f["direction"] in ("up", "down")
            and all(math.isfinite(x) and x > 0 for x in f["band"]) and f["band"][0] < f["band"][1]
            and all(math.isfinite(l["price"]) and l["price"] > 0 for l in f["levels"]))


def main():
    print("=== P1-B v2 预测层(EWMA波动率+共振条件化+holdout) ===")
    with open("data/indices.json", encoding="utf-8") as fp:
        payload = json.load(fp)
    res_map = resonance_clusters(payload)
    print("共振簇映射: " + ", ".join("%s=%d簇" % (k, len(v)) for k, v in res_map.items()))

    evals, fatal = {}, False
    for key, idx in payload["indices"].items():
        bars = idx["klines"]
        ev = evaluate_ab(bars, res_map.get(key))
        if ev is None:
            print("  ❌ " + key + ": 样本/结构不足, 无法完成校准")
            fatal = True
            continue
        f = forecast(bars, ev["k_ewma"], res_map.get(key), ev.get("k_path"))
        ok = g7_check(f)
        print(("  ✅ " if ok else "  ❌ ") + key + ":G7 | " +
              ("方向=%s band=%s 中枢=%s 集成分=%s 共振偏斜=%s k=%s" % (
                  f["direction"], f["band"], f["zhongshu"], f["ensemble_score"], f["res_bias"], f["k_vol"])
               if ok else "契约非法"))
        if not ok:
            fatal = True
            continue
        idx["forecast"] = f
        evals[key] = ev
        print("    A/B(holdout, 第10日终值): v2 %.0f%%/%.2f%% | 消融(无共振) %s | v1-ATR %s/%s | v0 %s/%s" % (
            ev["coverage"] * 100, ev["mean_width_pct"],
            ("%.0f%%/%.2f%%" % (ev["ablation_no_res_coverage"] * 100, ev["ablation_no_res_width_pct"])
             if ev.get("ablation_no_res_coverage") else "n/a"),
            ("%.0f%%" % (ev["atr_coverage"] * 100) if ev.get("atr_coverage") else "n/a"),
            ev.get("atr_width_pct"), 
            ("%.0f%%" % (ev["v0_val_coverage"] * 100) if ev.get("v0_val_coverage") else "n/a"),
            ev.get("v0_val_width_pct")))
        print("    方向边际扫描(|s|>=0.6, n=%s): 1日 %s | 3日 %s | 5日 %s | 10日 %s | 全样本10日基线 %s" % (
            ev.get("dir_sweep_n"),
            ev["dir_sweep"].get("1"), ev["dir_sweep"].get("3"), ev["dir_sweep"].get("5"),
            ev["dir_sweep"].get("10"), ev.get("all_dir_hit")))
        print("    共振条件化10日方向: %s (n=%s, |bias|>=0.3 样本) | 校准窗 %.0f%% @k=%s" % (
            ev.get("res_dir_hit"), ev.get("res_dir_n"), ev["cal_train_coverage"] * 100, ev["k_ewma"]))
        print("    路径包络带(holdout): 包络 %.0f%%/带宽 %.2f%% (k=%s, n=%s) vs 终值带仅包络路径见 eval" % (
            (ev.get("path_coverage") or 0) * 100, ev.get("path_width_pct") or 0,
            ev.get("k_path"), ev.get("path_samples")))

    payload["forecast_meta"] = {"version": "v3", "horizon": HORIZON, "method": METHOD,
                                "target_coverage": TARGET_COV, "lambda": LAMBDA,
                                "res_skew": RES_SKEW, "target_path_coverage": TARGET_PATH_COV,
                                "evaluated_at": payload["generated_at"]}
    if fatal:
        print("REAL_EXIT=1 预测契约未全过, 不改写 indices.json")
        sys.exit(1)
    with open("data/indices.json", "w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=False, separators=(",", ":"))
    with open("data/forecast_eval.json", "w", encoding="utf-8") as fp:
        json.dump(evals, fp, ensure_ascii=False, indent=1)
    print("REAL_EXIT=0 forecast 已写入 %d 指数" % len(payload["indices"]))


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        os.makedirs("data", exist_ok=True)
        with open("data/predict_error.txt", "w", encoding="utf-8") as f:
            f.write("=== predict.py 崩溃 ===\n")
            traceback.print_exc(file=f)
        print("predict.py 崩溃, 诊断已写 data/predict_error.txt", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
