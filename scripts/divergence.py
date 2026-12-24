#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1-B4 大小级别底背离(背驰)引擎 + walk-forward 实证回测

核心命题(用户): 大级别(周线) + 小级别(日线) 同时底背离 → 大盘要反弹。
本模块把"底背离"变成可复现、禁 look-ahead、可实证的客观信号, 并用回测决定
哪些信号真的能用 —— 统计不支持的信号(顶背离)不得包装成可用信号, 但为满足
缠论六类买卖点完整标注, 仍产出 1S 一卖并显式打 grade=ev_fail(仅标注, 不作依据)。

判据: 缠论正统"两段力度比较"(MACD 柱面积背驰), 非动量点值(点值在长牛中
会把"创新高后动量微降"误判为顶部, 实测顶背离方向持续跑输):
    - 底背离(bottom, 启用): 价格创更低的低点(p2<p1), 但后一下跌段的 MACD
      绿柱面积 < 前一下跌段 → 下跌力度衰竭 → 看反弹。
    - 顶背离(top, 仅标注): 价格创新高但红柱面积缩小。walk-forward 复核显示
      看跌命中率不优于同期基线(多数为负收益后继续涨), 故 1S 一卖虽按六类
      完整性产出, 统一标 grade=ev_fail, 前端以空心/虚线弱化, 如实记录于 eval.top。

两级别: 周线(W)=日K resample 后算; 日线(D)=日K直接算。
双级别共振 combo:
    - D 底背离 ∧ W 底背离 → double_bottom (反弹, 最高置信)
    - 仅其一 → single_bottom (弱反弹)
    - 都无 → none

实证(walk-forward, 严格禁 look-ahead, 已修复此前用完整周线的 bug):
    - 候选时刻 t = 分型确认点(pivot_idx+k); 信号只用 bars[:t+1] 重算,
      周线用 resample_weekly(bars[:t+1]) 重算(不用未来周K)。
    - 底背离 → 期望其后 h=10/20 日收益 > 0; 基线 = 同期全样本上涨比例。
    - 分档: 双级别共振 / 单日线 / 单周线, 各自样本数与命中率如实落盘。

门禁 G10: 契约合法 + 底背离样本量达标 + 命中率有限。失败 REAL_EXIT=1 不改写。
输入 data/indices.json; 原地增写 idx.divergence + data/divergence_eval.json。
"""
import json
import math
import os
import sys
import traceback

sys.path.insert(0, "scripts")
from predict import fractal_pivots, zhongshu  # noqa: E402
from nested import resample_weekly          # noqa: E402

EMA_FAST, EMA_SLOW, EMA_SIGNAL = 12, 26, 9
PIV_K, PIV_GAP = 2, 5
W_PIV_K, W_PIV_GAP = 1, 2
MIN_STRENGTH = 0.0       # 底背离力度门槛(经 A/B: 0.2 未提升命中, 保持 0)
FWD = 10                 # 主评估窗(交易日)
FWD_LONG = 20            # 长窗(用户"反弹"命题更贴近 20 日)
MIN_SIG_SAMPLES = 30     # 全市场底背离样本下限
METHOD = "macd-area bottom-divergence W+D v1 (top disabled by evidence)"


def ema(vals, n):
    if not vals:
        return []
    a = 2.0 / (n + 1)
    out = [vals[0]]
    for v in vals[1:]:
        out.append(a * v + (1 - a) * out[-1])
    return out


def macd_hist(bars):
    """返回 MACD 柱列表 (DIF-DEA), 长度与 bars 一致; 样本不足返回 None。"""
    closes = [b[2] for b in bars]
    if len(closes) < EMA_SLOW + 2:
        return None
    dif = [f - s for f, s in zip(ema(closes, EMA_FAST), ema(closes, EMA_SLOW))]
    dea = ema(dif, EMA_SIGNAL)
    return [d - g for d, g in zip(dif, dea)]


def bottom_divergence(bars, k=PIV_K, gap=PIV_GAP):
    """缠论面积背驰(底): 价创新低但后段绿柱面积更小。
    返回 {type, strength, pivots:[{date,price,area},...]} 或 None(样本不足)。"""
    hist = macd_hist(bars)
    if hist is None:
        return None
    piv = fractal_pivots(bars, k=k, min_gap=gap)
    lows = [p[0] for p in piv if p[1] == "L"]
    highs = [p[0] for p in piv if p[1] == "H"]
    out = {"type": "none", "strength": 0.0, "pivots": []}
    if len(lows) < 2:
        return out
    i1, i2 = lows[-2], lows[-1]
    h0 = max([h for h in highs if h < i1], default=None)
    mid = [h for h in highs if i1 < h < i2]
    h2 = max(mid) if mid else None
    if h0 is None or h2 is None:
        return out
    area1 = -sum(hist[j] for j in range(h0, i1 + 1) if hist[j] < 0)
    area2 = -sum(hist[j] for j in range(h2, i2 + 1) if hist[j] < 0)
    p1, p2 = bars[i1][4], bars[i2][4]     # 低点用 low
    if area1 > 0 and p2 < p1 and area2 < area1 * (1 - MIN_STRENGTH):
        strength = min(1.0, (area1 - area2) / area1)
        out["type"] = "bottom"
        out["strength"] = round(strength, 4)
        out["pivots"] = [
            {"idx": i1, "date": bars[i1][0], "price": round(p1, 4), "area": round(area1, 6)},
            {"idx": h2, "date": bars[h2][0], "price": round(bars[h2][3], 4), "area": None},
            {"idx": i2, "date": bars[i2][0], "price": round(p2, 4), "area": round(area2, 6)},
        ]
    return out


LEVELS = {
    "1B": ("一买", "底背驰(MACD面积), 有walk-forward回测证据"),
    "2B": ("二买", "一买后首个HL(回踩不破前低), 结构标注"),
    "3B": ("三买", "向上离开中枢后回踩不破ZG, 结构标注"),
    "1S": ("一卖", "顶背驰(MACD面积), walk-forward实证未通过(仅标注, 不作买卖依据)"),
    "2S": ("二卖", "上涨趋势首个LH(高点降低), 结构标注"),
    "3S": ("三卖", "向下跌破中枢后反抽不回ZD, 结构标注"),
}

# 证据等级: 实证通过 / 结构标注(无方向承诺) / 实证未通过(仅供标注)
GRADE = {"1B": "ev_ok", "2B": "struct", "3B": "struct",
         "1S": "ev_fail", "2S": "struct", "3S": "struct"}


def top_divergence(bars, k=PIV_K, gap=PIV_GAP):
    """缠论面积背驰(顶, 与 bottom_divergence 镜像): 价创新高但后段红柱面积更小。
    仅用于标注与实证复核; walk-forward 显示看跌命中率不优于基线, 不作买卖依据。
    返回 {type, strength, pivots:[...]} 或 None(样本不足)。"""
    hist = macd_hist(bars)
    if hist is None:
        return None
    piv = fractal_pivots(bars, k=k, min_gap=gap)
    lows = [p[0] for p in piv if p[1] == "L"]
    highs = [p[0] for p in piv if p[1] == "H"]
    out = {"type": "none", "strength": 0.0, "pivots": []}
    if len(highs) < 2:
        return out
    h1, h2 = highs[-2], highs[-1]
    l0 = max([q for q in lows if q < h1], default=None)
    mid = [q for q in lows if h1 < q < h2]
    l2 = max(mid) if mid else None
    if l0 is None or l2 is None:
        return out
    area1 = sum(hist[j] for j in range(l0, h1 + 1) if hist[j] > 0)
    area2 = sum(hist[j] for j in range(l2, h2 + 1) if hist[j] > 0)
    p1, p2 = bars[h1][3], bars[h2][3]     # 高点用 high
    if area1 > 0 and p2 > p1 and area2 < area1 * (1 - MIN_STRENGTH):
        strength = min(1.0, (area1 - area2) / area1)
        out["type"] = "top"
        out["strength"] = round(strength, 4)
        out["pivots"] = [
            {"idx": h1, "date": bars[h1][0], "price": round(p1, 4), "area": round(area1, 6)},
            {"idx": l2, "date": bars[l2][0], "price": round(bars[l2][4], 4), "area": None},
            {"idx": h2, "date": bars[h2][0], "price": round(p2, 4), "area": round(area2, 6)},
        ]
    return out


def trade_signals(bars, k=PIV_K, gap=PIV_GAP):
    """缠论标准买卖点六类分级标注(全历史, 供前端在K线上打点; 非买卖建议)。
    一买/二买/三买 + 一卖/二卖/三卖, 每类带 grade 证据等级, 严禁把未通过实证的
    一卖与一买同等呈现。
      1B 一买: 低点创新低但后段 MACD 绿柱面积 < 前段(与 bottom_divergence 同判据) → div级
      2B 二买: 下跌趋势中首个 HL(低点抬高)
      3B 三买: 向上离开中枢后, 回踩低点不破中枢上沿 ZG
      1S 一卖: 高点创新高但后段 MACD 红柱面积 < 前段(顶背驰), 实证未通过 → div级但 grade=ev_fail
      2S 二卖: 上涨趋势中首个 LH(高点降低)
      3S 三卖: 向下跌破中枢后, 反抽高点不回中枢下沿 ZD
    中枢一律用"已完成"分型(piv_so_far[:-1])计算, 不含当前回踩/反抽点,
    避免当前点把中枢区间拉宽导致三买/三卖几乎不触发(此前真实 bug)。
    返回 [{d, side, kind, grade, lvl, label, ev, p, st?}] 按时间升序。"""
    hist = macd_hist(bars)
    if hist is None:
        return []
    piv = fractal_pivots(bars, k=k, min_gap=gap)
    if len(piv) < 3:
        return []
    out = []

    def emit(pi, price, lvl, kind, st=None):
        label, ev = LEVELS[lvl]
        d = {"d": bars[pi][0], "side": lvl[1], "kind": kind,
             "grade": GRADE[lvl], "lvl": lvl, "label": label, "ev": ev,
             "p": round(price, 4)}
        if st is not None:
            d["st"] = round(st, 4)
        out.append(d)

    last_l = None   # (idx, price, was_ll)
    last_l2 = None
    last_h = None   # (idx, price, was_hh)
    last_h2 = None
    highs = [p[0] for p in piv if p[1] == "H"]
    lows = [p[0] for p in piv if p[1] == "L"]
    piv_so_far = []
    for pi, t in piv:
        piv_so_far.append([pi, t])
        # 已完成中枢: 不含当前回踩/反抽点(否则当前点参与 ZG/ZD 计算, 三买三卖被自身污染)
        done = piv_so_far[:-1]
        zs = zhongshu(done, bars) if len(done) >= 4 else None
        if t == "L":
            price = bars[pi][4]
            if last_l is not None:
                h0 = max([h for h in highs if h < last_l[0]], default=None)
                mid = [h for h in highs if last_l[0] < h < pi]
                h2 = max(mid) if mid else None
                marked = False
                if h0 is not None and h2 is not None:
                    area1 = -sum(hist[j] for j in range(h0, last_l[0] + 1) if hist[j] < 0)
                    area2 = -sum(hist[j] for j in range(h2, pi + 1) if hist[j] < 0)
                    if area1 > 0 and price < last_l[1] and area2 < area1 * (1 - MIN_STRENGTH):
                        emit(pi, price, "1B", "div", min(1.0, (area1 - area2) / area1))
                        marked = True
                    elif price > last_l[1] and last_l[2] == "ll":
                        emit(pi, price, "2B", "struct"); marked = True
                # 三买: 中枢上沿之上的回踩(此前曾有高点向上离开中枢)
                if not marked and zs:
                    zd, zg = zs
                    recent_h = [h for h in highs if h < pi][-20:]
                    if price >= zg and any(bars[h][3] > zg for h in recent_h):
                        emit(pi, price, "3B", "struct"); marked = True
                was_ll = "ll" if (last_l2 is not None and last_l[1] < last_l2) else "hl"
                last_l2 = last_l[1]
                last_l = (pi, price, was_ll)
            else:
                last_l = (pi, price, None)
        else:
            price = bars[pi][3]
            if last_h is not None:
                marked = False
                # 一卖(顶背驰): 高点创新高但后段红柱面积 < 前段; 与 1B 镜像同判据
                l0 = max([q for q in lows if q < last_h[0]], default=None)
                mid = [q for q in lows if last_h[0] < q < pi]
                l2 = max(mid) if mid else None
                if l0 is not None and l2 is not None:
                    area1 = sum(hist[j] for j in range(l0, last_h[0] + 1) if hist[j] > 0)
                    area2 = sum(hist[j] for j in range(l2, pi + 1) if hist[j] > 0)
                    if area1 > 0 and price > last_h[1] and area2 < area1 * (1 - MIN_STRENGTH):
                        emit(pi, price, "1S", "div", min(1.0, (area1 - area2) / area1))
                        marked = True
                if not marked and price < last_h[1] and last_h[2] == "hh":
                    emit(pi, price, "2S", "struct"); marked = True
                # 三卖: 中枢下沿之下的反抽(此前曾有低点向下跌破中枢)
                if not marked and zs:
                    zd, zg = zs
                    recent_l = [q for q in lows if q < pi][-20:]
                    if price <= zd and any(bars[q][4] < zd for q in recent_l):
                        emit(pi, price, "3S", "struct"); marked = True
                was_hh = "hh" if (last_h2 is not None and last_h[1] > last_h2) else "lh"
                last_h2 = last_h[1]
                last_h = (pi, price, was_hh)
            else:
                last_h = (pi, price, None)
    return out


def signal_latest(bars, pts, recent_n=10):
    """针对最新K线的买卖点状态(每日CI重算, 供前端突出当日/近期信号)。"""
    n = len(bars)
    date2i = {b[0]: i for i, b in enumerate(bars)}
    idxpts = [(date2i[p["d"]], p) for p in pts if p["d"] in date2i]
    recent = [dict(p, ago=n - 1 - i) for i, p in idxpts if 0 <= n - 1 - i < recent_n]
    last = max(idxpts, key=lambda x: x[0]) if idxpts else None
    # on_last_bar: 分型需右侧 k=PIV_K 根确认(pi <= n-1-k), i==n-1 永不可能 → 恒 False 的死判定。
    # just_confirmed: "刚被最新K线确认的信号"(ago <= PIV_K), 才是每日更新该突出的"新信号"。
    return {
        "as_of": bars[-1][0],
        "recent": recent,
        "last": dict(last[1], ago=n - 1 - last[0]) if last else None,
        "bars_since_last": (n - 1 - last[0]) if last else None,
        "confirm_lag": PIV_K,
        "on_last_bar": any(i == n - 1 for i, _ in idxpts),
        "just_confirmed": any(n - 1 - i <= PIV_K for i, _ in idxpts),
    }


SIG_METHOD = ("chanlun buy/sell points v3 六类齐全 (1B一买底背驰有回测证据|2B二买首HL|3B三买回踩ZG|"
              "1S一卖顶背驰实证未通过仅标注|2S二卖首LH|3S三卖反抽ZD; 中枢用已完成分型不算当前点)")


def combo_signal(daily, weekly):
    db = daily and daily.get("type") == "bottom"
    wb = weekly and weekly.get("type") == "bottom"
    if db and wb:
        return "double_bottom", "rebound"
    if db or wb:
        return "single_bottom", "rebound_weak"
    return "none", "neutral"


def _candidate_times(bars, k, gap, fwd):
    piv = fractal_pivots(bars, k=k, min_gap=gap)
    ts = sorted(set(min(len(bars) - 1, pi + k) for pi, _ in piv))
    return [t for t in ts if t + fwd < len(bars)]


def backtest(bars, fwd):
    """walk-forward 实证, 严格禁 look-ahead。
    返回 {sig_samples, sig_hit_rate, base_samples, base_hit_rate, gain_pp, mean_fwd_pct}
    以及分档 dual/donly/wonly 的样本与命中率。"""
    times = _candidate_times(bars, PIV_K, PIV_GAP, FWD_LONG)
    if not times:
        return None
    buckets = {"base": [0, 0, 0.0], "sig": [0, 0, 0.0],
               "dual": [0, 0, 0.0], "donly": [0, 0, 0.0], "wonly": [0, 0, 0.0]}
    for t in times:
        d = bottom_divergence(bars[:t + 1], PIV_K, PIV_GAP)
        w = bottom_divergence(resample_weekly(bars[:t + 1]), W_PIV_K, W_PIV_GAP)
        if not d or not w:
            continue
        r = bars[t + fwd][2] / bars[t][2] - 1
        if not math.isfinite(r):
            continue
        up = 1 if r > 0 else 0
        buckets["base"][1] += 1; buckets["base"][0] += up; buckets["base"][2] += r
        db = d["type"] == "bottom"
        wb = w["type"] == "bottom"
        lbl = "dual" if (db and wb) else ("donly" if db else ("wonly" if wb else None))
        if lbl:
            buckets["sig"][1] += 1; buckets["sig"][0] += up; buckets["sig"][2] += r
            buckets[lbl][1] += 1; buckets[lbl][0] += up; buckets[lbl][2] += r

    def rate(b):
        return round(b[0] / b[1], 4) if b[1] else None
    base_rate = rate(buckets["base"])
    if buckets["sig"][1] < 3 or base_rate is None:
        return None
    out = {
        "fwd": fwd,
        "sig_samples": buckets["sig"][1], "sig_hit_rate": rate(buckets["sig"]),
        "base_samples": buckets["base"][1], "base_hit_rate": base_rate,
        "gain_pp": round((rate(buckets["sig"]) - base_rate) * 100, 2),
        "mean_fwd_pct": round(buckets["sig"][2] / buckets["sig"][1] * 100, 3),
        "mean_base_pct": round(buckets["base"][2] / buckets["base"][1] * 100, 3),
    }
    for k in ("dual", "donly", "wonly"):
        b = buckets[k]
        out[k + "_samples"] = b[1]
        out[k + "_hit_rate"] = rate(b)
    return out


def backtest_top(bars, fwd):
    """一卖(顶背驰) walk-forward 复核: 看跌命中率 vs 同期基线看跌比例。
    只用于如实标注 grade=ev_fail 的证据, 不因结果好坏启停信号
    (六类完整标注是用户要求; 但不得把未通过实证的一卖包装成可用信号)。"""
    times = _candidate_times(bars, PIV_K, PIV_GAP, FWD_LONG)
    if not times:
        return None
    sig, base = [0, 0, 0.0], [0, 0, 0.0]
    for t in times:
        if t + fwd >= len(bars):
            continue
        d = top_divergence(bars[:t + 1], PIV_K, PIV_GAP)
        if d is None:
            continue
        r = bars[t + fwd][2] / bars[t][2] - 1
        if not math.isfinite(r):
            continue
        down = 1 if r < 0 else 0
        base[1] += 1; base[0] += down; base[2] += r
        if d["type"] == "top":
            sig[1] += 1; sig[0] += down; sig[2] += r
    if sig[1] < 3 or not base[1]:
        return None
    sr, br = sig[0] / sig[1], base[0] / base[1]
    return {"fwd": fwd, "sig_samples": sig[1], "sig_hit_rate": round(sr, 4),
            "base_hit_rate": round(br, 4), "gain_pp": round((sr - br) * 100, 2),
            "mean_fwd_pct": round(sig[2] / sig[1] * 100, 3)}


def backtest_b1(bars, fwd):
    """一买(1B)子策略回测: 以 pi+PIV_K 根(右侧分型确认完成日)收盘入场, 持有 fwd 日。
    禁 look-ahead: 入场时刻用 bars[:t+1] 重算, 确认该 1B 信号当时已存在(不能事后补画)。
    对比全样本基线(同持有期): 胜率 / 均值收益 / 期间最大回撤。样本量小(n≈9-17/市场), 如实标注。"""
    n = len(bars)
    d2i = {b[0]: i for i, b in enumerate(bars)}
    b1 = [p for p in trade_signals(bars) if p["lvl"] == "1B"]
    sig = []
    for p in b1:
        pi = d2i.get(p["d"])
        if pi is None:
            continue
        t = pi + PIV_K
        if t + fwd >= n:
            continue
        if not any(q["lvl"] == "1B" and q["d"] == p["d"] for q in trade_signals(bars[:t + 1])):
            continue
        c0 = bars[t][2]
        r = bars[t + fwd][2] / c0 - 1
        mn = min(bars[j][2] for j in range(t + 1, t + fwd + 1))
        if math.isfinite(r):
            sig.append((r, mn / c0 - 1))
    base = []
    for t in range(60, n - fwd):
        c0 = bars[t][2]
        r = bars[t + fwd][2] / c0 - 1
        mn = min(bars[j][2] for j in range(t + 1, t + fwd + 1))
        if math.isfinite(r):
            base.append((r, mn / c0 - 1))
    if len(sig) < 3 or len(base) < 30:
        return None

    def st(arr):
        m = len(arr)
        return {"n": m,
                "hit_rate": round(sum(1 for r, _ in arr if r > 0) / m, 4),
                "mean_fwd_pct": round(sum(r for r, _ in arr) / m * 100, 3),
                "mean_maxdd_pct": round(sum(d for _, d in arr) / m * 100, 3)}

    s, b = st(sig), st(base)
    return {"fwd": fwd, "sig": s, "base": b,
            "hit_gain_pp": round((s["hit_rate"] - b["hit_rate"]) * 100, 2),
            "mean_gain_pp": round(s["mean_fwd_pct"] - b["mean_fwd_pct"], 3)}


def g10_check(idx, ev):
    d = idx.get("divergence")
    if not d:
        return False
    for lv in ("daily", "weekly"):
        s = d.get(lv)
        if not s or s.get("type") not in ("bottom", "none"):
            return False
        if not (0.0 <= s.get("strength", -1) <= 1.0):
            return False
        for p in s.get("pivots", []):
            if p.get("area") is None:
                continue
            if not (isinstance(p.get("idx"), int) and p["idx"] >= 0
                    and math.isfinite(p.get("price", 0)) and p["price"] > 0
                    and math.isfinite(p["area"]) and p["area"] >= 0):
                return False
    if d.get("combo") not in ("double_bottom", "single_bottom", "none"):
        return False
    if ev is None or ev.get("sig_hit_rate") is None or ev.get("base_hit_rate") is None:
        return False
    return all(math.isfinite(v) for v in
               (ev["sig_hit_rate"], ev["base_hit_rate"], ev["gain_pp"]))


def main():
    print("=== P1-B4 大小级别底背离(W⊃D) + walk-forward 实证 ===")
    with open("data/indices.json", encoding="utf-8") as fp:
        payload = json.load(fp)

    evals, total_sig, fatal = {}, 0, False
    for key, idx in payload["indices"].items():
        bars = idx["klines"]
        d = bottom_divergence(bars, PIV_K, PIV_GAP)
        w = bottom_divergence(resample_weekly(bars), W_PIV_K, W_PIV_GAP)
        if d is None or w is None:
            print("  ❌ %s: 历史不足" % key); fatal = True; continue
        combo, signal = combo_signal(d, w)
        idx["divergence"] = {"daily": d, "weekly": w, "combo": combo,
                             "signal": signal, "as_of": bars[-1][0], "method": METHOD}
        # 笔级买卖信号标注(全历史, 前端K线打点用; 非买卖建议)
        sig_pts = trade_signals(bars)
        idx["signals"] = {"method": SIG_METHOD, "as_of": bars[-1][0],
                          "grades": GRADE, "levels": {k: v[0] for k, v in LEVELS.items()},
                          "points": sig_pts, "latest": signal_latest(bars, sig_pts)}

        ev10 = backtest(bars, FWD)
        ev20 = backtest(bars, FWD_LONG)
        top10 = backtest_top(bars, FWD)
        top20 = backtest_top(bars, FWD_LONG)
        b1_10 = backtest_b1(bars, FWD)
        b1_20 = backtest_b1(bars, FWD_LONG)
        ok = g10_check(idx, ev10)
        print("  %s %s: G10 | D=%s(%.2f) W=%s(%.2f) → %s/%s" % (
            "✅" if ok else "❌", key, d["type"], d["strength"],
            w["type"], w["strength"], combo, signal))
        if ev10 and ev20:
            total_sig += ev10["sig_samples"]
            print("     h=10 底背离 n=%d 命中 %.0f%% vs 基线 %.0f%% (%+.1fpp) | 双级别 n=%d/%s 单D n=%d/%s 单W n=%d/%s" % (
                ev10["sig_samples"], ev10["sig_hit_rate"] * 100, ev10["base_hit_rate"] * 100,
                ev10["gain_pp"], ev10["dual_samples"],
                ("%.0f%%" % (ev10["dual_hit_rate"] * 100)) if ev10["dual_hit_rate"] is not None else "-",
                ev10["donly_samples"], ("%.0f%%" % (ev10["donly_hit_rate"] * 100)) if ev10["donly_hit_rate"] is not None else "-",
                ev10["wonly_samples"], ("%.0f%%" % (ev10["wonly_hit_rate"] * 100)) if ev10["wonly_hit_rate"] is not None else "-"))
            print("     h=20 底背离 n=%d 命中 %.0f%% vs 基线 %.0f%% (%+.1fpp) 均值%+.2f%% | 双级别 n=%d/%s" % (
                ev20["sig_samples"], ev20["sig_hit_rate"] * 100, ev20["base_hit_rate"] * 100,
                ev20["gain_pp"], ev20["mean_fwd_pct"], ev20["dual_samples"],
                ("%.0f%%" % (ev20["dual_hit_rate"] * 100)) if ev20["dual_hit_rate"] is not None else "-"))
        if top10 and top20:
            print("     h=10 一卖(顶背驰) n=%d 看跌命中 %.0f%% vs 基线 %.0f%% (%+.1fpp) 均值%+.2f%% | h=20 n=%d %.0f%% vs %.0f%% (%+.1fpp)" % (
                top10["sig_samples"], top10["sig_hit_rate"] * 100, top10["base_hit_rate"] * 100,
                top10["gain_pp"], top10["mean_fwd_pct"], top20["sig_samples"],
                top20["sig_hit_rate"] * 100, top20["base_hit_rate"] * 100, top20["gain_pp"]))
        if b1_10 and b1_20:
            print("     一买(1B)子策略: h=10 n=%d 胜率 %.0f%% vs 基线 %.0f%% 均值%+.2f%% vs %+.2f%% | h=20 n=%d 胜率 %.1f%% vs %.1f%% 均值%+.2f%% vs %+.2f%% 回撤%.2f%% vs %.2f%%" % (
                b1_10["sig"]["n"], b1_10["sig"]["hit_rate"] * 100, b1_10["base"]["hit_rate"] * 100,
                b1_10["sig"]["mean_fwd_pct"], b1_10["base"]["mean_fwd_pct"],
                b1_20["sig"]["n"], b1_20["sig"]["hit_rate"] * 100, b1_20["base"]["hit_rate"] * 100,
                b1_20["sig"]["mean_fwd_pct"], b1_20["base"]["mean_fwd_pct"],
                b1_20["sig"]["mean_maxdd_pct"], b1_20["base"]["mean_maxdd_pct"]))
        evals[key] = {"h10": ev10, "h20": ev20,
                      "top": {"h10": top10, "h20": top20},
                      "b1_strategy": {"h10": b1_10, "h20": b1_20},
                      "signal_counts": {lv: sum(1 for p in sig_pts if p["lvl"] == lv)
                                        for lv in LEVELS}}
        if not ok:
            fatal = True

    # 全市场汇总
    if total_sig < MIN_SIG_SAMPLES:
        print("  ❌ 全市场底背离样本 %d < %d" % (total_sig, MIN_SIG_SAMPLES)); fatal = True
    else:
        print("  全市场底背离信号样本合计 %d (≥%d)" % (total_sig, MIN_SIG_SAMPLES))

    payload["divergence_meta"] = {
        "version": "v1", "method": METHOD,
        "params": {"ema": [EMA_FAST, EMA_SLOW, EMA_SIGNAL], "piv_k": PIV_K,
                   "piv_gap": PIV_GAP, "w_piv_k": W_PIV_K, "w_piv_gap": W_PIV_GAP,
                   "fwd": FWD, "fwd_long": FWD_LONG, "min_strength": MIN_STRENGTH,
                   "min_sig_samples": MIN_SIG_SAMPLES},
        "criterion": "底背离=价创新低且后段MACD绿柱面积<前段(力度衰竭); 顶背离=价创新高且后段红柱面积<前段, 仅作六类完整性标注(实证方向跑输, grade=ev_fail)",
        "baseline": "同期全样本上涨比例; 分档dual/donly/wonly; 一卖复核用同期看跌比例",
        "signal_system": {"levels": {k: v[0] for k, v in LEVELS.items()}, "grades": GRADE,
                          "note": "六类齐全(一/二/三买 + 一/二/三卖); 中枢用已完成分型不含当前点; 仅1B有正向walk-forward证据"},
        "honesty": "双级别共振样本量偏小(n≈24), 命中率为历史统计非承诺; 顶背离经walk-forward复核, 看跌命中率不优于基线, 一卖标注但不得作买卖依据; "
                   "一买(1B)子策略回测: 确认日收盘入场持有10/20日, 样本量小(n≈9-17/市场), 均值/回撤已落盘 b1_strategy, 仅作期望值参考",
    }
    if fatal:
        print("REAL_EXIT=1 背离契约/样本未达标, 不改写 indices.json")
        sys.exit(1)
    with open("data/indices.json", "w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=False, separators=(",", ":"))
    with open("data/divergence_eval.json", "w", encoding="utf-8") as fp:
        json.dump(evals, fp, ensure_ascii=False, indent=1)
    print("REAL_EXIT=0 divergence 已写入 %d 指数" % len(payload["indices"]))


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        os.makedirs("data", exist_ok=True)
        with open("data/divergence_error.txt", "w", encoding="utf-8") as f:
            f.write("=== divergence.py 崩溃 ===\n")
            traceback.print_exc(file=f)
        traceback.print_exc()
        sys.exit(1)
