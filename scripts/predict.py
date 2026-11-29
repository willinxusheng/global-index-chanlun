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

HORIZON = 10
PIV_K = 2
PIV_GAP = 5
FIBS_RET = (0.382, 0.618)
FIBS_EXT = (0.618, 1.0)
ATR_N = 14
VAL_RATIO = 0.3          # 后 30% 为 holdout
TARGET_COV = 0.85        # 校准目标覆盖率(训练窗上求解 k)
K_GRID = [round(0.6 + 0.2 * i, 2) for i in range(19)]  # 0.6..4.2
METHOD = "chan-pivot+ensemble-atr v1 (calibrated/holdout)"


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


def band_v1(st, close, a, s, k):
    """v1 band: ATR 自适应 + 集成分不对称偏斜。"""
    hw = k * a * math.sqrt(HORIZON)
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


def evaluate_ab(bars):
    """同窗 A/B(主判据=第10日收盘终值落入band): 校准窗(前段)求解 k → holdout(后 VAL_RATIO)评估 v0/v1。
    返回 dict 或 None。调参/验证物理隔离, 禁 look-ahead。"""
    n = len(bars)
    split = int(n * (1 - VAL_RATIO))
    cal_start = max(200, int(n * 0.3))
    last_eval = n - 1 - HORIZON  # 终值判据要求 i+HORIZON 可达
    if n < 400 or split <= cal_start + HORIZON or split >= last_eval:
        return None

    # 逐步预计算状态(与 k 无关的部分只算一次)
    states = {}
    for i in range(cal_start, last_eval + 1):
        win = bars[:i + 1][-260:]
        if len(win) < 60:
            continue
        st = structural(win)
        if st is None:
            continue
        a = atr14(win)
        if a <= 0:
            continue
        states[i] = (st, win[-1][2], a, ensemble_score(win))

    # ---- 训练窗: 网格求解 k, 目标终值覆盖率 TARGET_COV ----
    cal_steps = [i for i in states if i < split]
    if len(cal_steps) < 100:
        return None
    curve = []
    for k in K_GRID:
        h = s = 0
        for i in cal_steps:
            st, c, a, sc = states[i]
            lo, hi = band_v1(st, c, a, sc, k)
            if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi and lo > 0):
                continue
            s += 1
            if hit_terminal(lo, hi, bars, i):
                h += 1
        if s:
            curve.append((k, h / s))
    if not curve:
        return None
    k_best, k_train_cov = min(curve, key=lambda t: abs(t[1] - TARGET_COV))

    # ---- holdout 窗: v0/v1 同窗 A/B(终值判据为主, 触及判据为辅) ----
    v1h = v1s = v0h = v0s = 0
    v1t = v0t = 0
    v1w, v0w = [], []
    dir_hits, dir_n = 0, 0
    for i in states:
        if i < split:
            continue
        st, c, a, sc = states[i]
        fut = bars[i + 1:i + 1 + HORIZON]
        # 集成方向: |s|>=0.6 的样本, 次日收盘与信号同向
        if abs(sc) >= 0.6:
            nxt = fut[0][2]
            dir_n += 1
            if (sc > 0 and nxt >= c) or (sc < 0 and nxt <= c):
                dir_hits += 1
        lo1, hi1 = band_v1(st, c, a, sc, k_best)
        lo0, hi0 = band_v0(st)
        f1ok = math.isfinite(lo1) and math.isfinite(hi1) and lo1 < hi1 and lo1 > 0
        f0ok = math.isfinite(lo0) and math.isfinite(hi0) and lo0 < hi0 and lo0 > 0
        if f1ok:
            v1s += 1
            v1w.append(hi1 / lo1 - 1)
            v1h += hit_terminal(lo1, hi1, bars, i)
            v1t += hit_touch(lo1, hi1, fut)
        if f0ok:
            v0s += 1
            v0w.append(hi0 / lo0 - 1)
            v0h += hit_terminal(lo0, hi0, bars, i)
            v0t += hit_touch(lo0, hi0, fut)
    if v1s == 0:
        return None
    out = {
        "k_atr": k_best,
        "cal_train_coverage": round(k_train_cov, 4),
        "samples": v1s,
        "coverage": round(v1h / v1s, 4),
        "mean_width_pct": round(sum(v1w) / len(v1w) * 100, 2),
        "touch_coverage": round(v1t / v1s, 4),
        "v0_val_samples": v0s,
        "v0_val_coverage": round(v0h / v0s, 4) if v0s else None,
        "v0_val_width_pct": round(sum(v0w) / len(v0w) * 100, 2) if v0w else None,
        "v0_touch_coverage": round(v0t / v0s, 4) if v0s else None,
    }
    if dir_n:
        out["ensemble_dir_hit"] = round(dir_hits / dir_n, 4)
        out["ensemble_dir_n"] = dir_n
    return out


def forecast(bars, k):
    """只吃历史。返回 forecast dict 或 None(结构不足)。"""
    win = bars[-260:]
    if len(win) < 60:
        return None
    st = structural(win)
    if st is None:
        return None
    a = atr14(win)
    s = ensemble_score(win)
    if a <= 0:
        return None
    lo, hi = band_v1(st, win[-1][2], a, s, k)
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi and lo > 0):
        return None
    return {
        "direction": st["direction"],
        "band": [round(lo, 4), round(hi, 4)],
        "levels": build_levels(st),
        "horizon": HORIZON,
        "last_pivot": {"date": win[st["idx"]][0], "type": st["ptype"], "price": round(st["p_px"], 4)},
        "zhongshu": [round(st["zs"][0], 4), round(st["zs"][1], 4)] if st["zs"] else None,
        "ensemble_score": round(s, 3),
        "atr_pct": round(a / win[-1][2] * 100, 2),
        "k_atr": k,
        "method": METHOD,
    }


def g7_check(f):
    return (f is not None and f["direction"] in ("up", "down")
            and all(math.isfinite(x) and x > 0 for x in f["band"]) and f["band"][0] < f["band"][1]
            and all(math.isfinite(l["price"]) and l["price"] > 0 for l in f["levels"]))


def main():
    print("=== P1-B v1 预测层(集成+ATR校准+holdout) ===")
    with open("data/indices.json", encoding="utf-8") as fp:
        payload = json.load(fp)

    evals, fatal = {}, False
    for key, idx in payload["indices"].items():
        bars = idx["klines"]
        ev = evaluate_ab(bars)
        if ev is None or ev.get("v0_val_coverage") is None:
            print("  ❌ " + key + ": 样本/结构不足, 无法完成校准")
            fatal = True
            continue
        f = forecast(bars, ev["k_atr"])
        ok = g7_check(f)
        print(("  ✅ " if ok else "  ❌ ") + key + ":G7 | " +
              ("方向=%s band=%s 中枢=%s 集成分=%s k=%s" % (
                  f["direction"], f["band"], f["zhongshu"], f["ensemble_score"], f["k_atr"])
               if ok else "契约非法"))
        if not ok:
            fatal = True
            continue
        idx["forecast"] = f
        evals[key] = ev
        print("    A/B(holdout 30%%, 主判据=第10日收盘终值): v1 终值覆盖 %.0f%%/带宽 %.2f%%(触及 %.0f%%)  vs  v0 终值覆盖 %.0f%%/带宽 %.2f%%(触及 %.0f%%)" % (
            ev["coverage"] * 100, ev["mean_width_pct"], ev.get("touch_coverage", 0) * 100,
            ev["v0_val_coverage"] * 100, ev["v0_val_width_pct"], ev.get("v0_touch_coverage", 0) * 100))
        print("    集成方向次日同向率: %s (n=%s) | 校准窗终值覆盖 %.0f%% @k=%s" % (
            ev.get("ensemble_dir_hit"), ev.get("ensemble_dir_n"), ev["cal_train_coverage"] * 100, ev["k_atr"]))

    payload["forecast_meta"] = {"version": "v1", "horizon": HORIZON, "method": METHOD,
                                "target_coverage": TARGET_COV,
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
