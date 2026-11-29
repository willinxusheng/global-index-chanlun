#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1-B v0 预测层: 缠论笔分段(fractal pivot) + 中枢 + Fibonacci 投影

输入: data/indices.json (fetch_indices.py 产物)
输出: 每个 index 增附 "forecast" 字段(写回同一文件); data/forecast_eval.json 回测统计

预测口径 (v0, 诚实标注):
- 笔: fractal pivot(k=2 侧确认, 相邻 pivot ≥5 根)
- 中枢: 最近 3 段重叠区间
- 方向: 由最后一个确认 pivot 类型决定(L=向上笔进行中 / H=向下笔进行中)
- band: 未来 10 个交易日价位带 = [回撤 0.618 支撑, 延伸 0.618 目标](按方向)
- levels: Fibonacci 回撤/延伸价位 + 中枢上下沿
- 回测: walk-forward(禁 look-ahead), 指标 = 未来 10 日收盘落入 band 的覆盖率 × 平均带宽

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


def forecast(bars):
    """只吃历史。返回 forecast dict 或 None(结构不足)。"""
    win = bars[-260:]
    if len(win) < 60:
        return None
    piv = fractal_pivots(win)
    if len(piv) < 4:
        return None
    idx, ptype = piv[-1]
    p_px = win[idx][3 if ptype == "H" else 4]
    after = win[idx:]
    if ptype == "L":  # 向上笔进行中: 锚定自 L 以来的高点
        anchor = max(b[3] for b in after)
        swing = anchor - p_px
        if swing <= 0:
            return None
        direction = "up"
        sup = anchor - FIBS_RET[1] * swing
        tgt = anchor + FIBS_EXT[0] * swing
    else:  # 向下笔进行中
        anchor = min(b[4] for b in after)
        swing = p_px - anchor
        if swing <= 0:
            return None
        direction = "down"
        sup = anchor + FIBS_RET[1] * swing
        tgt = anchor - FIBS_EXT[0] * swing
    lo, hi = (sup, tgt) if direction == "up" else (tgt, sup)
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi and lo > 0):
        return None

    zs = zhongshu(piv, win)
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
    levels = [l for l in levels if math.isfinite(l["price"]) and l["price"] > 0]

    return {
        "direction": direction,
        "band": [round(lo, 4), round(hi, 4)],
        "levels": levels,
        "horizon": HORIZON,
        "last_pivot": {"date": win[idx][0], "type": ptype, "price": round(p_px, 4)},
        "zhongshu": [round(zs[0], 4), round(zs[1], 4)] if zs else None,
        "method": "chan-fractal-pivot+fib v0",
    }


def evaluate(bars, val_ratio=0.3):
    """walk-forward: 每步只用 hist[:i+1], 未来 10 日收盘落入 band 记命中。禁 look-ahead。"""
    n = len(bars)
    start = max(int(n * (1 - val_ratio)), 100)
    hits, widths, samples = 0, [], 0
    for i in range(start, n - 1):
        f = forecast(bars[:i + 1])
        if f is None:
            continue
        samples += 1
        lo, hi = f["band"]
        widths.append(hi / lo - 1)
        if any(lo <= b[2] <= hi for b in bars[i + 1:i + 1 + HORIZON]):
            hits += 1
    if samples == 0:
        return {"samples": 0}
    return {
        "samples": samples,
        "coverage": round(hits / samples, 4),
        "mean_width_pct": round(sum(widths) / len(widths) * 100, 2),
    }


def g7_check(f):
    return (f is not None and f["direction"] in ("up", "down")
            and all(math.isfinite(x) and x > 0 for x in f["band"]) and f["band"][0] < f["band"][1]
            and all(math.isfinite(l["price"]) and l["price"] > 0 for l in f["levels"]))


def main():
    print("=== P1-B v0 预测层 ===")
    with open("data/indices.json", encoding="utf-8") as fp:
        payload = json.load(fp)

    evals, fatal = {}, False
    for key, idx in payload["indices"].items():
        bars = idx["klines"]
        f = forecast(bars)
        ok = g7_check(f)
        print(("  ✅ " if ok else "  ❌ ") + key + ":G7-预测契约 | " +
              ("方向=%s band=%s levels=%d 中枢=%s" % (f["direction"], f["band"], len(f["levels"]), f["zhongshu"])
               if ok else "结构不足或契约非法"))
        if not ok:
            fatal = True
            continue
        idx["forecast"] = f
        ev = evaluate(bars)
        evals[key] = ev
        print("    回测: 样本 %d, 未来%d日落入band覆盖率 %.0f%%, 平均带宽 %.2f%%" % (
            ev.get("samples", 0), HORIZON, ev.get("coverage", 0) * 100, ev.get("mean_width_pct", 0)))

    payload["forecast_meta"] = {"version": "v0", "horizon": HORIZON,
                                "method": "chan-fractal-pivot+fib",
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
