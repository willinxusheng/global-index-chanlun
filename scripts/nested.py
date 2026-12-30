#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1-B2 缠论区间套引擎: 周线级宽窗 ⊃ 日线级精化窗, 接入 walk-forward signal_fn 插槽

区间套口径(与缠论"大级别定方向、小级别定买点"对应):
- L1 周线级: 周线笔(resample 周K + fractal pivot k=1/gap=2) Fibonacci 投影宽带,
  时间窗 ±15 交易日; 置信度随周线笔已运行长度/中位笔长增加。
- L2 日线级: 周线笔进行中且最近日线 pivot 与周线笔反向(回调段)时, 用日线段
  Fibonacci 投影窄带与 L1 带取交集, 时间窗收窄至 ±6 交易日。
- 评估: walk-forward(禁 look-ahead) 对比 L1-only 与嵌套(L1∩L2) —— 真实转折
  (zigzag 3% 客观标注)落入[时间窗 × 价位带]的覆盖率 × 平均带宽 → 收窄比。
  若嵌套收窄带宽但覆盖率不降, 区间套才有实证价值; 否则如实报告。

门禁 G8: 当前嵌套结构契约合法(window_days>0 / lo<hi / 带宽有限)。
输入 data/indices.json; 输出 原地增写 idx.nested + data/nested_eval.json。失败 REAL_EXIT=1 不改写。
"""
import json
import math
import os
import sys
import traceback

sys.path.insert(0, "scripts")
from predict import fractal_pivots          # noqa: E402
from backtest_skeleton import zigzag_pivots  # noqa: E402
from fetch_indices import http_get_json, with_retry, INDICES  # noqa: E402

HORIZON = 10          # 与骨架一致: 转折评估窗口
WIN_L1 = 15           # 周线级时间窗 ±15 交易日
WIN_L2 = 6            # 日线级精化时间窗 ±6 交易日
WIN_L3 = 2            # 60分钟锚点时间窗 ±2 交易日
FIB = 0.618
WF_START = 0.5        # walk-forward 起步(与骨架一致)
# L2 精化带相对 L1 的最小收窄比保护: 若日线段与周线带只"擦边"重叠(交集宽度 < L1 的 15%),
# 属两级别严重分歧的退化带 —— 例 2026-12-11 hsi: L2 仅 27 点(0.12%), 却谎标"85% 置信 ±6 日",
# 实际价格必然跌破, 严重误导。此时应回落 L1 宽口径并如实降置信, 不给出虚假窄带。
MIN_L2_SHRINK = 0.15
# L3(60分钟) 相对 L1 的最小收窄比: L2 已收窄到 L1 的 ~35%, 若 L2→L3 再收窄导致 L3/L1 < 25%,
# 累积收窄超 75% 属擦边退化 —— 例 2026-12-11 sh: L3=0.80% / L1=8.04% = 10% 的 ±2 日带,
# 对日波动 1.5% 的指数 2 日内几乎必跌破, 病态窄带。故对 L3 额外校验 L3/L1 下限, 不达标回落父级。
MIN_L3_VS_L1 = 0.25
METHOD = "chan-nested W⊃D⊃M v2"
EM_M_URL = ("https://push2his.eastmoney.com/api/qt/stock/kline/get"
            "?secid={secid}&fields1=f1,f2,f3&fields2=f51,f52,f53,f54,f55,f56"
            "&klt=60&fqt=1&end=20500101&lmt=500")
YH_M_URL = ("https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
            "?range=90d&interval=60m")


def fetch_minute(secid, sym):
    """60分钟K: 东财主源(CI 被封时失败) → Yahoo 备源; 双失败返回 None(优雅降级)。"""
    def _em():
        raw = http_get_json(EM_M_URL.format(secid=secid), timeout=15)
        data = ((raw or {}).get("data") or {})
        out = []
        for line in data.get("klines") or []:
            p = line.split(",")
            out.append([p[0], float(p[1]), float(p[2]), float(p[3]), float(p[4]), float(p[5])])
        if len(out) < 120:
            raise ValueError("em minute bars<120")
        return out

    def _yh():
        raw = http_get_json(YH_M_URL.format(sym=sym), timeout=15)
        r = ((raw or {}).get("chart") or {}).get("result") or []
        if not r:
            raise ValueError("yahoo minute empty")
        node = r[0]
        ts = node.get("timestamp") or []
        q = ((node.get("indicators") or {}).get("quote") or [{}])[0]
        from datetime import datetime as _dt, timezone as _tz
        fields = ("open", "close", "high", "low")
        arrs = {f: (q.get(f) or [None] * len(ts)) for f in fields}
        out = []
        for i, t in enumerate(ts):
            o, c, h, lo = arrs["open"][i], arrs["close"][i], arrs["high"][i], arrs["low"][i]
            if None in (o, c, h, lo):
                continue
            d = _dt.fromtimestamp(t, _tz.utc).strftime("%Y-%m-%d %H:%M")
            out.append([d, float(o), float(c), float(h), float(lo), 0.0])
        if len(out) < 120:
            raise ValueError("yahoo minute bars<120")
        return out

    errs = []
    r = with_retry(_em, tag="minute/em", errors=errs)
    if r:
        return r, "eastmoney"
    r = with_retry(_yh, tag="minute/yahoo", errors=errs)
    if r:
        return r, "yahoo"
    return None, "unavailable: " + "; ".join(errs[-2:])


def resample_weekly(bars):
    """日K → 周K(ISO 周)。[date,open,close,high,low,vol]"""
    import datetime
    out, cur = [], None
    for b in bars:
        key = datetime.date.fromisoformat(b[0]).isocalendar()[:2]
        if key != cur:
            out.append([b[0], b[1], b[2], b[3], b[4], b[5]])
            cur = key
        else:
            o = out[-1]
            o[0], o[2] = b[0], b[2]
            o[3] = max(o[3], b[3])
            o[4] = min(o[4], b[4])
            o[5] += b[5]
    return out


def weekly_leg(weekly):
    """周线笔状态: 方向 + Fibonacci 投影宽带 + 笔长统计。"""
    wpiv = fractal_pivots(weekly, k=1, min_gap=2)
    if len(wpiv) < 3:
        return None
    wi, wt = wpiv[-1]
    p_px = weekly[wi][3 if wt == "H" else 4]
    after = weekly[wi:]
    if wt == "L":
        anchor = max(b[3] for b in after)
        swing = anchor - p_px
        leg = "up"
    else:
        anchor = min(b[4] for b in after)
        swing = p_px - anchor
        leg = "down"
    if swing <= 0:
        return None
    lo, hi = anchor - FIB * swing, anchor + FIB * swing
    legs = [wpiv[j + 1][0] - wpiv[j][0] for j in range(len(wpiv) - 1)]
    med = sorted(legs)[len(legs) // 2] if legs else 6
    return {"wpiv": wpiv, "wi": wi, "wt": wt, "leg": leg,
            "band": (min(lo, hi), max(lo, hi)), "n": len(weekly),
            "leg_len": len(weekly) - wi, "med_leg": max(med, 1)}


def _l1_signal(win, wl):
    legs = wl["leg_len"] / wl["med_leg"]
    conf = 0.5 + min(0.2, max(0.0, (legs - 0.7) * 0.2))
    return {"window_days": WIN_L1,
            "price_lo": round(wl["band"][0], 4), "price_hi": round(wl["band"][1], 4),
            "confidence": round(conf, 3), "level": "W"}


def _l2_refine(win, wl):
    """日线回调段精化: 最近日线 pivot 与周线笔反向且足够新 → 日线段投影与 L1 交集。"""
    dwin = win[-120:]
    dpiv = fractal_pivots(dwin, k=2, min_gap=5)
    if not dpiv:
        return None
    di, dt = dpiv[-1]
    opposes = (wl["leg"] == "up" and dt == "H") or (wl["leg"] == "down" and dt == "L")
    if not opposes or di < len(dwin) - 15:
        return None
    px = dwin[di][3 if dt == "H" else 4]
    seg = dwin[di:]
    if wl["leg"] == "up":
        anchor = min(b[4] for b in seg)
        swing = px - anchor
    else:
        anchor = max(b[3] for b in seg)
        swing = anchor - px
    if swing <= 0:
        return None
    lo, hi = anchor - FIB * swing, anchor + FIB * swing
    lo2 = max(lo, wl["band"][0])
    hi2 = min(hi, wl["band"][1])
    if lo2 >= hi2:
        return None
    # 退化带保护: 交集宽度不到 L1 的 MIN_L2_SHRINK 视为擦边, 回落 L1(见常量注释实证)
    l1w = wl["band"][1] - wl["band"][0]
    if l1w > 0 and (hi2 - lo2) < MIN_L2_SHRINK * l1w:
        return None
    return {"window_days": WIN_L2,
            "price_lo": round(lo2, 4), "price_hi": round(hi2, 4),
            "confidence": 0.85, "level": "D",
            "l1_band": [round(wl["band"][0], 4), round(wl["band"][1], 4)],
            "l1_window": WIN_L1}


def _l3_refine(minute, parent_band, leg_dir):
    """60分钟锚点(实验级, 无 walk-forward): 周线笔方向上的 60m 笔转折(L/H)
    且足够新 → 60m 段投影与父级带交集, 窗 ±2 交易日。"""
    if not minute or len(minute) < 150:
        return None
    mwin = minute[-300:]
    mpiv = fractal_pivots(mwin, k=2, min_gap=5)
    if not mpiv:
        return None
    di, dt = mpiv[-1]
    want = "L" if leg_dir == "up" else "H"
    if dt != want or di < len(mwin) - 24:
        return None
    px = mwin[di][3 if dt == "H" else 4]
    seg = mwin[di:]
    if dt == "L":
        anchor = max(b[3] for b in seg)
        swing = anchor - px
    else:
        anchor = min(b[4] for b in seg)
        swing = px - anchor
    if swing <= 0:
        return None
    lo, hi = anchor - FIB * swing, anchor + FIB * swing
    lo2 = max(lo, parent_band[0])
    hi2 = min(hi, parent_band[1])
    if lo2 >= hi2:
        return None
    # 退化带保护(同 _l2_refine): 交集不到父带的 MIN_L2_SHRINK 视为擦边, 回落父级
    pw = parent_band[1] - parent_band[0]
    if pw > 0 and (hi2 - lo2) < MIN_L2_SHRINK * pw:
        return None
    return {"window_days": WIN_L3,
            "price_lo": round(lo2, 4), "price_hi": round(hi2, 4),
            # 60分钟锚点为实验级(无 walk-forward 验证), 置信不得高于已验证的日线级(0.85),
            # 原为 0.9 —— 最窄的带标最高置信属虚假精确, 降为 0.8 保守值。
            "confidence": 0.8, "level": "M"}


def nested_signal(hist, minute=None):
    """signal_fn 契约: 只吃历史。返回 {window_days, price_lo, price_hi, confidence, level,...} 或 None。
    minute(60分钟K, 可选)存在时尝试 L3 锚点精化, 失败自动降级 L2/L1。"""
    win = hist[-800:]
    if len(win) < 150:
        return None
    wl = weekly_leg(resample_weekly(win))
    if wl is None:
        return None
    base = _l2_refine(win, wl) or _l1_signal(win, wl)
    if minute:
        try:
            l3 = _l3_refine(minute, (base["price_lo"], base["price_hi"]), wl["leg"])
        except Exception:
            l3 = None
        # 累积收窄保护: L3 相对 L1 宽度不足 MIN_L3_VS_L1 视为多层擦边退化, 回落父级(见常量注释)
        if l3:
            l1w = wl["band"][1] - wl["band"][0]
            l3w = l3["price_hi"] - l3["price_lo"]
            if l1w > 0 and l3w < MIN_L3_VS_L1 * l1w:
                l3 = None
        if l3:
            l3["l1_band"] = [round(wl["band"][0], 4), round(wl["band"][1], 4)]
            l3["l1_window"] = WIN_L1
            if base["level"] == "D":
                l3["l2_band"] = [base["price_lo"], base["price_hi"]]
                l3["l2_window"] = WIN_L2
            return l3
    return base


def l1_only_signal(hist):
    """消融基线: 只有周线级, 不做日线精化(用于量化区间套的收窄增益)。"""
    win = hist[-800:]
    if len(win) < 150:
        return None
    wl = weekly_leg(resample_weekly(win))
    if wl is None:
        return None
    return _l1_signal(win, wl)


def wf_eval(bars, signal_fn):
    """walk-forward: 每步只用 hist[:i]。
    hit_rate = 路径触带率: 未来 HORIZON×window_days 窗内任一收盘价落入价位带(宽松, 路径覆盖指标)。
    pivot_hit_rate = 真实转折落入率: 未来 HORIZON 日内 ≥3% zigzag 客观转折的收盘落入价位带(严格)。
    两者口径不同, 不可混用; 返回 {emitted, steps, hit_rate, pivot_hit_rate, mean_width_pct}。"""
    n = len(bars)
    start = max(int(n * WF_START), 30)
    emitted = steps = hits = pivot_hits = 0
    widths = []
    for i in range(start, n - 1):
        steps += 1
        sig = signal_fn(bars[:i + 1])
        if sig is None:
            continue
        if not (math.isfinite(sig["price_lo"]) and math.isfinite(sig["price_hi"])
                and sig["price_lo"] < sig["price_hi"] and sig["window_days"] > 0):
            continue
        emitted += 1
        widths.append(sig["price_hi"] / sig["price_lo"] - 1)
        fut = bars[i + 1:i + 1 + HORIZON]
        # 口径A(原): 路径触带——窗内任一收盘价落入价位带
        for j in range(1, min(HORIZON, n - 1 - i) + 1):
            b = bars[i + j]
            if j <= sig["window_days"] and sig["price_lo"] <= b[2] <= sig["price_hi"]:
                hits += 1
                break
        # 口径B(新增, 诚实): 真实 zigzag 转折落入——≥3% 客观转折收盘落入价位带
        piv = zigzag_pivots(fut, 0.03)
        if any(sig["price_lo"] <= fut[pi][2] <= sig["price_hi"] for pi, _dt, _tp in piv if pi > 0):
            pivot_hits += 1
    if not emitted:
        return None
    return {"steps": steps, "emitted": emitted,
            "hit_rate": round(hits / emitted, 4),
            "pivot_hit_rate": round(pivot_hits / emitted, 4),
            "mean_width_pct": round(sum(widths) / len(widths) * 100, 2)}


def g8_check(ns):
    return (ns is not None and ns.get("window_days", 0) > 0
            and all(math.isfinite(x) and x > 0 for x in ns["band"])
            and ns["band"][0] < ns["band"][1])


def main():
    print("=== P1-B2 缠论区间套引擎(W⊃D⊃M) ===")
    with open("data/indices.json", encoding="utf-8") as fp:
        payload = json.load(fp)

    evals, fatal, l3_status = {}, False, {}
    for key, idx in payload["indices"].items():
        bars = idx["klines"]
        ev_n = wf_eval(bars, nested_signal)
        ev_l1 = wf_eval(bars, l1_only_signal)
        if not ev_n or not ev_l1:
            print("  ❌ " + key + ": 信号 emitted=0, 无法评估")
            fatal = True
            continue
        shrink = round(1 - ev_n["mean_width_pct"] / ev_l1["mean_width_pct"], 4) if ev_l1["mean_width_pct"] else None
        evals[key] = {"nested": ev_n, "l1_only": ev_l1, "shrink_ratio": shrink, "method": METHOD}
        # L3 分钟锚点: 优雅降级(取不到就不启用, 不判失败)
        minute, msrc = None, "skipped"
        cfg = next((c for c in INDICES if c["key"] == key), None)
        if cfg:
            try:
                minute, msrc = fetch_minute(cfg["em"], cfg["yahoo"])
            except Exception as e:  # noqa: BLE001
                minute, msrc = None, "error %r" % e
        cur = nested_signal(bars, minute)
        if cur is None:
            print("  ❌ " + key + ": 当前结构不足, nested=None")
            fatal = True
            continue
        cur["band"] = [cur["price_lo"], cur["price_hi"]]
        # [P1 2026-12-30] L3 分钟源可用性写入数据本身(此前只打印到 CI 日志): 源不可用时
        # 区间套静默降级 W/D 级, 线上与本地复跑会出现"同为当日却一个 M 级一个 W 级",
        # 前端无法解释。写 l3_source / l3_applied 让数据自描述, 前端据此提示降级。
        cur["l3_source"] = msrc if msrc in ("eastmoney", "yahoo") else "unavailable"
        cur["l3_applied"] = (cur["level"] == "M")
        l3_status[key] = cur["l3_source"] if cur["l3_applied"] else ("source_unavailable" if cur["l3_source"] == "unavailable" else "refine_fallback")
        ok = g8_check(cur)
        print(("  ✅ " if ok else "  ❌ ") + key + ":G8 | 当前=%s级 ±%d日 band=%s 置信=%s | L3源=%s" % (
            cur["level"], cur["window_days"], cur["band"], cur["confidence"], msrc))
        if not ok:
            fatal = True
            continue
        idx["nested"] = cur
        print("    walk-forward: 嵌套 emitted=%d 命中 %.0f%% 带宽 %.2f%% | L1-only emitted=%d 命中 %.0f%% 带宽 %.2f%% | 收窄 %s" % (
            ev_n["emitted"], ev_n["hit_rate"] * 100, ev_n["mean_width_pct"],
            ev_l1["emitted"], ev_l1["hit_rate"] * 100, ev_l1["mean_width_pct"],
            ("%.0f%%" % (shrink * 100)) if shrink is not None else "n/a"))

    payload["nested_meta"] = {"version": "v2", "method": METHOD,
                              "win_l1": WIN_L1, "win_l2": WIN_L2, "win_l3": WIN_L3,
                              "l3_status": l3_status}
    if fatal:
        print("REAL_EXIT=1 区间套契约未全过, 不改写 indices.json")
        sys.exit(1)
    with open("data/indices.json", "w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=False, separators=(",", ":"))
    with open("data/nested_eval.json", "w", encoding="utf-8") as fp:
        json.dump(evals, fp, ensure_ascii=False, indent=1)
    print("REAL_EXIT=0 nested 已写入 %d 指数" % len(payload["indices"]))


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        os.makedirs("data", exist_ok=True)
        with open("data/nested_error.txt", "w", encoding="utf-8") as f:
            f.write("=== nested.py 崩溃 ===\n")
            traceback.print_exc(file=f)
        traceback.print_exc()
        sys.exit(1)
