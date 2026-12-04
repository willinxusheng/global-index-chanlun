#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1-B walk-forward 回测框架骨架

目标: 在接入任何预测信号之前, 先把"预测准确率怎么量"的地基打实。
纪律: 严禁 look-ahead; 调参集(train 70%)与验证集(val 30%)物理隔离;
     真实转折用 zigzag(≥3% 摆动)客观定义, 不依赖任何预测信号。

signal_fn 插槽约定 (P1-B 缠论递归接入时实现):
  输入: bars[:i]  (仅历史, 绝不包含未来)
  输出: {"window_days": ±N, "price_lo": x, "price_hi": y, "confidence": c}
        或 None (无信号)
评估: 信号窗与真实转折(时间/价位)的命中 → 覆盖率 × 带宽 trade-off。

REAL_EXIT 语义: 框架自检通过 = 0
"""
import json
import sys

sys.path.insert(0, "scripts")
from fetch_indices import fetch_em, INDICES, TZ_CN  # noqa: E402

HIST_LMT = 2600          # ~10 年日 K
TRAIN_RATIO = 0.70
ZIGZAG_PCT = 0.03        # 真实转折定义: ≥3% 摆动
PREDICT_HORIZON = 10     # 信号评估窗口: 10 个交易日


def zigzag_pivots(bars, pct=ZIGZAG_PCT, confirmed_only=False):
    """客观标注真实转折点: 收盘价摆动 ≥pct 的局部极值。返回 [(idx, date, 'H'|'L')]
    confirmed_only=True: 不把序列末端尚未出现 ≥pct 反向确认的极值点计为转折(look-ahead 防护)。"""
    pivots = []
    if len(bars) < 3:
        return pivots
    trend, ext_i, ext_v = 0, 0, bars[0][2]
    for i in range(1, len(bars)):
        c = bars[i][2]
        if trend >= 0:
            if c > ext_v:
                ext_i, ext_v = i, c
            elif ext_v / c - 1 >= pct:
                pivots.append((ext_i, bars[ext_i][0], "H" if trend > 0 or len(pivots) == 0 else "H"))
                trend, ext_i, ext_v = -1, i, c
        if trend <= 0:
            if c < ext_v or (trend == 0 and c < bars[ext_i][2]):
                ext_i, ext_v = i, c
            elif c / ext_v - 1 >= pct and trend == -1:
                pivots.append((ext_i, bars[ext_i][0], "L"))
                trend, ext_i, ext_v = 1, i, c
    if not confirmed_only:
        pivots.append((ext_i, bars[ext_i][0], "H" if trend >= 0 else "L"))
    # 去重排序
    seen, out = set(), []
    for p in sorted(pivots):
        if p[0] not in seen:
            seen.add(p[0]); out.append(p)
    return out


def default_signal(hist_bars):
    """信号插槽: P1-B 缠论递归接入前恒返 None。签名即契约: 只吃历史。"""
    return None


def walk_forward(bars, signal_fn=default_signal):
    """滚动评估: 每一步只用 bars[:i] 产信号, 与其后 horizon 内真实转折比对。
    返回评估记录列表 (信号为 None 时不计命中, 只计 no-signal 步数)。"""
    n = len(bars)
    start = max(int(n * 0.5), 30)
    records = []
    for i in range(start, n - 1):
        sig = signal_fn(bars[:i + 1])
        if sig is None:
            records.append({"i": i, "hit": None})
            continue
        # 评估: horizon 内是否有真实转折落入信号窗 (时间窗 ±window_days, 价位带 [lo,hi])
        future = bars[i + 1: i + 1 + PREDICT_HORIZON]
        hit = False
        for j, b in enumerate(future, start=1):
            if abs(j) <= sig.get("window_days", 0) and sig["price_lo"] <= b[2] <= sig["price_hi"]:
                hit = True
                break
        records.append({"i": i, "hit": hit, "width": sig["price_hi"] / sig["price_lo"] - 1})
    return records


def main():
    print("=== P1-B walk-forward 骨架自检 ===")
    any_fail = False
    summary = {}
    for cfg in INDICES:
        key = cfg["key"]
        em = fetch_em(cfg["em"], HIST_LMT)
        bars = em["klines"]
        n = len(bars)
        split = int(n * TRAIN_RATIO)
        train, val = bars[:split], bars[split:]

        piv_train = zigzag_pivots(train)
        piv_val = zigzag_pivots(val)
        rec_train = walk_forward(train)
        rec_val = walk_forward(val)

        # 框架自检: 数据量 / 划分无重叠 / zigzag 有输出 / walk-forward 有步数
        checks = [
            n >= HIST_LMT * 0.5,
            train[-1][0] < val[0][0],
            len(piv_train) > 5 and len(piv_val) > 5,
            len(rec_train) > 100 and len(rec_val) > 100,
        ]
        ok = all(checks)
        summary[key] = {"bars": n, "split": train[-1][0] + "->" + val[0][0],
                        "pivots": (len(piv_train), len(piv_val)),
                        "wf_steps": (len(rec_train), len(rec_val)), "ok": ok}
        print("  %s %-9s bars=%d 划分=%s zigzag=%s walk-forward=%s %s" % (
            "✅" if ok else "❌", key, n, summary[key]["split"],
            summary[key]["pivots"], summary[key]["wf_steps"],
            "" if ok else "(checks=%s)" % checks))
        any_fail = any_fail or not ok

    print("=== 骨架自检: %s ===" % ("通过, 信号插槽 default_signal 恒返 None, 待缠论递归接入" if not any_fail else "失败"))
    # 调参/验证划分结果落盘, 供 P1-B 信号开发时锁定同一口径
    import os
    os.makedirs("data", exist_ok=True)
    with open("data/backtest_skeleton.json", "w", encoding="utf-8") as f:
        json.dump({"skeleton": "walk-forward-v0", "train_ratio": TRAIN_RATIO,
                   "zigzag_pct": ZIGZAG_PCT, "horizon": PREDICT_HORIZON,
                   "summary": summary}, f, ensure_ascii=False, indent=1)
    print("REAL_EXIT=%d" % (1 if any_fail else 0))
    sys.exit(1 if any_fail else 0)


if __name__ == "__main__":
    main()
