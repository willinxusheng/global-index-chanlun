#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1-B2 共振层: 6 指数转折点时间聚类 + 共振增益回测

口径(与 README P1-B 设计一致):
- 真实转折: zigzag(≥3% 摆动)客观标注, 不依赖任何预测信号
- 聚类: 全市场转折事件按日期排序, 同向(type)且与簇起点间隔 ≤3 自然日 → 一簇;
  每市场每簇只计一次(取该市场簇内首个转折), ≥3 市场同向 = 共振簇
- 回测增益: 共振簇 vs 孤立转折(簇大小=1), 前瞻 10 个交易日收益的
  反转命中率(顶部簇→期望下跌 / 底部簇→期望上涨)与平均收益。
  共振若真有增益, 反转命中率应显著高于孤立基线 —— 数字说话, 提不动就如实报告。
- 时间对齐用自然日(各国交易日历不同, 不按 K 线序号对齐, 防假共振)

门禁 G9: 聚类总数/共振簇数达到下限, 前瞻收益全有限。
输入 data/indices.json; 输出 data/resonance.json。失败 REAL_EXIT=1。
"""
import json
import math
import os
import sys
import traceback
from datetime import date

sys.path.insert(0, "scripts")
from backtest_skeleton import zigzag_pivots  # noqa: E402
from predict import RES_ACTIVE_DAYS, RES_DECAY, res_bias, resonance_clusters  # noqa: E402

WINDOW_DAYS = 3     # 同向转折 ±3 自然日(聚类窗, 不是活跃窗)
MIN_MARKETS = 3     # ≥3 市场同向 = 共振
FWD = 10            # 前瞻收益窗口(交易日)
ZIG_PCT = 0.03
# 活跃窗(自然日, 自簇末 pivot 起) 与衰减天数: 必须与 predict.py 的 RES_ACTIVE_DAYS / RES_DECAY 一致。
# 此前 active 误用 WINDOW_DAYS(3天) → 12-17 底部簇到 12-24(7天) 时面板显示"无活跃共振窗口",
# 而 forecast.res_bias 仍为 +0.53(12天窗) → 前端自相矛盾(2026-12-24 修复)。
ACTIVE_DAYS = 12
DECAY_DAYS = 10
assert ACTIVE_DAYS == RES_ACTIVE_DAYS and DECAY_DAYS == RES_DECAY, \
    "活跃窗/衰减天数必须与 predict.py 一致"  # 常量漂移直接崩, 不静默出矛盾数据
METHOD = "pivot-cluster resonance v1"


def parse(d):
    return date.fromisoformat(d)


def build_clusters(payload):
    """全市场转折事件 → 时间聚类。返回 (all_clusters, events_sorted)。"""
    events = []
    for key, idx in payload["indices"].items():
        for pi, dt, tp in zigzag_pivots(idx["klines"], ZIG_PCT, confirmed_only=True):
            events.append({"date": parse(dt), "market": key, "type": tp, "i": pi})
    events.sort(key=lambda e: (e["date"], e["market"]))
    clusters = []
    for e in events:
        if clusters and clusters[-1]["type"] == e["type"] \
                and (e["date"] - clusters[-1]["t0"]).days <= WINDOW_DAYS \
                and e["market"] not in clusters[-1]["members"]:
            clusters[-1]["members"][e["market"]] = e
            clusters[-1]["t1"] = max(clusters[-1]["t1"], e["date"])
        else:
            clusters.append({"t0": e["date"], "t1": e["date"], "type": e["type"],
                             "members": {e["market"]: e}})
    out = []
    for c in clusters:
        out.append({"t0": c["t0"], "t1": c["t1"], "type": c["type"],
                    "markets": sorted(c["members"].keys()), "members": c["members"]})
    return out


def forward_stats(cluster, payload, expect_sign):
    """簇的前瞻收益: 每成员市场 pivot 后 FWD 交易日收益。
    返回 {fwd_mean, hit, n} 或 None(样本不足)。expect_sign: top=-1 / bottom=+1。"""
    rets = []
    for mkt, e in cluster["members"].items():
        bars = payload["indices"][mkt]["klines"]
        i = e["i"]
        if i + FWD >= len(bars):
            continue
        r = bars[i + FWD][2] / bars[i][2] - 1
        if math.isfinite(r):
            rets.append(r)
    if not rets:
        return None
    mean = sum(rets) / len(rets)
    hits = sum(1 for r in rets if r * expect_sign > 0)
    return {"fwd_mean": mean, "hit_rate": hits / len(rets), "n": len(rets)}


def main():
    print("=== P1-B2 共振层(转折聚类 × 增益回测) ===")
    with open("data/indices.json", encoding="utf-8") as fp:
        payload = json.load(fp)

    clusters = build_clusters(payload)
    res = [c for c in clusters if len(c["markets"]) >= MIN_MARKETS]
    iso = [c for c in clusters if len(c["markets"]) == 1]
    print("  聚类: 总簇 %d | 共振簇(≥%d市场) %d | 孤立转折 %d" % (
        len(clusters), MIN_MARKETS, len(res), len(iso)))

    stats = {}
    fatal = False
    for tp, sign, name in (("H", -1, "top"), ("L", 1, "bottom")):
        rc = [c for c in res if c["type"] == tp]
        ic = [c for c in iso if c["type"] == tp]
        rs = [forward_stats(c, payload, sign) for c in rc]
        iss = [forward_stats(c, payload, sign) for c in ic]
        rs = [s for s in rs if s]
        iss = [s for s in iss if s]
        if not rs or not iss:
            print("  ❌ %s: 共振/孤立样本不足 (res=%d iso=%d)" % (name, len(rs), len(iss)))
            fatal = True
            continue
        r_hit = sum(s["hit_rate"] * s["n"] for s in rs) / sum(s["n"] for s in rs)
        i_hit = sum(s["hit_rate"] * s["n"] for s in iss) / sum(s["n"] for s in iss)
        r_mean = sum(s["fwd_mean"] * s["n"] for s in rs) / sum(s["n"] for s in rs)
        i_mean = sum(s["fwd_mean"] * s["n"] for s in iss) / sum(s["n"] for s in iss)
        stats[name] = {"clusters": len(rc), "isolated": len(ic),
                       "hit_rate": round(r_hit, 4), "isolated_hit_rate": round(i_hit, 4),
                       "fwd_mean": round(r_mean, 6), "isolated_fwd_mean": round(i_mean, 6),
                       "gain_pct": round((r_hit - i_hit) * 100, 2)}
        print("  %s簇: %d 个(孤立 %d) | 反转命中 %.0f%% vs 基线 %.0f%% (增益 %+0.1fpp) | 前瞻10日均值 %+.2f%% vs %+.2f%%" % (
            name, len(rc), len(ic), r_hit * 100, i_hit * 100,
            (r_hit - i_hit) * 100, r_mean * 100, i_mean * 100))

    g9 = (len(clusters) >= 20 and len(res) >= 3 and not fatal
          and all(math.isfinite(v) for s in stats.values()
                  for v in (s["hit_rate"], s["isolated_hit_rate"], s["fwd_mean"], s["isolated_fwd_mean"])))
    print("  %s G9-共振统计" % ("✅" if g9 else "❌"))
    if not g9:
        print("REAL_EXIT=1 共振统计未达门禁")
        sys.exit(1)

    def evt(c, s):
        d = {"t0": c["t0"].isoformat(), "t1": c["t1"].isoformat(),
             "type": c["type"], "markets": c["markets"], "size": len(c["markets"])}
        if s:
            d["fwd_mean"] = round(s["fwd_mean"] * 100, 2)
            d["hit"] = s["hit_rate"] >= 0.5
        return d

    last_date = max(parse(idx["last_date"]) for idx in payload["indices"].values())
    recent = [evt(c, forward_stats(c, payload, -1 if c["type"] == "H" else 1))
              for c in sorted(res, key=lambda c: c["t0"])[-25:]]

    # [P0 口径门禁 2026-12-25] 逐市场核对 predict.py 写入的 forecast.res_bias 与
    # 用同一共振簇 + 同一公式、按"该市场自己的末日期"独立复算的值一致。
    # 根因: active 原用全市场 max(last_date) 算 age/weight/bias_contrib, 而 predict.res_bias
    # 用各市场自己的 last_date; 跨市场末日期不同步时(如美股停 12-23、亚股到 12-24)
    # 面板隐含权重 0.30, 滞后市场却按 age=6 得 bias 0.533 -> "共振在场"判定与展示打架。
    # 这是 12-24 修的"活跃窗口径不一致"的同类残留, 故用硬门禁防再次漂移。
    res_map = resonance_clusters(payload)
    drift = []
    for k, idx in payload["indices"].items():
        got = (idx.get("forecast") or {}).get("res_bias")
        want = round(res_bias(res_map.get(k), idx["last_date"]), 3)
        if got is None or abs(got - want) > 0.002:
            drift.append("%s forecast=%s 独立复算=%s" % (k, got, want))
    if drift:
        print("  ❌ 共振偏斜口径漂移: " + "; ".join(drift))
        print("REAL_EXIT=1 共振口径与 predict.py 不一致")
        sys.exit(1)
    print("  ✅ 共振偏斜口径门禁: %d/%d 市场 forecast.res_bias 与独立复算一致"
          % (len(payload["indices"]), len(payload["indices"])))

    def active_evt(c):
        """活跃共振条目: 与 predict.py res_bias 同口径(12天窗, weight=max(0,1-age/10))。
        bias_by_market 取 predict.py 已写入的逐市场权威值, 消除跨市场末日期不同步时的数值矛盾。"""
        d = evt(c, forward_stats(c, payload, -1 if c["type"] == "H" else 1))
        age = (last_date - c["t1"]).days
        w = max(0.0, 1.0 - age / DECAY_DAYS)
        d["age_days"] = age
        d["weight"] = round(w, 3)
        d["bias_contrib"] = round((1.0 if c["type"] == "L" else -1.0) * w * min(len(c["markets"]) / 3.0, 1.5), 3)
        d["bias_by_market"] = {
            m: ((payload["indices"].get(m) or {}).get("forecast") or {}).get("res_bias")
            for m in c["markets"]
        }
        return d

    # weight == 0 (age >= DECAY_DAYS) 时 res_bias 贡献为 0, 不算活跃
    active = [active_evt(c) for c in res
              if (last_date - c["t1"]).days <= ACTIVE_DAYS and (last_date - c["t1"]).days < DECAY_DAYS]
    miss = [(a["t1"], m) for a in active for m, v in a["bias_by_market"].items() if v is None]
    if miss:
        print("  ❌ 活跃共振成员缺 forecast.res_bias: " + str(miss))
        print("REAL_EXIT=1 共振面板无法与次日卡对齐")
        sys.exit(1)

    out = {"generated_at": payload["generated_at"], "method": METHOD,
           "params": {"window_days": WINDOW_DAYS, "min_markets": MIN_MARKETS,
                      "fwd": FWD, "zigzag_pct": ZIG_PCT,
                      "active_days": ACTIVE_DAYS, "decay_days": DECAY_DAYS},
           "stats": stats,
           "n_clusters": len(clusters), "n_resonance": len(res),
           "events": recent, "active": active}
    with open("data/resonance.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    print("REAL_EXIT=0 resonance.json 已写入 (events=%d active=%d)" % (len(recent), len(active)))


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        os.makedirs("data", exist_ok=True)
        with open("data/resonance_error.txt", "w", encoding="utf-8") as f:
            f.write("=== resonance.py 崩溃 ===\n")
            traceback.print_exc(file=f)
        traceback.print_exc()
        sys.exit(1)
