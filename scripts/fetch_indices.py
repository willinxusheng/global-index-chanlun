#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""global-index-chanlun 取数脚本 (P1-A, 三源降级版)

主源选择(每指数独立): 存活源中 K 线数量最多者优先, 数量并列时按 东财 → 腾讯 → Yahoo 顺序。
  - 这是刻意设计: Yahoo 常返回 ~2500 根(10 年), 东财/腾讯 lmt=550(2 年), 择优可保全回测样本长度。
  - 实际线上 6/6 指数主源=yahoo(样本最全); 东财在 CI 常被封锁、腾讯仅覆盖 A/HK/US 4 指数。
  - 源可达性: 东财 6 指数全覆盖(1.000001/100.HSI/100.SPX/100.NDX/100.KS11/100.N225)、
    腾讯 A/HK/US 4 指数(sh000001/hkHSI/usINX/usIXIC)、Yahoo 6 指数全覆盖兜底。
每源重试 3 次。主源确定后, 若有第二源则做 G5 交叉验证; 仅单源存活时记录"降级"标记并在 data/indices.json 打 single_source 告警。

门禁: G0 至少一源可达 / G1 数据量 / G2 日期递增 / G3 新鲜度 / G4 OHLC / G5 交叉验证 /
     G6 无NaN。全绿才写 data/indices.json; 失败时写 data/fetch_error.txt 供 CI 回传诊断。
"""
import json
import math
import os
import random
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

TZ_CN = timezone(timedelta(hours=8))
# 2000 根 ≈ 8 年: 东财/腾讯/yahoo 单源均可独立撑起长历史。
# 原 LIMIT=550 时历史长度实际只由 yahoo(10y) 供给, yahoo 一挂主源切到东财就只剩 550 根,
# 回测样本骤减 → divergence 样本不足 REAL_EXIT=1 → 整个 CI 红、Pages 停止部署。
LIMIT = 2000
CROSS_TOL = 0.006
CROSS_MIN_RATIO = 0.95
FRESH_DAYS = 7
RETRY = 3

# 各市场"收盘定稿"时刻(市场本地时区, 含数据源定稿缓冲)。
# 早于此刻的"当日 bar"一律视为盘中快照, 必须丢弃:
# 根因实测 2026-12-10 —— CI 在北京 09:04 跑到(东京/首尔 10:04 盘中),
# yahoo 返回当日未收盘快照被当完整日K写入, n225 收盘虚高 257.5 点(60071.54 vs 真实 59814.04),
# ks11 虚高 28.7 点(5379.78 vs 5351.09), 且伪造出"数据已到 12-10"的假新鲜度。
CLOSE_GRACE = {
    "sh": (15, 10),     # 上证 15:00 CST
    "hsi": (16, 10),    # 恒生 16:00 HKT
    "spx": (16, 10),    # 标普 16:00 ET
    "ndx": (16, 10),    # 纳指 16:00 ET
    "ks11": (15, 40),   # KOSPI 15:30 KST
    "n225": (15, 10),   # 日经 15:00 JST
}


def drop_unclosed_today(bars, cfg, now_cn):
    """丢弃"该市场当日尚未收盘"的末根 bar(盘中快照污染)。
    必须在 merge_fresh_tail 之后调用: 主源+辅助源融合都可能带入盘中 bar。
    返回 (bars, dropped_date|None)。"""
    if not bars or len(bars) < 2:
        return bars, None
    try:
        local = now_cn.astimezone(ZoneInfo(cfg["tz"]))
    except Exception:
        return bars, None
    hh, mm = CLOSE_GRACE.get(cfg["key"], (23, 59))
    if bars[-1][0] == local.date().isoformat() and (local.hour, local.minute) < (hh, mm):
        return bars[:-1], bars[-1][0]
    return bars, None


INDICES = [
    {"key": "sh",   "name": "上证指数",  "em": "1.000001", "tx": "sh000001", "yahoo": "000001.SS", "market": "A股", "tz": "Asia/Shanghai"},
    {"key": "hsi",  "name": "恒生指数",  "em": "100.HSI",  "tx": "hkHSI",    "yahoo": "%5EHSI",    "market": "港股", "tz": "Asia/Hong_Kong"},
    {"key": "spx",  "name": "标普500",   "em": "100.SPX",  "tx": "usINX",    "yahoo": "%5EGSPC",   "market": "美股", "tz": "US/Eastern"},
    {"key": "ndx",  "name": "纳斯达克",  "em": "100.NDX",  "tx": "usIXIC",   "yahoo": "%5EIXIC",   "market": "美股", "tz": "US/Eastern"},
    {"key": "ks11", "name": "韩国KOSPI", "em": "100.KS11", "tx": None,       "yahoo": "%5EKS11",   "market": "韩股", "tz": "Asia/Seoul"},
    {"key": "n225", "name": "日经225",   "em": "100.N225", "tx": None,       "yahoo": "%5EN225",   "market": "日股", "tz": "Asia/Tokyo"},
]

EM_URL = ("https://push2his.eastmoney.com/api/qt/stock/kline/get"
          "?secid={secid}&fields1=f1,f2,f3,f4,f5,f6"
          "&fields2=f51,f52,f53,f54,f55,f56,f57,f58"
          "&klt=101&fqt=1&end=20500101&lmt={lmt}")
TX_URL = ("https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
          "?param={code},day,,,{lmt},qfq")
# yahoo 双 host: query1/query2 同一数据不同入口, 单 host 限流/超时可直接换 host,
# 缓解 ks11/n225 实际只有 "东财(常被封锁)+yahoo" 双源、yahoo 一挂即单源的脆弱性。
YH_HOSTS = ("https://query1.finance.yahoo.com", "https://query2.finance.yahoo.com")
YH_PATH = "/v8/finance/chart/{sym}?range={rng}&interval=1d"

UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 global-index-chanlun/1.0"


def http_get_json(url: str, timeout: int = 20):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def with_retry(fn, *args, tag="", errors=None):
    # 退避加长 + 随机抖动: CI 上东财常被限流(429/连接重置), 固定短间隔容易连续撞墙
    for attempt in range(RETRY):
        try:
            return fn(*args)
        except Exception as e:  # noqa: BLE001
            if errors is not None:
                errors.append("%s retry%d: %r" % (tag, attempt + 1, e))
            time.sleep(min(9.0, 2.0 * (attempt + 1)) + random.random())
    return None


def fetch_em(secid: str, lmt: int):
    raw = http_get_json(EM_URL.format(secid=secid, lmt=lmt))
    data = (raw or {}).get("data") or {}
    klines = []
    for line in data.get("klines") or []:
        p = line.split(",")
        klines.append([p[0], float(p[1]), float(p[2]), float(p[3]), float(p[4]), float(p[5])])
    return {"klines": klines, "meta": "em total=%s" % data.get("dktotal")}


def fetch_tx(code: str, lmt: int):
    raw = http_get_json(TX_URL.format(code=code, lmt=lmt))
    node = (((raw or {}).get("data") or {}).get(code) or {})
    out = []
    # qfq 请求下腾讯对个股返回 qfqday、对指数/港股返回 day; 只读 day 会让个股源静默返空
    for p in (node.get("qfqday") or node.get("day") or []):
        out.append([p[0], float(p[1]), float(p[2]), float(p[3]), float(p[4]), float(p[5])])
    return {"klines": out, "meta": "tx bars=%d" % len(out)}


def fetch_yahoo(sym: str, lmt: int):
    rng = "2y" if lmt <= 520 else "10y"
    raw, last_err = None, None
    for host in YH_HOSTS:
        try:
            raw = http_get_json(host + YH_PATH.format(sym=sym, rng=rng))
            break
        except Exception as e:  # noqa: BLE001 — 换 host 再试, 最后一次错误上交 with_retry
            last_err = e
    if raw is None:
        raise last_err
    r = ((raw or {}).get("chart") or {}).get("result") or []
    if not r:
        raise ValueError("yahoo empty result")
    node = r[0]
    ts = node.get("timestamp") or []
    q = ((node.get("indicators") or {}).get("quote") or [{}])[0]
    from datetime import datetime as _dt, timezone as _tz
    out = []
    fields = ("open", "close", "high", "low", "volume")
    arrs = {f: (q.get(f) or [None] * len(ts)) for f in fields}
    for i, t in enumerate(ts):
        o, c, h, lo, v = arrs["open"][i], arrs["close"][i], arrs["high"][i], arrs["low"][i], arrs["volume"][i]
        if None in (o, c, h, lo):
            continue
        d = _dt.fromtimestamp(t, _tz.utc).strftime("%Y-%m-%d")
        out.append([d, float(o), float(c), float(h), float(lo), float(v or 0)])
    seen = {}
    for k in out:
        seen[k[0]] = k
    return {"klines": [seen[d] for d in sorted(seen)], "meta": "yahoo bars=%d" % len(out)}


def gate_report(name: str, ok: bool, detail: str, results: list):
    results.append({"gate": name, "ok": ok, "detail": detail})
    print(("  ✅ " if ok else "  ❌ ") + name + " | " + detail)


def cross_check(main_k, other_k):
    other_map = {k[0]: k[2] for k in other_k}
    common = [k for k in main_k if k[0] in other_map and other_map[k[0]]][-30:]
    if not common:
        return 0.0, float("inf")
    passed, max_dev = 0, 0.0
    for k in common:
        dev = abs(k[2] - other_map[k[0]]) / other_map[k[0]]
        max_dev = max(max_dev, dev)
        if dev <= CROSS_TOL:
            passed += 1
    return passed / len(common), max_dev


def _seam_sigma_pct(main_bars, lookback=250):
    """主源近 lookback 日单日收益标准差(百分比), 用于自适应跳空阈值。不足则保守回退。"""
    win = main_bars[-lookback:]
    rets = []
    for i in range(1, len(win)):
        if win[i - 1][2] > 0:
            rets.append(abs(win[i][2] / win[i - 1][2] - 1))
    if len(rets) < 20:
        return 1.5
    m = sum(rets) / len(rets)
    var = sum((r - m) ** 2 for r in rets) / len(rets)
    return max(0.5, (var ** 0.5) * 100)


def merge_fresh_tail(main_bars, others, got):
    """主源按数量择优(保留长历史), 但若辅助源有更新的bar, 交叉验证通过后补齐末端。
    根因: yahoo 常滞留2-3日且K线最多, 纯'数量优先'会选中滞后主源, 看板显示旧数据。
    修复: 用最新辅助源的增量bar补齐(仅追加晚于主源末日期的bar), 不破坏长历史。
    仅在重叠区价格口径一致(G5 通过率>=阈值)时融合, 防复权口径不同导致价格跳变。
    返回 (bars, tail_source, added_count, reject_reason)。

    [P0 接缝跳空闸] 原实现只在重叠区校验整体通过率, 却无差别接受末端所有增量 bar;
    辅助源末根若单日错价(+20%)或复权口径跳变(+15%)会被静默写入, 且 downstream G5
    拿"融合后(含坏bar)"与"同一来源"比对, 恰恰查不出(故障注入 2026-12-11 实证)。
    故逐根校验新增 bar 相对前一根的日收益, 超 max(8%, 7σ) 即拒整段融合(宁缺毋滥:
    主源滞后但正确, 前端已逐市场滞后告警兜底), 并从返回值带出拒绝原因供诊断。"""
    if not others or not main_bars:
        return main_bars, None, 0, None
    main_last = main_bars[-1][0]
    # 末日期最新的辅助源
    cands = [(n, got[n]["klines"]) for n in others if got[n]["klines"]]
    if not cands:
        return main_bars, None, 0, None
    best_src, best_bars = max(cands, key=lambda t: t[1][-1][0])
    if best_bars[-1][0] <= main_last:
        return main_bars, None, 0, None
    ratio, _maxdev = cross_check(main_bars, best_bars)
    if ratio < CROSS_MIN_RATIO:
        return main_bars, None, 0, "重叠区口径不一致(通过率%.0f%%)" % (ratio * 100)

    # 待补的增量 bar(晚于主源末根)
    seen = {b[0] for b in main_bars}
    new_bars = [b for b in best_bars if b[0] > main_last and b[0] not in seen]
    if not new_bars:
        return main_bars, None, 0, None

    # 接缝跳空闸: prev_close 从主源末根接起, 逐根检查新增 bar 的日收益
    thr = max(0.08, 7.0 * _seam_sigma_pct(main_bars) / 100.0)
    prev_close = main_bars[-1][2]
    for b in new_bars:
        if prev_close > 0:
            step = abs(b[2] / prev_close - 1)
            if step > thr:
                return main_bars, None, 0, (
                    "接缝跳空 %.1f%% > 阈值 %.1f%% (源%s %s close %.2f vs 前值 %.2f)" % (
                        step * 100, thr * 100, best_src, b[0], b[2], prev_close))
        prev_close = b[2]

    for b in new_bars:
        main_bars.append(b)
    main_bars.sort(key=lambda b: b[0])
    return main_bars, best_src, len(new_bars), None


def main():
    now = datetime.now(TZ_CN)
    print("=== global-index-chanlun 取数 " + now.strftime("%Y-%m-%d %H:%M:%S") + " CST ===")
    results, diag = [], []
    out_indices = {}
    fatal = False

    for cfg in INDICES:
        key = cfg["key"]
        print("-- " + cfg["name"] + " (" + key + ") --")
        sources = {"eastmoney": (fetch_em, cfg["em"]), "tencent": (fetch_tx, cfg["tx"]), "yahoo": (fetch_yahoo, cfg["yahoo"])}
        got = {}
        for sname in ("eastmoney", "tencent", "yahoo"):
            fn, arg = sources[sname]
            if arg is None:
                continue
            r = with_retry(fn, arg, LIMIT, tag=key + "/" + sname, errors=diag)
            if r and r["klines"]:
                got[sname] = r
        if not got:
            gate_report(key + ":G0-源可达", False,
                        "三源全失败; " + "; ".join(d for d in diag if d.startswith(key + "/"))[-300:], results)
            fatal = True
            continue

        # 主源择优: 存活源中数据量最多者(并列时按 东财>腾讯>Yahoo 优先级)
        prio = {"eastmoney": 0, "tencent": 1, "yahoo": 2}
        main_name = sorted(got, key=lambda n: (-len(got[n]["klines"]), prio[n]))[0]
        bars = list(got[main_name]["klines"])   # 复制: 融合 append 不污染 got 原始源
        others = [n for n in got if n != main_name]

        # 新鲜度融合: 主源保留长历史, 但用交叉验证通过的新鲜源补齐末端增量bar。
        # 防"数量优先选中滞后yahoo"导致看板显示旧数据(实测滞后2个交易日)。
        pre_last = bars[-1][0] if bars else ""
        bars, tail_src, tail_added, tail_reject = merge_fresh_tail(bars, others, got)
        tail_note = (" | 末端补齐 +%d根(源%s): %s→%s" % (tail_added, tail_src, pre_last, bars[-1][0])) if tail_added else ""
        if tail_reject:
            tail_note += " | ⚠拒绝融合: " + tail_reject
        # 收盘闸门: 融合后仍可能带当日盘中快照(亚洲市场在 CI 运行时正盘中), 必须剔除
        bars, intraday_dropped = drop_unclosed_today(bars, cfg, now)
        drop_note = (" | ⏳丢弃盘中未收盘 bar %s" % intraday_dropped) if intraday_dropped else ""

        gate_report(key + ":G0-源可达", True,
                    "主源 %s (%s); 存活源 %s%s%s" % (main_name, got[main_name]["meta"], ",".join(got) or "-", tail_note, drop_note), results)
        gate_report(key + ":G1-数据量", len(bars) >= 500, "拿到 %d 根日K" % len(bars), results)
        dates = [b[0] for b in bars]
        inc = all(dates[i] < dates[i + 1] for i in range(len(dates) - 1))
        gate_report(key + ":G2-日期递增", inc, "首 %s 末 %s" % (dates[0] if dates else "-", dates[-1] if dates else "-"), results)
        last_date = dates[-1] if dates else ""
        fresh = False
        try:
            ld = datetime.strptime(last_date, "%Y-%m-%d").replace(tzinfo=TZ_CN)
            fresh = (now - ld) <= timedelta(days=FRESH_DAYS)
        except ValueError:
            pass
        gate_report(key + ":G3-新鲜度", fresh, "末根 %s, 容差 %d 天" % (last_date, FRESH_DAYS), results)
        bad = sum(1 for b in bars if not (b[4] <= min(b[1], b[2]) and max(b[1], b[2]) <= b[3] and min(b[1], b[4]) > 0))
        gate_report(key + ":G4-OHLC合法", bad == 0, "异常 %d / %d 根" % (bad, len(bars)), results)

        if others:
            best = None
            for oname in others:
                ratio, maxdev = cross_check(bars, got[oname]["klines"])
                if best is None or ratio > best[1]:
                    best = (oname, ratio, maxdev)
            gate_report(key + ":G5-双源交叉", best[1] >= CROSS_MIN_RATIO,
                        "对源 %s 通过率 %.0f%% (阈值95%%), 最大偏差 %.3f%%" % (best[0], best[1] * 100, best[2] * 100), results)
        else:
            # 单源降级: 不判红(否则该市场被剔除), 但 detail 显式标注 + single_source 字段,
            # 让前端/下游能看到"零交叉验证"风险, 不再静默放行。
            gate_report(key + ":G5-双源交叉", True, "⚠️ 单源降级: 仅 %s 存活, 无交叉验证(数据风险偏高)" % main_name, results)

        has_bad = any(math.isnan(x) or math.isinf(x) for b in bars for x in b[1:])
        gate_report(key + ":G6-无NaN", not has_bad, "%d 根全部可序列化" % len(bars), results)

        if all(r["ok"] for r in results if r["gate"].startswith(key + ":")):
            out_indices[key] = {
                "name": cfg["name"], "market": cfg["market"], "tz": cfg["tz"],
                "source": main_name, "sources_alive": list(got), "backup": cfg["tx"],
                "single_source": len(got) < 2,
                "tail_filled": tail_added > 0, "tail_source": tail_src, "tail_added": tail_added,
                "pre_fill_last_date": pre_last, "intraday_dropped": intraday_dropped,
                "last_date": last_date, "count": len(bars), "klines": bars,
            }
        else:
            fatal = True

    ok_gates = sum(1 for r in results if r["ok"])
    print("=== 门禁汇总: %d/%d 绿 ===" % (ok_gates, len(results)))
    payload = {
        "generated_at": now.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
        "contract": {"version": "p1a", "kline": ["date", "open", "close", "high", "low", "volume"], "bars": LIMIT},
        "indices": out_indices,
    }
    os.makedirs("data", exist_ok=True)
    if fatal:
        with open("data/fetch_error.txt", "w", encoding="utf-8") as f:
            f.write("=== %s 门禁 %d/%d 绿 ===\n" % (now.strftime("%Y-%m-%d %H:%M:%S"), ok_gates, len(results)))
            f.write("\n".join("%s %s | %s" % ("OK " if r["ok"] else "FAIL", r["gate"], r["detail"]) for r in results))
            f.write("\n\n=== 重试诊断(最多200条) ===\n" + "\n".join(diag[-200:]))
        print("REAL_EXIT=1 门禁未全绿, 诊断已写 data/fetch_error.txt")
        sys.exit(1)

    with open("data/indices.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    print("REAL_EXIT=0 data/indices.json 写盘成功 (%d 指数)" % len(out_indices))


if __name__ == "__main__":
    main()
