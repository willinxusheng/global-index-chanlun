#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""global-index-chanlun 取数脚本 (P1-A)

主源: 东方财富 push2his (6 指数全覆盖)
备源: 腾讯 ifzq fqkline (A股/港股/美股交叉验证)

六道门禁 G1-G6, 全绿才写 data/indices.json; 任何一道失败 REAL_EXIT=1
输出契约: data/indices.json = {generated_at, contract, indices:{key:{...klines}}}
klines 元素: [date, open, close, high, low, volume]
"""
import json
import math
import sys
import urllib.request
from datetime import datetime, timedelta, timezone

TZ_CN = timezone(timedelta(hours=8))
LIMIT = 550          # 前端约 2.2 年日 K
CROSS_TOL = 0.006    # 双源收盘价交叉验证容差 0.6%
CROSS_MIN_RATIO = 0.95  # 交叉样本中至少 95% 通过
FRESH_DAYS = 7       # 交易日历容差(节假日/周末)

INDICES = [
    {"key": "sh",   "name": "上证指数",  "em": "1.000001", "tx": "sh000001", "market": "A股", "tz": "Asia/Shanghai"},
    {"key": "hsi",  "name": "恒生指数",  "em": "100.HSI",  "tx": "hkHSI",    "market": "港股", "tz": "Asia/Hong_Kong"},
    {"key": "spx",  "name": "标普500",   "em": "100.SPX",  "tx": "usINX",    "market": "美股", "tz": "US/Eastern"},
    {"key": "ndx",  "name": "纳斯达克",  "em": "100.NDX",  "tx": "usIXIC",   "market": "美股", "tz": "US/Eastern"},
    {"key": "ks11", "name": "韩国KOSPI", "em": "100.KS11", "tx": None,       "market": "韩股", "tz": "Asia/Seoul"},
    {"key": "n225", "name": "日经225",   "em": "100.N225", "tx": None,       "market": "日股", "tz": "Asia/Tokyo"},
]

EM_URL = ("https://push2his.eastmoney.com/api/qt/stock/kline/get"
          "?secid={secid}&fields1=f1,f2,f3,f4,f5,f6"
          "&fields2=f51,f52,f53,f54,f55,f56,f57,f58"
          "&klt=101&fqt=1&end=20500101&lmt={lmt}")
TX_URL = ("https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
          "?param={code},day,,,{lmt},qfq")


def http_get_json(url: str, timeout: int = 20):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (global-index-chanlun CI)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_em(secid: str, lmt: int):
    raw = http_get_json(EM_URL.format(secid=secid, lmt=lmt))
    data = (raw or {}).get("data") or {}
    klines = []
    for line in data.get("klines") or []:
        p = line.split(",")
        # f51日期,f52开,f53收,f54高,f55低,f56量,f57额,f58振幅
        klines.append([p[0], float(p[1]), float(p[2]), float(p[3]), float(p[4]), float(p[5])])
    return {"name": data.get("name"), "total": data.get("dktotal"), "klines": klines}


def fetch_tx(code: str, lmt: int):
    raw = http_get_json(TX_URL.format(code=code, lmt=lmt))
    data = (raw or {}).get("data") or {}
    node = data.get(code) or {}
    arr = node.get("day") or []
    klines = []
    for p in arr:
        # [date, open, close, high, low, volume, ...]
        klines.append([p[0], float(p[1]), float(p[2]), float(p[3]), float(p[4]), float(p[5])])
    return {"klines": klines}


def gate_report(name: str, ok: bool, detail: str, results: list):
    results.append({"gate": name, "ok": ok, "detail": detail})
    print(("  ✅ " if ok else "  ❌ ") + name + " | " + detail)


def cross_check(main_k, tx_k):
    """按日期对齐最近 30 个共同交易日, 比对收盘价。返回 (通过率, 最大偏差)。"""
    tx_map = {k[0]: k[2] for k in tx_k}
    common = [k for k in main_k if k[0] in tx_map][-30:]
    if not common:
        return 0.0, float("inf")
    passed, max_dev = 0, 0.0
    for k in common:
        dev = abs(k[2] - tx_map[k[0]]) / tx_map[k[0]]
        max_dev = max(max_dev, dev)
        if dev <= CROSS_TOL:
            passed += 1
    return passed / len(common), max_dev


def main():
    now = datetime.now(TZ_CN)
    print("=== global-index-chanlun 取数 " + now.strftime("%Y-%m-%d %H:%M:%S") + " CST ===")
    results = []       # 全部门禁结果
    out_indices = {}
    fatal = False

    for cfg in INDICES:
        key = cfg["key"]
        print("-- " + cfg["name"] + " (" + key + ") --")
        try:
            em = fetch_em(cfg["em"], LIMIT)
        except Exception as e:
            gate_report(key + ":G0-主源可达", False, "东方财富请求失败: " + repr(e), results)
            fatal = True
            continue

        bars = em["klines"]
        # G1 数据量
        gate_report(key + ":G1-数据量", len(bars) >= 500,
                    "拿到 %d 根日K (上游总 %s)" % (len(bars), em["total"]), results)
        # G2 日期严格递增
        dates = [b[0] for b in bars]
        inc = all(dates[i] < dates[i + 1] for i in range(len(dates) - 1))
        gate_report(key + ":G2-日期递增", inc, "首 %s 末 %s" % (dates[0] if dates else "-", dates[-1] if dates else "-"), results)
        # G3 新鲜度
        last_date = dates[-1] if dates else ""
        fresh = False
        try:
            ld = datetime.strptime(last_date, "%Y-%m-%d").replace(tzinfo=TZ_CN)
            fresh = (now - ld) <= timedelta(days=FRESH_DAYS)
        except ValueError:
            pass
        gate_report(key + ":G3-新鲜度", fresh, "末根 %s, 容差 %d 天" % (last_date, FRESH_DAYS), results)
        # G4 OHLC 合法性
        bad = sum(1 for b in bars if not (b[4] <= min(b[1], b[2]) and max(b[1], b[2]) <= b[3] and min(b[1], b[4]) > 0))
        gate_report(key + ":G4-OHLC合法", bad == 0, "异常 %d / %d 根" % (bad, len(bars)), results)
        # G5 双源交叉验证 (有备源的指数)
        if cfg["tx"]:
            try:
                tx = fetch_tx(cfg["tx"], 120)
                ratio, maxdev = cross_check(bars, tx["klines"])
                gate_report(key + ":G5-双源交叉", ratio >= CROSS_MIN_RATIO,
                            "共同样本通过率 %.0f%% (阈值95%%), 最大偏差 %.3f%%" % (ratio * 100, maxdev * 100), results)
            except Exception as e:
                gate_report(key + ":G5-双源交叉", False, "备源请求失败: " + repr(e), results)
        else:
            gate_report(key + ":G5-双源交叉", True, "无备源(韩/日), 跳过", results)
        # G6 数值可序列化(无 NaN/Inf)
        has_bad_num = any(math.isnan(x) or math.isinf(x) for b in bars for x in b[1:])
        gate_report(key + ":G6-无NaN", not has_bad_num, "%d 根全部可序列化" % len(bars), results)

        if all(r["ok"] for r in results if r["gate"].startswith(key + ":")):
            out_indices[key] = {
                "name": cfg["name"], "market": cfg["market"], "tz": cfg["tz"],
                "source": "eastmoney:" + cfg["em"], "backup": cfg["tx"],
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
    if fatal:
        print("REAL_EXIT=1 门禁未全绿, 不写 data/")
        print(json.dumps(payload)[:0])
        sys.exit(1)

    import os
    os.makedirs("data", exist_ok=True)
    with open("data/indices.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    print("REAL_EXIT=0 data/indices.json 写盘成功 (%d 指数)" % len(out_indices))


if __name__ == "__main__":
    main()
