# global-index-chanlun

全球指数缠论雷达 P1-A：A股/港股/美股/韩股/日股 6 指数历史走势（SVG 矢量图）。
P1-B 将接入缠论区间套（大/小级别嵌套）与价格结构预测。

## 指数与数据源

| 市场 | 指数 | 主源(东方财富) | 备源(腾讯) |
|---|---|---|---|
| A股 | 上证指数 | 1.000001 | sh000001 |
| 港股 | 恒生指数 | 100.HSI | hkHSI |
| 美股 | 标普500 | 100.SPX | usINX |
| 美股 | 纳斯达克 | 100.NDX | usIXIC |
| 韩股 | KOSPI | 100.KS11 | — |
| 日股 | 日经225 | 100.N225 | — |

## 数据契约

`data/indices.json`：`{generated_at, contract, indices:{key:{name,market,tz,source,backup,last_date,count,klines}}}`
klines 元素：`[date, open, close, high, low, volume]`，默认 550 根日 K。

## 门禁（六道，全绿才写盘，REAL_EXIT 语义）

- G1 数据量 ≥ 500 根
- G2 日期严格递增
- G3 末根新鲜度 ≤ 7 天（节假日容差）
- G4 OHLC 合法性
- G5 双源交叉验证（收盘价偏差 ≤ 0.6%，样本通过率 ≥ 95%）
- G6 无 NaN/Inf

## 架构纪律

- GitHub 云端 CI 独家写 `data/`，本地只读验证
- 调度：cron-job.org 外部触发 `workflow_dispatch`（UTC 07:35 schedule 仅兜底）
- 禁 force push，只走 fast-forward
- 历史走势使用 SVG 矢量图，不依赖外部图表库

## 本地验证

```bash
python3 scripts/fetch_indices.py   # 生成 data/indices.json 供本地预览
python3 -m http.server 8923        # 打开 http://127.0.0.1:8923
```
