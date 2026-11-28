"""[美股定制] 验收 data/us_daily/sp500_daily_3y.parquet，输出 data/us_daily/VALIDATION.md。只读行情。"""
import random, json
from pathlib import Path
import numpy as np, pandas as pd, requests
import pandas_market_calendars as mcal

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data/us_daily/sp500_daily_3y.parquet"
df = pd.read_parquet(P)
df["date"] = pd.to_datetime(df["date"])
cal = mcal.get_calendar("NYSE").schedule(start_date="2023-11-27", end_date="2026-11-27")
days = pd.DatetimeIndex(cal.index).normalize()
L = []
w = L.append
w(f"# 美股日线回补验收报告\n\n数据：`{P.relative_to(ROOT)}`；口径：只按拆股调整（yfinance auto_adjust=False）；区间 {days[0].date()} ~ {days[-1].date()}，NYSE 交易日 {len(days)} 天。\n")
w(f"- 股票数：{df['code'].nunique()}；总行数：{len(df):,}；最早 {df['date'].min().date()}，最晚 {df['date'].max().date()}\n")

# 1 行数分布
cnt = df.groupby("code").size()
w("## 1. 每只行数分布\n")
w(f"- 最少 {cnt.min()} / 中位数 {int(cnt.median())} / 最多 {cnt.max()}；满 {len(days)} 行的有 {(cnt==len(days)).sum()} 只\n")
first = df.groupby("code")["date"].min()
short = cnt[cnt < len(days)].sort_values()
w(f"- 少于满额的 {len(short)} 只（多为窗口内才上市/分拆）：\n")
for c, n in short.items():
    w(f"  - {c}: {n} 行，首日 {first[c].date()}")
w("")

# 2 缺失 / 多余日期（在各自存续区间内）
w("## 2. 对照 NYSE 交易日历\n")
gaps, extra = {}, set(df["date"].unique()) - set(days)
for c, g in df.groupby("code"):
    span = days[(days >= g["date"].min()) & (days <= g["date"].max())]
    miss = span.difference(pd.DatetimeIndex(g["date"]))
    if len(miss):
        gaps[c] = [d.date().isoformat() for d in miss]
tail = df.groupby("code")["date"].max()
tail = tail[tail < days[-1]]
w(f"- 结尾提前断档（最后日期早于 {days[-1].date()}）的股票：{len(tail)} 只" + ("" if tail.empty else "：" + "；".join(f"{c}(止于 {d.date()})" for c, d in tail.items())))
w(f"- 存续区间内缺失交易日的股票：{len(gaps)} 只" + ("" if not gaps else "：" + "；".join(f"{k}({len(v)}天: {', '.join(v[:5])}{'…' if len(v)>5 else ''})" for k, v in list(gaps.items())[:30])))
w(f"- 不在交易日历里的多余日期：{len(extra)} 个 {sorted(str(pd.Timestamp(x).date()) for x in extra)[:10]}\n")

# 3 NVDA 拆股连续性
w("## 3. NVDA 拆股（2024-06-10 10 拆 1）\n")
n = df[df.code == "NVDA"].set_index("date")
for d in ["2024-06-06", "2024-06-07", "2024-06-10"]:
    r = n.loc[d]
    w(f"- {d}: close {r.close:.2f}, volume {int(r.volume):,}")
w(f"- 判定：{'通过（拆股前已按 1/10 调整，前后连续）' if abs(n.loc['2024-06-07','close']-120.89)<0.05 else '不通过'}\n")

# 4 合理性：OHLC 关系 + 异常跳变
w("## 4. 合理性检查\n")
bad = df[(df.high < df[["open","close"]].max(axis=1) - 1e-6) | (df.low > df[["open","close"]].min(axis=1) + 1e-6) | (df.close <= 0) | (df.volume < 0)]
w(f"- OHLC 关系异常（high<max(o,c) / low>min(o,c) / close<=0 / volume<0）：{len(bad)} 行" + ("" if bad.empty else "，例：" + "; ".join(f"{r.code} {r.date.date()}" for r in bad.head(10).itertuples())))
df = df.sort_values(["code","date"])
df["ret"] = df.groupby("code")["close"].pct_change()
jump = df[df["ret"].abs() > 0.4]
w(f"- 单日涨跌幅 >40% 的记录（可能是漏调拆股，需人工看）：{len(jump)} 条")
for r in jump.itertuples():
    w(f"  - {r.code} {r.date.date()} {r.ret:+.1%}")
zero_v = df[df.volume == 0].groupby("code").size()
w(f"- 成交量为 0 的行：{int(zero_v.sum())}（涉及 {len(zero_v)} 只）\n")

# 5 Alpaca 交叉核对
w("## 5. Alpaca（SIP, adjustment=split）交叉核对\n")
env = {}
for line in open(ROOT / ".env", encoding="utf-8"):
    if "=" in line and not line.lstrip().startswith("#"):
        k, v = line.rstrip("\n").split("=", 1); env[k.strip()] = v.strip().strip('"').strip("'")
h = {"APCA-API-KEY-ID": env.get("DSA_ALPACA_PAPER_KEY_ID", ""), "APCA-API-SECRET-KEY": env.get("DSA_ALPACA_PAPER_SECRET_KEY", "")}
random.seed(42)
sample = sorted(set(random.sample(sorted(df.code.unique()), 17)) | {"NVDA", "AAPL", "AVGO"})
bars, token = {}, None
while True:
    params = {"symbols": ",".join(sample), "timeframe": "1Day", "start": "2023-11-27", "end": "2026-11-27T21:00:00Z",
              "adjustment": "split", "feed": "sip", "limit": 10000}
    if token: params["page_token"] = token
    j = requests.get("https://data.alpaca.markets/v2/stocks/bars", headers=h, params=params, timeout=60).json()
    for s, bl in (j.get("bars") or {}).items():
        bars.setdefault(s, []).extend(bl)
    token = j.get("next_page_token")
    if not token: break
rows = []
for s in sample:
    a = pd.DataFrame(bars.get(s, []))
    if a.empty:
        rows.append((s, 0, None, None)); continue
    a["date"] = pd.to_datetime(a["t"]).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    m = df[df.code == s.replace("-", ".")].merge(a[["date", "c", "v"]], on="date")
    d = (m["close"] / m["c"] - 1).abs()
    rows.append((s, len(m), d.max(), (d > 0.005).sum()))
w("| 股票 | 对齐天数 | 收盘最大偏差 | 偏差>0.5% 天数 |\n|---|---|---|---|")
for s, nn, mx, k in rows:
    w(f"| {s} | {nn} | {'-' if mx is None else f'{mx:.3%}'} | {'-' if k is None else k} |")
flag = [r for r in rows if r[3]]
w(f"\n- 结论：{len(sample)} 只抽样中，有偏差>0.5% 的 {len(flag)} 只：{[r[0] for r in flag]}\n")
w("> 只读行情，未调用任何交易接口。Massive grouped daily 未实测（.env 无 MASSIVE_API_KEY）。")
(ROOT / "data/us_daily/VALIDATION.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
