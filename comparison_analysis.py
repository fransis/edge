#!/usr/bin/env python3
"""
5개 종목 종합 비교 분석:
  1. KODEX 200 (코스피200) - 069500.KS
  2. KODEX 레버리지 (코스피200 레버리지) - 122630.KS
  3. KODEX 코스닥150 - 229200.KS
  4. KODEX 코스닥150 레버리지 - 233740.KS
  5. LG에너지솔루션 - 373220.KS
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

print("=" * 100)
print("5종목 종합 비교 분석 리포트")
print(f"분석일: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
print("=" * 100)

# ============================================================
# 1. 데이터 수집
# ============================================================
tickers = {
    '코스피200':       '069500.KS',
    '코스피 레버리지':  '122630.KS',
    '코스닥150':       '229200.KS',
    '코스닥150 레버리지': '233740.KS',
    'LG에너지솔루션':   '373220.KS',
}

short_names = {
    '코스피200': 'KOSPI200',
    '코스피 레버리지': 'KOSPI LV',
    '코스닥150': 'KQ150',
    '코스닥150 레버리지': 'KQ150 LV',
    'LG에너지솔루션': 'LGES',
}

data = {}
for name, ticker_code in tickers.items():
    print(f"  {name} ({ticker_code}) 데이터 수집 중...")
    tk = yf.Ticker(ticker_code)
    df = tk.history(period="2y", interval="1d")
    if not df.empty:
        data[name] = df
        print(f"    → {len(df)}일 수집 완료 ({df.index[0].strftime('%Y-%m-%d')} ~ {df.index[-1].strftime('%Y-%m-%d')})")
    else:
        print(f"    → 데이터 없음!")

print(f"\n{'━' * 100}")

# ============================================================
# 2. 현재가 현황 비교
# ============================================================
print(f"\n{'═' * 100}")
print(f"  1. 현재가 및 기본 현황")
print(f"{'═' * 100}")

header = f"  {'종목':<18} {'현재가':>12} {'전일대비':>12} {'등락률':>8} {'거래량':>15} {'52주고가':>12} {'52주저가':>12}"
print(header)
print(f"  {'─'*16} {'─'*12} {'─'*12} {'─'*8} {'─'*15} {'─'*12} {'─'*12}")

for name, df in data.items():
    curr = df['Close'].iloc[-1]
    prev_close = df['Close'].iloc[-2]
    chg = curr - prev_close
    chg_pct = (chg / prev_close) * 100
    vol = df['Volume'].iloc[-1]
    h52 = df['High'].tail(252).max()
    l52 = df['Low'].tail(252).min()
    sn = short_names[name]
    print(f"  {sn:<18} {curr:>12,.0f} {chg:>+12,.0f} {chg_pct:>+7.2f}% {vol:>15,.0f} {h52:>12,.0f} {l52:>12,.0f}")

# ============================================================
# 3. 기간별 수익률 비교
# ============================================================
print(f"\n{'═' * 100}")
print(f"  2. 기간별 수익률 비교")
print(f"{'═' * 100}")

periods = {
    '1주': 5, '2주': 10, '1개월': 21, '3개월': 63,
    '6개월': 126, '1년': 252
}

# 헤더
header = f"  {'기간':<8}"
for name in data:
    sn = short_names[name]
    header += f" {sn:>12}"
print(header)
print(f"  {'─'*6}" + f" {'─'*12}" * len(data))

for period_name, days in periods.items():
    row = f"  {period_name:<8}"
    for name, df in data.items():
        if len(df) > days:
            ret = ((df['Close'].iloc[-1] / df['Close'].iloc[-days-1]) - 1) * 100
            row += f" {ret:>+11.1f}%"
        else:
            row += f" {'N/A':>12}"
    print(row)

# YTD (2026년 초 기준)
row = f"  {'YTD':<8}"
for name, df in data.items():
    ytd_data = df[df.index >= '2026-01-01']
    if len(ytd_data) > 1:
        ret = ((ytd_data['Close'].iloc[-1] / ytd_data['Open'].iloc[0]) - 1) * 100
        row += f" {ret:>+11.1f}%"
    else:
        row += f" {'N/A':>12}"
print(row)

# ============================================================
# 4. 수익률 순위
# ============================================================
print(f"\n  [기간별 수익률 순위]")
for period_name, days in periods.items():
    rets = {}
    for name, df in data.items():
        if len(df) > days:
            ret = ((df['Close'].iloc[-1] / df['Close'].iloc[-days-1]) - 1) * 100
            rets[short_names[name]] = ret
    sorted_rets = sorted(rets.items(), key=lambda x: x[1], reverse=True)
    ranking = " > ".join([f"{k}({v:+.1f}%)" for k, v in sorted_rets])
    print(f"    {period_name:>6}: {ranking}")

# ============================================================
# 5. 변동성 비교
# ============================================================
print(f"\n{'═' * 100}")
print(f"  3. 변동성 분석 (연환산)")
print(f"{'═' * 100}")

header = f"  {'기간':<12}"
for name in data:
    sn = short_names[name]
    header += f" {sn:>12}"
print(header)
print(f"  {'─'*10}" + f" {'─'*12}" * len(data))

for vol_period, vol_days in [('20일', 20), ('60일', 60), ('120일', 120)]:
    row = f"  {vol_period:<12}"
    for name, df in data.items():
        returns = df['Close'].pct_change().dropna()
        if len(returns) >= vol_days:
            vol = returns.tail(vol_days).std() * np.sqrt(252) * 100
            row += f" {vol:>11.1f}%"
        else:
            row += f" {'N/A':>12}"
    print(row)

# 일일 최대 등락폭 (최근 1년)
print(f"\n  [일일 최대 등락폭 (최근 1년)]")
header = f"  {'항목':<12}"
for name in data:
    header += f" {short_names[name]:>12}"
print(header)
print(f"  {'─'*10}" + f" {'─'*12}" * len(data))

row_max = f"  {'최대 상승':<12}"
row_min = f"  {'최대 하락':<12}"
row_avg = f"  {'평균 등락':<12}"
for name, df in data.items():
    returns = df['Close'].pct_change().dropna().tail(252) * 100
    row_max += f" {returns.max():>+11.1f}%"
    row_min += f" {returns.min():>+11.1f}%"
    row_avg += f" {returns.mean():>+11.3f}%"
print(row_max)
print(row_min)
print(row_avg)

# ============================================================
# 6. MDD (최대 낙폭) 비교
# ============================================================
print(f"\n{'═' * 100}")
print(f"  4. 최대 낙폭(MDD) 비교")
print(f"{'═' * 100}")

header = f"  {'기간':<12}"
for name in data:
    header += f" {short_names[name]:>12}"
print(header)
print(f"  {'─'*10}" + f" {'─'*12}" * len(data))

for mdd_label, mdd_days in [('6개월', 126), ('1년', 252), ('2년', 504)]:
    row = f"  {mdd_label:<12}"
    for name, df in data.items():
        period_df = df.tail(min(mdd_days, len(df)))
        rolling_max = period_df['Close'].cummax()
        dd = (period_df['Close'] / rolling_max - 1) * 100
        mdd = dd.min()
        row += f" {mdd:>11.1f}%"
    print(row)

# MDD 발생일
print(f"\n  [2년 MDD 발생일]")
for name, df in data.items():
    rolling_max = df['Close'].cummax()
    dd = (df['Close'] / rolling_max - 1) * 100
    mdd = dd.min()
    mdd_date = dd.idxmin().strftime('%Y-%m-%d')
    print(f"    {short_names[name]:<18}: {mdd:.1f}% ({mdd_date})")

# ============================================================
# 7. 기술적 지표 비교
# ============================================================
print(f"\n{'═' * 100}")
print(f"  5. 기술적 지표 종합 비교")
print(f"{'═' * 100}")

def calc_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def calc_macd(series):
    exp12 = series.ewm(span=12, adjust=False).mean()
    exp26 = series.ewm(span=26, adjust=False).mean()
    macd = exp12 - exp26
    signal = macd.ewm(span=9, adjust=False).mean()
    return macd, signal

# RSI
print(f"\n  [RSI(14)]")
header = f"  {'종목':<18} {'RSI':>8} {'상태':>12}"
print(header)
print(f"  {'─'*16} {'─'*8} {'─'*12}")
for name, df in data.items():
    rsi = calc_rsi(df['Close']).iloc[-1]
    if rsi > 70:
        status = "과매수 ⚠️"
    elif rsi > 60:
        status = "강세"
    elif rsi > 50:
        status = "약강세"
    elif rsi > 40:
        status = "약약세"
    elif rsi > 30:
        status = "약세"
    else:
        status = "과매도 ★"
    print(f"  {short_names[name]:<18} {rsi:>7.1f} {status:>12}")

# MACD
print(f"\n  [MACD 신호]")
header = f"  {'종목':<18} {'MACD':>10} {'Signal':>10} {'Hist':>10} {'신호':>8}"
print(header)
print(f"  {'─'*16} {'─'*10} {'─'*10} {'─'*10} {'─'*8}")
for name, df in data.items():
    macd, signal = calc_macd(df['Close'])
    hist = macd - signal
    m_val = macd.iloc[-1]
    s_val = signal.iloc[-1]
    h_val = hist.iloc[-1]
    sig = "매수" if m_val > s_val else "매도"
    print(f"  {short_names[name]:<18} {m_val:>10,.0f} {s_val:>10,.0f} {h_val:>+10,.0f} {sig:>8}")

# 이동평균선 대비 위치
print(f"\n  [이동평균선 대비 현재가 위치 (%)]")
header = f"  {'종목':<18}"
for ma_label in ['5일', '20일', '60일', '120일', '200일']:
    header += f" {ma_label:>8}"
print(header)
print(f"  {'─'*16}" + f" {'─'*8}" * 5)

for name, df in data.items():
    curr = df['Close'].iloc[-1]
    row = f"  {short_names[name]:<18}"
    for ma_days in [5, 20, 60, 120, 200]:
        ma = df['Close'].rolling(window=ma_days).mean().iloc[-1]
        if pd.notna(ma):
            pct = ((curr / ma) - 1) * 100
            row += f" {pct:>+7.1f}%"
        else:
            row += f" {'N/A':>8}"
    print(row)

# 이동평균선 배열 상태
print(f"\n  [이동평균선 배열 판정]")
for name, df in data.items():
    curr = df['Close'].iloc[-1]
    mas = {}
    for label, days in [('5일', 5), ('20일', 20), ('60일', 60), ('120일', 120)]:
        ma = df['Close'].rolling(window=days).mean().iloc[-1]
        if pd.notna(ma):
            mas[label] = ma
    
    if len(mas) >= 4:
        sorted_mas = sorted(mas.items(), key=lambda x: x[1], reverse=True)
        keys = [k for k, v in sorted_mas]
        
        if keys == ['5일', '20일', '60일', '120일']:
            arr = "★ 정배열 (강한 상승)"
        elif keys == ['120일', '60일', '20일', '5일']:
            arr = "★ 역배열 (강한 하락)"
        elif keys[0] in ['5일', '20일'] and keys[-1] == '120일':
            arr = "약정배열 (상승 전환 중)"
        elif keys[0] == '120일' and keys[-1] in ['5일', '20일']:
            arr = "약역배열 (하락 전환 중)"
        else:
            arr = "혼조 (방향 탐색 중)"
        
        arrangement = " > ".join([f"{k}" for k, v in sorted_mas])
        print(f"    {short_names[name]:<18}: {arrangement} → {arr}")

# 볼린저밴드 위치
print(f"\n  [볼린저밴드 내 위치 (0=하단, 100=상단)]")
header = f"  {'종목':<18} {'위치(%)':>10} {'상태':>15} {'밴드폭(%)':>10}"
print(header)
print(f"  {'─'*16} {'─'*10} {'─'*15} {'─'*10}")

for name, df in data.items():
    bb_mid = df['Close'].rolling(window=20).mean().iloc[-1]
    bb_std = df['Close'].rolling(window=20).std().iloc[-1]
    bb_upper = bb_mid + 2 * bb_std
    bb_lower = bb_mid - 2 * bb_std
    curr = df['Close'].iloc[-1]
    bb_pos = (curr - bb_lower) / (bb_upper - bb_lower) * 100
    bb_width = (bb_upper - bb_lower) / bb_mid * 100
    
    if bb_pos > 80:
        status = "상단 근접 (과열)"
    elif bb_pos > 60:
        status = "상단 쪽"
    elif bb_pos > 40:
        status = "중간"
    elif bb_pos > 20:
        status = "하단 쪽"
    else:
        status = "하단 근접 (침체)"
    
    print(f"  {short_names[name]:<18} {bb_pos:>9.1f}% {status:>15} {bb_width:>9.1f}%")

# 스토캐스틱
print(f"\n  [스토캐스틱 (14,3)]")
header = f"  {'종목':<18} {'%K':>8} {'%D':>8} {'상태':>12}"
print(header)
print(f"  {'─'*16} {'─'*8} {'─'*8} {'─'*12}")
for name, df in data.items():
    low_14 = df['Low'].rolling(window=14).min().iloc[-1]
    high_14 = df['High'].rolling(window=14).max().iloc[-1]
    curr = df['Close'].iloc[-1]
    stoch_k = ((curr - low_14) / (high_14 - low_14)) * 100
    
    # %D (3일 평균으로 근사)
    stoch_k_series = ((df['Close'] - df['Low'].rolling(14).min()) / 
                       (df['High'].rolling(14).max() - df['Low'].rolling(14).min())) * 100
    stoch_d = stoch_k_series.rolling(3).mean().iloc[-1]
    
    if stoch_k > 80:
        status = "과매수"
    elif stoch_k < 20:
        status = "과매도"
    else:
        status = "중립"
    
    print(f"  {short_names[name]:<18} {stoch_k:>7.1f} {stoch_d:>7.1f} {status:>12}")

# ============================================================
# 8. 종합 시그널 스코어카드
# ============================================================
print(f"\n{'═' * 100}")
print(f"  6. 종합 시그널 스코어카드")
print(f"{'═' * 100}")

scorecard = {}

for name, df in data.items():
    sn = short_names[name]
    bull = 0
    bear = 0
    total = 0
    details = []
    
    curr = df['Close'].iloc[-1]
    prev_close = df['Close'].iloc[-2]
    
    # 1. 이동평균 배열
    total += 1
    mas = {}
    for label, days in [('5', 5), ('20', 20), ('60', 60)]:
        ma = df['Close'].rolling(window=days).mean().iloc[-1]
        if pd.notna(ma):
            mas[label] = ma
    if len(mas) == 3:
        if mas['5'] > mas['20'] > mas['60']:
            bull += 1; details.append(("이평배열", "●"))
        elif mas['5'] < mas['20'] < mas['60']:
            bear += 1; details.append(("이평배열", "○"))
        else:
            details.append(("이평배열", "◐"))
    
    # 2. 200일선
    total += 1
    ma200 = df['Close'].rolling(window=200).mean().iloc[-1]
    if pd.notna(ma200):
        if curr > ma200:
            bull += 1; details.append(("200일선", "●"))
        else:
            bear += 1; details.append(("200일선", "○"))
    
    # 3. RSI
    total += 1
    rsi = calc_rsi(df['Close']).iloc[-1]
    if rsi < 30:
        bull += 1; details.append(("RSI", "●"))
    elif rsi > 70:
        bear += 1; details.append(("RSI", "○"))
    elif rsi > 50:
        bull += 0.5; details.append(("RSI", "◐+"))
    else:
        bear += 0.5; details.append(("RSI", "◐-"))
    
    # 4. MACD
    total += 1
    macd, signal = calc_macd(df['Close'])
    if macd.iloc[-1] > signal.iloc[-1]:
        bull += 1; details.append(("MACD", "●"))
    else:
        bear += 1; details.append(("MACD", "○"))
    
    # 5. 볼린저
    total += 1
    bb_mid = df['Close'].rolling(20).mean().iloc[-1]
    bb_std_val = df['Close'].rolling(20).std().iloc[-1]
    bb_upper = bb_mid + 2 * bb_std_val
    bb_lower = bb_mid - 2 * bb_std_val
    bb_pos = (curr - bb_lower) / (bb_upper - bb_lower) * 100
    if bb_pos < 20:
        bull += 1; details.append(("볼린저", "●"))
    elif bb_pos > 80:
        bear += 1; details.append(("볼린저", "○"))
    else:
        details.append(("볼린저", "◐"))
    
    # 6. 스토캐스틱
    total += 1
    low_14 = df['Low'].rolling(14).min().iloc[-1]
    high_14 = df['High'].rolling(14).max().iloc[-1]
    sk = ((curr - low_14) / (high_14 - low_14)) * 100
    if sk < 20:
        bull += 1; details.append(("스토캐", "●"))
    elif sk > 80:
        bear += 1; details.append(("스토캐", "○"))
    else:
        details.append(("스토캐", "◐"))
    
    # 7. OBV
    total += 1
    obv_list = [0]
    for i in range(1, len(df)):
        if df['Close'].iloc[i] > df['Close'].iloc[i-1]:
            obv_list.append(obv_list[-1] + df['Volume'].iloc[i])
        elif df['Close'].iloc[i] < df['Close'].iloc[i-1]:
            obv_list.append(obv_list[-1] - df['Volume'].iloc[i])
        else:
            obv_list.append(obv_list[-1])
    obv_series = pd.Series(obv_list, index=df.index)
    obv_slope = obv_series.iloc[-1] - obv_series.iloc[-20]
    if obv_slope > 0:
        bull += 1; details.append(("OBV", "●"))
    else:
        bear += 1; details.append(("OBV", "○"))
    
    # 8. 거래량
    total += 1
    vol_ma20 = df['Volume'].rolling(20).mean().iloc[-1]
    if df['Volume'].iloc[-1] > vol_ma20 and curr > prev_close:
        bull += 1; details.append(("거래량", "●"))
    elif df['Volume'].iloc[-1] > vol_ma20 and curr < prev_close:
        bear += 1; details.append(("거래량", "○"))
    else:
        details.append(("거래량", "◐"))
    
    # 9. 추세 (60일 선형회귀)
    total += 1
    if len(df) >= 60:
        recent = df['Close'].tail(60)
        x = np.arange(len(recent))
        slope, _ = np.polyfit(x, recent.values, 1)
        if slope > 0:
            bull += 1; details.append(("60일추세", "●"))
        else:
            bear += 1; details.append(("60일추세", "○"))
    
    pct = bull / total * 100
    scorecard[name] = {
        'bull': bull, 'bear': bear, 'total': total, 
        'pct': pct, 'details': details
    }

# 스코어카드 출력
print(f"\n  ● = 매수  ○ = 매도  ◐ = 중립  ◐+ = 약매수  ◐- = 약매도")
print()

# 지표별 헤더
indicators = ["이평배열", "200일선", "RSI", "MACD", "볼린저", "스토캐", "OBV", "거래량", "60일추세"]
header = f"  {'종목':<12}"
for ind in indicators:
    header += f" {ind:>6}"
header += f"  {'매수':>4} {'매도':>4} {'비율':>6} {'판정':>8}"
print(header)
print(f"  {'─'*10}" + f" {'─'*6}" * len(indicators) + f"  {'─'*4} {'─'*4} {'─'*6} {'─'*8}")

sorted_scores = sorted(scorecard.items(), key=lambda x: x[1]['pct'], reverse=True)

for name, sc in sorted_scores:
    sn = short_names[name]
    row = f"  {sn:<12}"
    detail_dict = dict(sc['details'])
    for ind in indicators:
        symbol = detail_dict.get(ind, " - ")
        row += f" {symbol:>6}"
    
    pct = sc['pct']
    if pct >= 70:
        verdict = "강매수"
    elif pct >= 55:
        verdict = "매수"
    elif pct >= 45:
        verdict = "관망"
    elif pct >= 30:
        verdict = "매도"
    else:
        verdict = "강매도"
    
    row += f"  {sc['bull']:>4.1f} {sc['bear']:>4.1f} {pct:>5.0f}% {verdict:>8}"
    print(row)

# ============================================================
# 9. 거래량/거래대금 비교
# ============================================================
print(f"\n{'═' * 100}")
print(f"  7. 거래량 및 거래대금 비교")
print(f"{'═' * 100}")

print(f"\n  [일평균 거래대금 (억원)]")
header = f"  {'기간':<12}"
for name in data:
    header += f" {short_names[name]:>12}"
print(header)
print(f"  {'─'*10}" + f" {'─'*12}" * len(data))

for label, days in [('최근 5일', 5), ('최근 20일', 20), ('최근 60일', 60)]:
    row = f"  {label:<12}"
    for name, df in data.items():
        turnover = (df['Close'] * df['Volume']).tail(days).mean() / 1e8
        row += f" {turnover:>11,.0f}억"
    print(row)

# 거래량 변화율
print(f"\n  [거래량 20일 평균 대비 비율]")
header = f"  {'종목':<18} {'당일거래량':>15} {'20일평균':>15} {'비율':>8} {'상태':>12}"
print(header)
print(f"  {'─'*16} {'─'*15} {'─'*15} {'─'*8} {'─'*12}")
for name, df in data.items():
    vol = df['Volume'].iloc[-1]
    vol_ma20 = df['Volume'].rolling(20).mean().iloc[-1]
    ratio = vol / vol_ma20
    if ratio > 2:
        status = "폭증 🔥"
    elif ratio > 1.5:
        status = "급증"
    elif ratio > 1.0:
        status = "보통"
    elif ratio > 0.7:
        status = "감소"
    else:
        status = "급감"
    print(f"  {short_names[name]:<18} {vol:>15,.0f} {vol_ma20:>15,.0f} {ratio:>7.2f}x {status:>12}")

# ============================================================
# 10. 위험 대비 수익 분석
# ============================================================
print(f"\n{'═' * 100}")
print(f"  8. 위험 대비 수익 분석 (Risk-Adjusted Return)")
print(f"{'═' * 100}")

header = f"  {'종목':<18} {'1년수익률':>10} {'변동성':>10} {'샤프비율':>10} {'소르티노':>10} {'MDD':>10} {'칼마비율':>10}"
print(header)
print(f"  {'─'*16} {'─'*10} {'─'*10} {'─'*10} {'─'*10} {'─'*10} {'─'*10}")

for name, df in data.items():
    returns = df['Close'].pct_change().dropna()
    
    # 1년 수익률
    if len(df) > 252:
        ret_1y = ((df['Close'].iloc[-1] / df['Close'].iloc[-253]) - 1) * 100
    else:
        ret_1y = ((df['Close'].iloc[-1] / df['Close'].iloc[0]) - 1) * 100
    
    # 변동성 (1년)
    vol_1y = returns.tail(252).std() * np.sqrt(252) * 100
    
    # 샤프 비율 (무위험수익률 3.5% 가정)
    risk_free = 0.035
    excess_return = ret_1y / 100 - risk_free
    sharpe = excess_return / (vol_1y / 100) if vol_1y > 0 else 0
    
    # 소르티노 비율
    downside_returns = returns.tail(252)[returns.tail(252) < 0]
    downside_vol = downside_returns.std() * np.sqrt(252)
    sortino = excess_return / downside_vol if downside_vol > 0 else 0
    
    # MDD
    period_df = df.tail(252)
    rolling_max = period_df['Close'].cummax()
    dd = (period_df['Close'] / rolling_max - 1) * 100
    mdd = dd.min()
    
    # 칼마 비율 (수익률 / |MDD|)
    calmar = (ret_1y / 100) / abs(mdd / 100) if mdd != 0 else 0
    
    print(f"  {short_names[name]:<18} {ret_1y:>+9.1f}% {vol_1y:>9.1f}% {sharpe:>10.2f} {sortino:>10.2f} {mdd:>9.1f}% {calmar:>10.2f}")

print(f"""
  ※ 지표 해석:
     샤프 비율: 위험 1단위당 초과수익. 높을수록 좋음 (1 이상 우수)
     소르티노: 하방 위험 대비 수익. 높을수록 좋음
     칼마 비율: MDD 대비 수익. 높을수록 좋음 (1 이상 우수)
""")

# 위험조정수익 순위
print(f"  [위험조정수익 순위 (샤프 비율 기준)]")
sharpe_ranks = {}
for name, df in data.items():
    returns = df['Close'].pct_change().dropna()
    ret_1y = ((df['Close'].iloc[-1] / df['Close'].iloc[-min(253, len(df))]) - 1) * 100
    vol_1y = returns.tail(252).std() * np.sqrt(252) * 100
    sharpe = (ret_1y / 100 - 0.035) / (vol_1y / 100) if vol_1y > 0 else 0
    sharpe_ranks[short_names[name]] = sharpe

sorted_sharpe = sorted(sharpe_ranks.items(), key=lambda x: x[1], reverse=True)
for i, (sn, sh) in enumerate(sorted_sharpe, 1):
    medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else "  "
    print(f"    {medal} {i}위: {sn:<18} 샤프 비율 {sh:.2f}")

# ============================================================
# 11. 상관관계 분석
# ============================================================
print(f"\n{'═' * 100}")
print(f"  9. 종목 간 상관관계 (일일 수익률 기준, 120일)")
print(f"{'═' * 100}")

# 공통 기간의 수익률 데이터프레임 생성
returns_df = pd.DataFrame()
for name, df in data.items():
    returns_df[short_names[name]] = df['Close'].pct_change()

# 120일 상관관계
corr = returns_df.tail(120).corr()

# 상관관계 매트릭스 출력
header = f"  {'':>12}"
for col in corr.columns:
    header += f" {col:>12}"
print(header)
print(f"  {'─'*10}" + f" {'─'*12}" * len(corr.columns))

for idx in corr.index:
    row = f"  {idx:>12}"
    for col in corr.columns:
        val = corr.loc[idx, col]
        row += f" {val:>11.3f} "
    print(row)

print(f"\n  ※ 해석: 1에 가까울수록 같은 방향, -1에 가까울수록 반대 방향")
print(f"  ※ 분산투자 효과: 상관관계가 낮은 종목끼리 조합 시 위험 분산")

# ============================================================
# 12. 추세 분석 비교
# ============================================================
print(f"\n{'═' * 100}")
print(f"  10. 추세 분석 비교 (선형회귀 기울기)")
print(f"{'═' * 100}")

header = f"  {'종목':<18} {'20일추세':>12} {'60일추세':>12} {'120일추세':>12} {'방향성':>12}"
print(header)
print(f"  {'─'*16} {'─'*12} {'─'*12} {'─'*12} {'─'*12}")

for name, df in data.items():
    trends = {}
    for label, days in [('20일', 20), ('60일', 60), ('120일', 120)]:
        if len(df) >= days:
            recent = df['Close'].tail(days)
            x = np.arange(len(recent))
            slope, _ = np.polyfit(x, recent.values, 1)
            daily_pct = (slope / recent.mean()) * 100
            trends[label] = daily_pct
    
    t20 = trends.get('20일', 0)
    t60 = trends.get('60일', 0)
    t120 = trends.get('120일', 0)
    
    # 방향성 판단
    if t20 > 0 and t60 > 0 and t120 > 0:
        direction = "전구간 상승"
    elif t20 < 0 and t60 < 0 and t120 < 0:
        direction = "전구간 하락"
    elif t20 > 0 and t60 < 0:
        direction = "단기 반등"
    elif t20 < 0 and t60 > 0:
        direction = "단기 조정"
    else:
        direction = "혼조"
    
    print(f"  {short_names[name]:<18} {t20:>+11.3f}% {t60:>+11.3f}% {t120:>+11.3f}% {direction:>12}")

# ============================================================
# 13. 52주 고점/저점 대비 위치
# ============================================================
print(f"\n{'═' * 100}")
print(f"  11. 52주 고점/저점 대비 현재 위치")
print(f"{'═' * 100}")

header = f"  {'종목':<18} {'현재가':>10} {'52주고가':>10} {'고가대비':>10} {'52주저가':>10} {'저가대비':>10} {'위치':>8}"
print(header)
print(f"  {'─'*16} {'─'*10} {'─'*10} {'─'*10} {'─'*10} {'─'*10} {'─'*8}")

for name, df in data.items():
    curr = df['Close'].iloc[-1]
    h52 = df['High'].tail(252).max()
    l52 = df['Low'].tail(252).min()
    from_high = ((curr / h52) - 1) * 100
    from_low = ((curr / l52) - 1) * 100
    # 52주 범위 내 위치 (%)
    position = (curr - l52) / (h52 - l52) * 100 if h52 != l52 else 50
    
    # 막대 그래프
    bar_len = int(position / 5)
    bar = "█" * bar_len + "░" * (20 - bar_len)
    
    print(f"  {short_names[name]:<18} {curr:>10,.0f} {h52:>10,.0f} {from_high:>+9.1f}% {l52:>10,.0f} {from_low:>+9.1f}% {position:>7.1f}%")
    print(f"  {'':18} [{bar}] {position:.0f}%")

# ============================================================
# 14. 월간 수익률 히트맵
# ============================================================
print(f"\n{'═' * 100}")
print(f"  12. 월간 수익률 비교 (최근 6개월)")
print(f"{'═' * 100}")

# 최근 6개월
recent_months = []
for name, df in data.items():
    monthly = df['Close'].resample('ME').last()
    monthly_ret = monthly.pct_change() * 100
    for dt, ret in monthly_ret.tail(7).items():
        if pd.notna(ret):
            recent_months.append({
                'month': dt.strftime('%Y-%m'),
                'name': short_names[name],
                'ret': ret
            })

months_list = sorted(set([m['month'] for m in recent_months]))[-6:]

header = f"  {'월':>8}"
for name in data:
    header += f" {short_names[name]:>12}"
header += f" {'최강종목':>14}"
print(header)
print(f"  {'─'*6}" + f" {'─'*12}" * len(data) + f" {'─'*14}")

for month in months_list:
    row = f"  {month:>8}"
    month_rets = {}
    for name in data:
        sn = short_names[name]
        matching = [m['ret'] for m in recent_months if m['month'] == month and m['name'] == sn]
        if matching:
            ret = matching[0]
            month_rets[sn] = ret
            row += f" {ret:>+11.1f}%"
        else:
            row += f" {'N/A':>12}"
    
    if month_rets:
        best = max(month_rets, key=month_rets.get)
        row += f" {best:>14}"
    print(row)

# ============================================================
# 15. 최종 종합 결론
# ============================================================
print(f"\n{'━' * 100}")
print(f"{'═' * 100}")
print(f"  ★ 최종 종합 비교 결론 ★")
print(f"{'═' * 100}")

# 종합 순위표
print(f"\n  [종합 점수 & 순위]")
print(f"  {'순위':>4} {'종목':<18} {'기술점수':>10} {'1년수익률':>10} {'샤프비율':>10} {'추세방향':>12} {'종합판정':>10}")
print(f"  {'─'*4} {'─'*16} {'─'*10} {'─'*10} {'─'*10} {'─'*12} {'─'*10}")

final_ranking = []
for name, df in data.items():
    sn = short_names[name]
    
    # 기술점수
    tech_pct = scorecard[name]['pct']
    
    # 1년 수익률
    ret_1y = ((df['Close'].iloc[-1] / df['Close'].iloc[-min(253, len(df))]) - 1) * 100
    
    # 샤프
    returns = df['Close'].pct_change().dropna()
    vol_1y = returns.tail(252).std() * np.sqrt(252) * 100
    sharpe = (ret_1y / 100 - 0.035) / (vol_1y / 100) if vol_1y > 0 else 0
    
    # 추세
    recent = df['Close'].tail(60)
    x = np.arange(len(recent))
    slope, _ = np.polyfit(x, recent.values, 1)
    trend = "상승" if slope > 0 else "하락"
    
    # 판정
    if tech_pct >= 70:
        verdict = "강매수"
    elif tech_pct >= 55:
        verdict = "매수"
    elif tech_pct >= 45:
        verdict = "관망"
    elif tech_pct >= 30:
        verdict = "매도"
    else:
        verdict = "강매도"
    
    # 종합 스코어 (기술점수 40% + 샤프비율 정규화 30% + 추세 30%)
    trend_score = 1 if slope > 0 else 0
    composite = tech_pct * 0.4 + min(max(sharpe, -1), 3) / 3 * 100 * 0.3 + trend_score * 100 * 0.3
    
    final_ranking.append((name, sn, tech_pct, ret_1y, sharpe, trend, verdict, composite))

final_ranking.sort(key=lambda x: x[7], reverse=True)

for i, (name, sn, tech, ret, sh, trend, verdict, comp) in enumerate(final_ranking, 1):
    medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else "  "
    print(f"  {medal}{i:>2} {sn:<18} {tech:>8.0f}% {ret:>+9.1f}% {sh:>10.2f} {trend:>12} {verdict:>10}")

print(f"""
{'─' * 100}

  [분석 요약]
""")

# 각 종목별 한줄 평가
for name, sn, tech, ret, sh, trend, verdict, comp in final_ranking:
    df = data[name]
    curr = df['Close'].iloc[-1]
    h52 = df['High'].tail(252).max()
    from_high = ((curr / h52) - 1) * 100
    
    if 'LG' in name:
        comment = f"2차전지 대장주. 52주고점 대비 {from_high:.0f}%. 업황 회복 시 반등 기대."
    elif '코스닥' in name and '레버' in name:
        comment = f"코스닥 2배 레버리지. 1년 수익률 {ret:+.0f}%. 변동성 극대. 추세 추종 필수."
    elif '코스닥' in name:
        comment = f"코스닥150 지수 ETF. 소형 성장주 대표. 안정적 코스닥 투자 수단."
    elif '코스피' in name and '레버' in name:
        comment = f"코스피 2배 레버리지. 대형주 상승 시 효과적. 변동성 관리 필수."
    elif '코스피' in name:
        comment = f"코스피200 지수 ETF. 가장 안정적. 장기 투자 적합."
    else:
        comment = ""
    
    print(f"    {sn:<18}: {verdict} | {comment}")

print(f"""
  [투자 전략 제안]

  1. 안정형 투자자:
     → 코스피200 (KOSPI200) 중심, 일부 코스닥150 혼합
     → 변동성 낮고 안정적, 장기 보유 가능

  2. 성장형 투자자:
     → 코스닥150 + LG에너지솔루션 조합
     → 성장주 노출 확대, 중기 보유 적합

  3. 공격형 투자자:
     → 코스닥150 레버리지 or 코스피 레버리지
     → 추세 확인 후 진입, 철저한 손절 관리 필수
     → 장기 보유 절대 금지 (변동성 감쇄)

  4. 분산투자 포트폴리오:
     → 코스피200(40%) + 코스닥150(30%) + LG에너지솔루션(30%)
     → 시장 분산 + 섹터 집중의 균형

  ⚠️  본 분석은 과거 데이터 기반이며, 미래 수익을 보장하지 않습니다.
  ⚠️  레버리지 ETF는 고위험 상품으로 원금 손실 위험이 매우 큽니다.
  ⚠️  투자 판단은 본인의 책임하에 이루어져야 합니다.
""")

print("=" * 100)
print("비교 분석 완료")
print("=" * 100)
