#!/usr/bin/env python3
"""
KODEX 코스닥150 레버리지 (233740.KS) 종합 주가 분석
- 일봉/주봉/월봉 기술적 분석
- 이동평균선, RSI, MACD, 볼린저밴드
- 거래량 분석
- 가격 목표 도달 시기 예측
- 레버리지 ETF 특성 분석 (괴리율, 변동성 감쇄 등)
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. 데이터 수집
# ============================================================
print("=" * 80)
print("KODEX 코스닥150 레버리지 (233740.KS) 종합 기술적 분석 리포트")
print(f"분석일: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
print("=" * 80)

ticker = yf.Ticker("233740.KS")

# 일봉 데이터 (2년)
df_daily = ticker.history(period="2y", interval="1d")
# 주봉 데이터
df_weekly = ticker.history(period="5y", interval="1wk")
# 월봉 데이터
df_monthly = ticker.history(period="max", interval="1mo")

# 코스닥150 지수 대용 (KODEX 코스닥150 ETF - 229200.KS)
try:
    kosdaq150 = yf.Ticker("229200.KS")
    df_kosdaq150 = kosdaq150.history(period="2y", interval="1d")
    has_base_index = len(df_kosdaq150) > 0
except:
    has_base_index = False

if df_daily.empty:
    print("ERROR: 데이터를 가져올 수 없습니다.")
    exit(1)

print(f"\n데이터 수집 완료:")
print(f"  일봉: {len(df_daily)}일 ({df_daily.index[0].strftime('%Y-%m-%d')} ~ {df_daily.index[-1].strftime('%Y-%m-%d')})")
print(f"  주봉: {len(df_weekly)}주")
print(f"  월봉: {len(df_monthly)}월")
if has_base_index:
    print(f"  기초지수(코스닥150 ETF): {len(df_kosdaq150)}일")

# ============================================================
# 2. 기본 현황
# ============================================================
latest = df_daily.iloc[-1]
prev = df_daily.iloc[-2]
current_price = latest['Close']
change = current_price - prev['Close']
change_pct = (change / prev['Close']) * 100

print(f"\n{'─' * 80}")
print(f"■ 현재 가격 현황")
print(f"{'─' * 80}")
print(f"  현재가: {current_price:,.0f}원")
print(f"  전일 대비: {change:+,.0f}원 ({change_pct:+.2f}%)")
print(f"  당일 거래량: {latest['Volume']:,.0f}주")
print(f"  당일 고가: {latest['High']:,.0f}원 / 저가: {latest['Low']:,.0f}원")

# 52주 고가/저가
high_52w = df_daily['High'].tail(252).max()
low_52w = df_daily['Low'].tail(252).min()
print(f"  52주 최고가: {high_52w:,.0f}원")
print(f"  52주 최저가: {low_52w:,.0f}원")
print(f"  52주 최고가 대비: {((current_price/high_52w)-1)*100:.1f}%")
print(f"  52주 최저가 대비: {((current_price/low_52w)-1)*100:.1f}%")

# 역대 기록
all_time_high = df_weekly['High'].max()
all_time_low = df_weekly['Low'].min()
print(f"\n  역대 최고가: {all_time_high:,.0f}원")
print(f"  역대 최저가: {all_time_low:,.0f}원")
print(f"  역대 최고가 대비: {((current_price/all_time_high)-1)*100:.1f}%")

# ============================================================
# 3. 레버리지 ETF 특성 분석
# ============================================================
print(f"\n{'─' * 80}")
print(f"■ 레버리지 ETF 특성 분석")
print(f"{'─' * 80}")

print(f"""
  [레버리지 ETF 기본 정보]
  - 기초지수: 코스닥150 지수
  - 목표 배율: 일일 수익률의 2배 추종
  - 운용사: 삼성자산운용 (KODEX)
  
  ⚠️  레버리지 ETF 투자 시 주의사항:
  - 일일 수익률의 2배를 추종하므로, 장기 보유 시 '변동성 감쇄(Volatility Decay)' 발생
  - 횡보장에서는 기초지수보다 손실이 커질 수 있음
  - 방향성이 뚜렷할 때(강한 상승/하락 추세) 효과적
""")

# 변동성 감쇄 분석
daily_returns = df_daily['Close'].pct_change().dropna()

if has_base_index:
    base_returns = df_kosdaq150['Close'].pct_change().dropna()
    
    # 기간별 수익률 비교
    for label, days in [('1개월', 21), ('3개월', 63), ('6개월', 126), ('1년', 252)]:
        if len(df_daily) > days and len(df_kosdaq150) > days:
            lev_ret = (df_daily['Close'].iloc[-1] / df_daily['Close'].iloc[-days-1] - 1) * 100
            base_ret = (df_kosdaq150['Close'].iloc[-1] / df_kosdaq150['Close'].iloc[-days-1] - 1) * 100
            ideal_lev = base_ret * 2
            decay = lev_ret - ideal_lev
            print(f"  {label}: 기초지수 {base_ret:+.1f}% | 레버리지 {lev_ret:+.1f}% | 이상적 2배 {ideal_lev:+.1f}% | 괴리 {decay:+.1f}%p")
    
    print(f"\n  → 괴리가 마이너스일수록 변동성 감쇄가 크게 발생한 것")

# 일일 변동성 분석
vol_20 = daily_returns.tail(20).std() * np.sqrt(252) * 100
vol_60 = daily_returns.tail(60).std() * np.sqrt(252) * 100
vol_120 = daily_returns.tail(120).std() * np.sqrt(252) * 100
print(f"\n  [변동성 (연환산)]")
print(f"    20일: {vol_20:.1f}%")
print(f"    60일: {vol_60:.1f}%")
print(f"    120일: {vol_120:.1f}%")
print(f"    → 레버리지 ETF이므로 일반 ETF 대비 약 2배 수준의 변동성")

# 최대 낙폭 (MDD) 분석
rolling_max = df_daily['Close'].cummax()
drawdown = (df_daily['Close'] / rolling_max - 1) * 100
mdd = drawdown.min()
mdd_date = drawdown.idxmin().strftime('%Y-%m-%d')
print(f"\n  [최대 낙폭(MDD)]")
print(f"    2년 MDD: {mdd:.1f}% (발생일: {mdd_date})")

# 1년 MDD
dd_1y = drawdown.tail(252)
mdd_1y = dd_1y.min()
print(f"    1년 MDD: {mdd_1y:.1f}%")

# ============================================================
# 4. 기술적 지표 계산
# ============================================================
def calculate_indicators(df):
    """기술적 지표 계산"""
    df['MA5'] = df['Close'].rolling(window=5).mean()
    df['MA10'] = df['Close'].rolling(window=10).mean()
    df['MA20'] = df['Close'].rolling(window=20).mean()
    df['MA60'] = df['Close'].rolling(window=60).mean()
    df['MA120'] = df['Close'].rolling(window=120).mean()
    df['MA200'] = df['Close'].rolling(window=200).mean()
    
    # RSI
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # MACD
    exp12 = df['Close'].ewm(span=12, adjust=False).mean()
    exp26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = exp12 - exp26
    df['Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    df['MACD_Hist'] = df['MACD'] - df['Signal']
    
    # 볼린저 밴드
    df['BB_Mid'] = df['Close'].rolling(window=20).mean()
    bb_std = df['Close'].rolling(window=20).std()
    df['BB_Upper'] = df['BB_Mid'] + (bb_std * 2)
    df['BB_Lower'] = df['BB_Mid'] - (bb_std * 2)
    df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / df['BB_Mid'] * 100
    
    # 스토캐스틱
    low_14 = df['Low'].rolling(window=14).min()
    high_14 = df['High'].rolling(window=14).max()
    df['Stoch_K'] = ((df['Close'] - low_14) / (high_14 - low_14)) * 100
    df['Stoch_D'] = df['Stoch_K'].rolling(window=3).mean()
    
    # 거래량 이동평균
    df['Vol_MA5'] = df['Volume'].rolling(window=5).mean()
    df['Vol_MA20'] = df['Volume'].rolling(window=20).mean()
    df['Vol_MA60'] = df['Volume'].rolling(window=60).mean()
    
    # OBV
    obv = [0]
    for i in range(1, len(df)):
        if df['Close'].iloc[i] > df['Close'].iloc[i-1]:
            obv.append(obv[-1] + df['Volume'].iloc[i])
        elif df['Close'].iloc[i] < df['Close'].iloc[i-1]:
            obv.append(obv[-1] - df['Volume'].iloc[i])
        else:
            obv.append(obv[-1])
    df['OBV'] = obv
    
    return df

df_daily = calculate_indicators(df_daily)

# 주봉/월봉에도 지표 추가
for df_tf in [df_weekly, df_monthly]:
    df_tf['MA5'] = df_tf['Close'].rolling(window=5).mean()
    df_tf['MA10'] = df_tf['Close'].rolling(window=10).mean()
    df_tf['MA20'] = df_tf['Close'].rolling(window=20).mean()
    delta = df_tf['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df_tf['RSI'] = 100 - (100 / (1 + rs))
    exp12 = df_tf['Close'].ewm(span=12, adjust=False).mean()
    exp26 = df_tf['Close'].ewm(span=26, adjust=False).mean()
    df_tf['MACD'] = exp12 - exp26
    df_tf['Signal'] = df_tf['MACD'].ewm(span=9, adjust=False).mean()

# ============================================================
# 5. 일봉 분석
# ============================================================
print(f"\n{'─' * 80}")
print(f"■ 일봉 기술적 분석")
print(f"{'─' * 80}")

d = df_daily.iloc[-1]
print(f"\n  [이동평균선]")
for ma_name, ma_col in [('5일', 'MA5'), ('10일', 'MA10'), ('20일', 'MA20'), ('60일', 'MA60'), ('120일', 'MA120'), ('200일', 'MA200')]:
    if pd.notna(d[ma_col]):
        diff_pct = ((current_price / d[ma_col]) - 1) * 100
        position = "▲ 위" if diff_pct > 0 else "▼ 아래"
        print(f"    {ma_name} 이평선: {d[ma_col]:,.0f}원 (현재가 {abs(diff_pct):.1f}% {position})")

# 이동평균선 배열
ma_values = {}
for ma_name, ma_col in [('5일', 'MA5'), ('10일', 'MA10'), ('20일', 'MA20'), ('60일', 'MA60'), ('120일', 'MA120')]:
    if pd.notna(d[ma_col]):
        ma_values[ma_name] = d[ma_col]

if len(ma_values) >= 4:
    sorted_mas = sorted(ma_values.items(), key=lambda x: x[1], reverse=True)
    arrangement = " > ".join([f"{k}({v:,.0f})" for k, v in sorted_mas])
    
    keys_order = [k for k, v in sorted_mas]
    ideal_bull = ['5일', '10일', '20일', '60일', '120일']
    ideal_bear = list(reversed(ideal_bull))
    
    if keys_order == ideal_bull[:len(keys_order)]:
        arr_type = "★ 정배열 (강한 상승 추세)"
    elif keys_order == ideal_bear[:len(keys_order)]:
        arr_type = "★ 역배열 (강한 하락 추세)"
    else:
        arr_type = "혼조세 (추세 전환 가능성)"
    
    print(f"\n  [이동평균선 배열]")
    print(f"    {arrangement}")
    print(f"    → {arr_type}")

# 골든/데드 크로스 탐지
print(f"\n  [이평선 크로스 감지 (최근 30일)]")
found_cross = False
for i in range(-30, -1):
    if abs(i) < len(df_daily):
        # 5일선과 20일선
        if pd.notna(df_daily['MA5'].iloc[i]) and pd.notna(df_daily['MA20'].iloc[i]):
            if pd.notna(df_daily['MA5'].iloc[i-1]) and pd.notna(df_daily['MA20'].iloc[i-1]):
                prev_diff = df_daily['MA5'].iloc[i-1] - df_daily['MA20'].iloc[i-1]
                curr_diff = df_daily['MA5'].iloc[i] - df_daily['MA20'].iloc[i]
                if prev_diff < 0 and curr_diff > 0:
                    print(f"    ★ 5일-20일 골든크로스: {df_daily.index[i].strftime('%Y-%m-%d')}")
                    found_cross = True
                elif prev_diff > 0 and curr_diff < 0:
                    print(f"    ★ 5일-20일 데드크로스: {df_daily.index[i].strftime('%Y-%m-%d')}")
                    found_cross = True
        # 20일선과 60일선
        if pd.notna(df_daily['MA20'].iloc[i]) and pd.notna(df_daily['MA60'].iloc[i]):
            if pd.notna(df_daily['MA20'].iloc[i-1]) and pd.notna(df_daily['MA60'].iloc[i-1]):
                prev_diff = df_daily['MA20'].iloc[i-1] - df_daily['MA60'].iloc[i-1]
                curr_diff = df_daily['MA20'].iloc[i] - df_daily['MA60'].iloc[i]
                if prev_diff < 0 and curr_diff > 0:
                    print(f"    ★ 20일-60일 골든크로스: {df_daily.index[i].strftime('%Y-%m-%d')}")
                    found_cross = True
                elif prev_diff > 0 and curr_diff < 0:
                    print(f"    ★ 20일-60일 데드크로스: {df_daily.index[i].strftime('%Y-%m-%d')}")
                    found_cross = True
if not found_cross:
    print(f"    최근 30일 내 주요 크로스 없음")

print(f"\n  [모멘텀 지표]")
print(f"    RSI(14): {d['RSI']:.1f}")
if d['RSI'] > 70:
    print(f"      → 과매수 구간 (조정 가능성)")
elif d['RSI'] < 30:
    print(f"      → 과매도 구간 (반등 가능성)")
elif d['RSI'] < 50:
    print(f"      → 약세 구간")
else:
    print(f"      → 강세 구간")

print(f"    MACD: {d['MACD']:,.0f}")
print(f"    MACD Signal: {d['Signal']:,.0f}")
print(f"    MACD Histogram: {d['MACD_Hist']:,.0f}")
if d['MACD'] > d['Signal']:
    print(f"      → MACD 매수 신호 (MACD > Signal)")
else:
    print(f"      → MACD 매도 신호 (MACD < Signal)")

# MACD 크로스 최근 감지
for i in range(-15, 0):
    if abs(i+1) < len(df_daily) and i+1 < 0:
        prev_hist = df_daily['MACD_Hist'].iloc[i]
        curr_hist = df_daily['MACD_Hist'].iloc[i+1]
        if pd.notna(prev_hist) and pd.notna(curr_hist):
            if prev_hist < 0 and curr_hist > 0:
                print(f"      → 최근 MACD 골든크로스: {df_daily.index[i+1].strftime('%Y-%m-%d')}")
            elif prev_hist > 0 and curr_hist < 0:
                print(f"      → 최근 MACD 데드크로스: {df_daily.index[i+1].strftime('%Y-%m-%d')}")

print(f"\n  [볼린저 밴드]")
print(f"    상단: {d['BB_Upper']:,.0f}원")
print(f"    중간: {d['BB_Mid']:,.0f}원")
print(f"    하단: {d['BB_Lower']:,.0f}원")
print(f"    밴드폭: {d['BB_Width']:.1f}%")
bb_position = (current_price - d['BB_Lower']) / (d['BB_Upper'] - d['BB_Lower']) * 100
print(f"    밴드 내 위치: {bb_position:.1f}% (0=하단, 100=상단)")
if d['BB_Width'] < 10:
    print(f"    → 밴드 수축 (큰 변동성 폭발 임박 가능)")

print(f"\n  [스토캐스틱]")
print(f"    %K: {d['Stoch_K']:.1f}")
print(f"    %D: {d['Stoch_D']:.1f}")
if d['Stoch_K'] > 80:
    print(f"      → 과매수 구간")
elif d['Stoch_K'] < 20:
    print(f"      → 과매도 구간")

# ============================================================
# 6. 주봉 분석
# ============================================================
print(f"\n{'─' * 80}")
print(f"■ 주봉 기술적 분석")
print(f"{'─' * 80}")

w = df_weekly.iloc[-1]
print(f"\n  최근 주봉:")
print(f"    시가: {w['Open']:,.0f}원 / 종가: {w['Close']:,.0f}원")
print(f"    고가: {w['High']:,.0f}원 / 저가: {w['Low']:,.0f}원")
weekly_change = ((w['Close'] / w['Open']) - 1) * 100
print(f"    주간 수익률: {weekly_change:+.2f}%")

print(f"\n  [주봉 이동평균선]")
for ma_name, ma_col in [('5주', 'MA5'), ('10주', 'MA10'), ('20주', 'MA20')]:
    if pd.notna(w[ma_col]):
        diff_pct = ((current_price / w[ma_col]) - 1) * 100
        position = "▲ 위" if diff_pct > 0 else "▼ 아래"
        print(f"    {ma_name} 이평선: {w[ma_col]:,.0f}원 ({abs(diff_pct):.1f}% {position})")

if pd.notna(w.get('RSI')):
    print(f"\n  주봉 RSI: {w['RSI']:.1f}")
if pd.notna(w.get('MACD')) and pd.notna(w.get('Signal')):
    print(f"  주봉 MACD: {w['MACD']:,.0f} / Signal: {w['Signal']:,.0f}")
    if w['MACD'] > w['Signal']:
        print(f"    → 주봉 MACD 매수 신호")
    else:
        print(f"    → 주봉 MACD 매도 신호")

recent_weeks = df_weekly.tail(8)
up_weeks = sum(1 for i in range(1, len(recent_weeks)) if recent_weeks['Close'].iloc[i] > recent_weeks['Close'].iloc[i-1])
down_weeks = len(recent_weeks) - 1 - up_weeks
print(f"\n  최근 {len(recent_weeks)-1}주 추세: 상승 {up_weeks}주 / 하락 {down_weeks}주")

# 주봉 패턴 분석
print(f"\n  [최근 5주 캔들 분석]")
for i in range(-5, 0):
    if abs(i) <= len(df_weekly):
        wk = df_weekly.iloc[i]
        body = wk['Close'] - wk['Open']
        upper_shadow = wk['High'] - max(wk['Open'], wk['Close'])
        lower_shadow = min(wk['Open'], wk['Close']) - wk['Low']
        wk_ret = ((wk['Close'] / wk['Open']) - 1) * 100
        
        if abs(body) < (wk['High'] - wk['Low']) * 0.1:
            candle_type = "도지(십자선)"
        elif body > 0 and upper_shadow < abs(body) * 0.3 and lower_shadow > abs(body):
            candle_type = "망치형(반등신호)"
        elif body < 0 and lower_shadow < abs(body) * 0.3 and upper_shadow > abs(body):
            candle_type = "유성형(하락신호)"
        elif body > 0:
            candle_type = "양봉"
        else:
            candle_type = "음봉"
        
        date_str = wk.name.strftime('%m/%d')
        print(f"    {date_str}: {wk_ret:+.1f}% | {candle_type} | 거래량 {wk['Volume']:,.0f}")

# ============================================================
# 7. 월봉 분석
# ============================================================
print(f"\n{'─' * 80}")
print(f"■ 월봉 기술적 분석")
print(f"{'─' * 80}")

m = df_monthly.iloc[-1]
print(f"\n  최근 월봉:")
print(f"    시가: {m['Open']:,.0f}원 / 종가: {m['Close']:,.0f}원")

if pd.notna(m.get('MA5')):
    print(f"\n  [월봉 이동평균선]")
    for ma_name, ma_col in [('5월', 'MA5'), ('10월', 'MA10'), ('20월', 'MA20')]:
        if pd.notna(m[ma_col]):
            diff_pct = ((current_price / m[ma_col]) - 1) * 100
            position = "▲ 위" if diff_pct > 0 else "▼ 아래"
            print(f"    {ma_name} 이평선: {m[ma_col]:,.0f}원 ({abs(diff_pct):.1f}% {position})")

if pd.notna(m.get('RSI')):
    print(f"\n  월봉 RSI: {m['RSI']:.1f}")

print(f"\n  [최근 12개월 수익률]")
months_to_show = min(12, len(df_monthly))
for i in range(-months_to_show, 0):
    if abs(i) <= len(df_monthly):
        month_data = df_monthly.iloc[i]
        month_ret = ((month_data['Close'] / month_data['Open']) - 1) * 100
        month_label = month_data.name.strftime('%Y-%m')
        bar_len = int(abs(month_ret) / 1.0)
        bar = "█" * min(bar_len, 50)
        direction = "+" if month_ret > 0 else ""
        color_indicator = "▲" if month_ret > 0 else "▼"
        print(f"    {month_label}: {direction}{month_ret:>6.1f}% {color_indicator} {bar}")

# 연간 수익률
print(f"\n  [연간 수익률]")
for year in sorted(df_monthly.index.year.unique()):
    year_data = df_monthly[df_monthly.index.year == year]
    if len(year_data) >= 2:
        year_ret = ((year_data['Close'].iloc[-1] / year_data['Open'].iloc[0]) - 1) * 100
        print(f"    {year}년: {year_ret:+.1f}%")

# ============================================================
# 8. 거래량 분석
# ============================================================
print(f"\n{'─' * 80}")
print(f"■ 거래량 분석")
print(f"{'─' * 80}")

print(f"\n  당일 거래량: {d['Volume']:,.0f}주")
if pd.notna(d['Vol_MA5']):
    print(f"  5일 평균 거래량: {d['Vol_MA5']:,.0f}주")
if pd.notna(d['Vol_MA20']):
    print(f"  20일 평균 거래량: {d['Vol_MA20']:,.0f}주")
if pd.notna(d['Vol_MA60']):
    print(f"  60일 평균 거래량: {d['Vol_MA60']:,.0f}주")
    
if pd.notna(d['Vol_MA20']):
    vol_ratio = d['Volume'] / d['Vol_MA20']
    print(f"\n  거래량 비율 (당일/20일평균): {vol_ratio:.2f}배")
    if vol_ratio > 3:
        print(f"    → 거래량 폭증 (강한 추세 변환 또는 이벤트)")
    elif vol_ratio > 2:
        print(f"    → 거래량 급증 (추세 전환 신호)")
    elif vol_ratio > 1.5:
        print(f"    → 거래량 증가 (관심 증가)")
    elif vol_ratio < 0.5:
        print(f"    → 거래량 급감 (관망세, 에너지 축적)")
    elif vol_ratio < 0.7:
        print(f"    → 거래량 감소 (관심 저하)")

# OBV
obv_recent = df_daily['OBV'].tail(20)
obv_slope = (obv_recent.iloc[-1] - obv_recent.iloc[0]) / len(obv_recent)
print(f"\n  OBV 20일 추세: {'상승' if obv_slope > 0 else '하락'}")
print(f"    → {'매수세 우위' if obv_slope > 0 else '매도세 우위'}")

# 거래대금 추정 (가격 * 거래량)
est_turnover = current_price * d['Volume']
avg_turnover_20 = (df_daily['Close'] * df_daily['Volume']).tail(20).mean()
print(f"\n  당일 추정 거래대금: {est_turnover/1e8:,.0f}억원")
print(f"  20일 평균 거래대금: {avg_turnover_20/1e8:,.0f}억원")

# 거래량-가격 괴리
price_up = current_price > df_daily['Close'].iloc[-6]
vol_up = d['Volume'] > d['Vol_MA5'] if pd.notna(d['Vol_MA5']) else False
print(f"\n  [거래량-가격 괴리 분석]")
if price_up and vol_up:
    print(f"    가격↑ + 거래량↑ → 건강한 상승 (추세 지속)")
elif price_up and not vol_up:
    print(f"    가격↑ + 거래량↓ → 상승 에너지 약화")
elif not price_up and vol_up:
    print(f"    가격↓ + 거래량↑ → 매도 압력 / 바닥 형성 가능")
else:
    print(f"    가격↓ + 거래량↓ → 관망세 (하락 지속 또는 바닥 다지기)")

# ============================================================
# 9. 지지/저항 분석
# ============================================================
print(f"\n{'─' * 80}")
print(f"■ 주요 지지/저항선 분석")
print(f"{'─' * 80}")

# 피봇 포인트
pivot = (latest['High'] + latest['Low'] + latest['Close']) / 3
r1 = 2 * pivot - latest['Low']
r2 = pivot + (latest['High'] - latest['Low'])
s1 = 2 * pivot - latest['High']
s2 = pivot - (latest['High'] - latest['Low'])

print(f"\n  [피봇 포인트]")
print(f"    R2: {r2:,.0f}원")
print(f"    R1: {r1:,.0f}원")
print(f"    피봇: {pivot:,.0f}원")
print(f"    S1: {s1:,.0f}원")
print(f"    S2: {s2:,.0f}원")

# 주요 가격대
print(f"\n  [주요 심리적/기술적 가격대]")
price_levels = sorted(set([
    10000, 12000, 14000, 15000, 16000, 18000, 20000, 22000, 25000, 30000, 35000, 40000
]))
for p in price_levels:
    diff = ((p / current_price) - 1) * 100
    if abs(diff) < 80:
        marker = " ◀ 현재가 근처" if abs(diff) < 5 else ""
        print(f"    {p:>10,}원 (현재가 대비 {diff:+.1f}%){marker}")

# ============================================================
# 10. 추세 분석 및 가격 예측
# ============================================================
print(f"\n{'─' * 80}")
print(f"■ 추세 분석 및 가격 예측")
print(f"{'─' * 80}")

# 기간별 수익률
periods = {
    '1주': 5, '2주': 10, '1개월': 21, '3개월': 63,
    '6개월': 126, '1년': 252
}

print(f"\n  [기간별 수익률]")
for label, days in periods.items():
    if len(df_daily) > days:
        past_price = df_daily['Close'].iloc[-days-1]
        ret = ((current_price / past_price) - 1) * 100
        annual_ret = ret * (252 / days) if days < 252 else ret
        print(f"    {label:>6s}: {ret:+.1f}% (연환산: {annual_ret:+.1f}%)")

# 추세 분석
print(f"\n  [선형 추세 분석]")
for label, days in [('20일', 20), ('60일', 60), ('120일', 120)]:
    if len(df_daily) >= days:
        recent = df_daily['Close'].tail(days)
        x = np.arange(len(recent))
        slope, intercept = np.polyfit(x, recent.values, 1)
        direction = "상승" if slope > 0 else "하락"
        daily_pct = (slope / recent.mean()) * 100
        print(f"    {label} 추세: {slope:+,.0f}원/일 ({daily_pct:+.3f}%/일) → {direction}")

# 60일 추세 기반
recent_60 = df_daily['Close'].tail(60)
x = np.arange(len(recent_60))
slope_60, intercept_60 = np.polyfit(x, recent_60.values, 1)

recent_20 = df_daily['Close'].tail(20)
x20 = np.arange(len(recent_20))
slope_20, intercept_20 = np.polyfit(x20, recent_20.values, 1)

# ============================================================
# 11. 가격 목표 시나리오 분석
# ============================================================
print(f"\n{'─' * 80}")
print(f"■ 가격 목표 도달 시기 예측")
print(f"{'─' * 80}")

# 과거 최고가, 주요 목표가 설정
# 레버리지 ETF이므로 과거 고점 기준으로 목표 설정
target_prices = {}

# 동적으로 목표가 설정
if current_price < 20000:
    target_prices = {
        '20,000원': 20000,
        '25,000원': 25000,
        '30,000원': 30000,
        '40,000원': 40000,
    }
elif current_price < 30000:
    target_prices = {
        '30,000원': 30000,
        '40,000원': 40000,
        '50,000원': 50000,
    }
else:
    target_prices = {
        f'{int(current_price*1.2):,}원': int(current_price * 1.2),
        f'{int(current_price*1.5):,}원': int(current_price * 1.5),
        f'{int(current_price*2.0):,}원': int(current_price * 2.0),
    }

# 역대 최고가도 추가
if current_price < all_time_high:
    target_prices[f'역대 최고({all_time_high:,.0f}원)'] = all_time_high

avg_daily_return = daily_returns.tail(60).mean()
conservative_daily = daily_returns.tail(252).mean()

print(f"\n  현재가: {current_price:,.0f}원")
print(f"  역대 최고가: {all_time_high:,.0f}원 (현재가 대비 {((all_time_high/current_price)-1)*100:+.1f}%)")
print(f"  최근 60일 평균 일일 수익률: {avg_daily_return*100:.3f}%")
print(f"  최근 1년 평균 일일 수익률: {conservative_daily*100:.3f}%")

for target_name, target_price in sorted(target_prices.items(), key=lambda x: x[1]):
    if current_price >= target_price:
        print(f"\n  ■ {target_name}: 이미 달성!")
        continue
    
    gap_pct = ((target_price / current_price) - 1) * 100
    print(f"\n  ■ {target_name} - 현재가 대비 +{gap_pct:.1f}% 필요")
    print(f"  {'.' * 60}")
    
    # 시나리오 1: 선형 추세
    if slope_60 > 0:
        days_linear = (target_price - current_price) / slope_60
        target_date = datetime.now() + timedelta(days=days_linear * 1.4)
        print(f"    시나리오1 (60일 추세 연장):")
        print(f"      → 약 {days_linear:.0f} 영업일 ({days_linear/21:.1f}개월)")
        print(f"      → 예상 시기: {target_date.strftime('%Y년 %m월')}경")
    else:
        print(f"    시나리오1 (60일 추세 연장):")
        print(f"      → 현재 하락 추세로 선형 예측 불가")
    
    # 시나리오 2: 낙관적 (코스닥 연 30% 상승 = 레버리지 약 연 60% 효과 기대, 감쇄 감안 45%)
    opt_annual = 0.45
    opt_daily = (1 + opt_annual) ** (1/252) - 1
    days_opt = np.log(target_price / current_price) / np.log(1 + opt_daily)
    target_date_opt = datetime.now() + timedelta(days=days_opt * 1.4)
    print(f"    시나리오2 (낙관적, 코스닥 호황 연45%):")
    print(f"      → 약 {days_opt:.0f} 영업일 ({days_opt/21:.1f}개월)")
    print(f"      → 예상 시기: {target_date_opt.strftime('%Y년 %m월')}경")
    
    # 시나리오 3: 보수적 (연 20%)
    con_annual = 0.20
    con_daily = (1 + con_annual) ** (1/252) - 1
    days_con = np.log(target_price / current_price) / np.log(1 + con_daily)
    target_date_con = datetime.now() + timedelta(days=days_con * 1.4)
    print(f"    시나리오3 (보수적, 연 20% 상승):")
    print(f"      → 약 {days_con:.0f} 영업일 ({days_con/21:.1f}개월)")
    print(f"      → 예상 시기: {target_date_con.strftime('%Y년 %m월')}경")
    
    # 시나리오 4: 코스닥 강세장 (연 80% - 2020~2021년 수준)
    boom_annual = 0.80
    boom_daily = (1 + boom_annual) ** (1/252) - 1
    days_boom = np.log(target_price / current_price) / np.log(1 + boom_daily)
    target_date_boom = datetime.now() + timedelta(days=days_boom * 1.4)
    print(f"    시나리오4 (코스닥 강세장, 연 80%):")
    print(f"      → 약 {days_boom:.0f} 영업일 ({days_boom/21:.1f}개월)")
    print(f"      → 예상 시기: {target_date_boom.strftime('%Y년 %m월')}경")

# ============================================================
# 12. 종합 시그널
# ============================================================
print(f"\n{'─' * 80}")
print(f"■ 종합 시그널 분석 (매수/매도 판단)")
print(f"{'─' * 80}")

bull_signals = 0
bear_signals = 0
total_signals = 0
signals = []

# 1. 이동평균 배열
if pd.notna(d.get('MA5')) and pd.notna(d.get('MA20')) and pd.notna(d.get('MA60')):
    total_signals += 1
    if d['MA5'] > d['MA20'] > d['MA60']:
        bull_signals += 1
        signals.append(("이동평균 배열", "매수", "단기>중기>장기 정배열"))
    elif d['MA5'] < d['MA20'] < d['MA60']:
        bear_signals += 1
        signals.append(("이동평균 배열", "매도", "단기<중기<장기 역배열"))
    else:
        signals.append(("이동평균 배열", "중립", "혼조"))

# 2. 200일 이평선
total_signals += 1
if pd.notna(d.get('MA200')):
    if current_price > d['MA200']:
        bull_signals += 1
        signals.append(("200일 이평선", "매수", f"현재가 > 200일선({d['MA200']:,.0f})"))
    else:
        bear_signals += 1
        signals.append(("200일 이평선", "매도", f"현재가 < 200일선({d['MA200']:,.0f})"))

# 3. RSI
total_signals += 1
if d['RSI'] < 30:
    bull_signals += 1
    signals.append(("RSI", "매수", f"과매도({d['RSI']:.0f})"))
elif d['RSI'] > 70:
    bear_signals += 1
    signals.append(("RSI", "매도", f"과매수({d['RSI']:.0f})"))
elif d['RSI'] > 50:
    bull_signals += 0.5
    signals.append(("RSI", "약매수", f"강세({d['RSI']:.0f})"))
else:
    bear_signals += 0.5
    signals.append(("RSI", "약매도", f"약세({d['RSI']:.0f})"))

# 4. MACD
total_signals += 1
if d['MACD'] > d['Signal']:
    bull_signals += 1
    signals.append(("MACD", "매수", "MACD > Signal"))
else:
    bear_signals += 1
    signals.append(("MACD", "매도", "MACD < Signal"))

# 5. 볼린저밴드
total_signals += 1
if bb_position < 20:
    bull_signals += 1
    signals.append(("볼린저밴드", "매수", f"하단 근접({bb_position:.0f}%)"))
elif bb_position > 80:
    bear_signals += 1
    signals.append(("볼린저밴드", "매도", f"상단 근접({bb_position:.0f}%)"))
else:
    signals.append(("볼린저밴드", "중립", f"중간({bb_position:.0f}%)"))

# 6. 스토캐스틱
total_signals += 1
if d['Stoch_K'] < 20:
    bull_signals += 1
    signals.append(("스토캐스틱", "매수", f"과매도(%K={d['Stoch_K']:.0f})"))
elif d['Stoch_K'] > 80:
    bear_signals += 1
    signals.append(("스토캐스틱", "매도", f"과매수(%K={d['Stoch_K']:.0f})"))
else:
    signals.append(("스토캐스틱", "중립", f"%K={d['Stoch_K']:.0f}"))

# 7. OBV
total_signals += 1
if obv_slope > 0:
    bull_signals += 1
    signals.append(("OBV", "매수", "매수세 유입"))
else:
    bear_signals += 1
    signals.append(("OBV", "매도", "매도세 우위"))

# 8. 거래량
total_signals += 1
if pd.notna(d['Vol_MA20']) and d['Volume'] > d['Vol_MA20'] and current_price > prev['Close']:
    bull_signals += 1
    signals.append(("거래량", "매수", "가격상승+거래량증가"))
elif pd.notna(d['Vol_MA20']) and d['Volume'] > d['Vol_MA20'] and current_price < prev['Close']:
    bear_signals += 1
    signals.append(("거래량", "매도", "가격하락+거래량증가"))
else:
    signals.append(("거래량", "중립", "특이사항 없음"))

# 9. 주봉 MACD
total_signals += 1
if pd.notna(w.get('MACD')) and pd.notna(w.get('Signal')):
    if w['MACD'] > w['Signal']:
        bull_signals += 1
        signals.append(("주봉 MACD", "매수", "주봉 MACD > Signal"))
    else:
        bear_signals += 1
        signals.append(("주봉 MACD", "매도", "주봉 MACD < Signal"))

# 10. 월봉 RSI
total_signals += 1
if pd.notna(m.get('RSI')):
    if m['RSI'] < 30:
        bull_signals += 1
        signals.append(("월봉 RSI", "매수", f"월봉 과매도({m['RSI']:.0f})"))
    elif m['RSI'] > 70:
        bear_signals += 1
        signals.append(("월봉 RSI", "매도", f"월봉 과매수({m['RSI']:.0f})"))
    elif m['RSI'] > 50:
        bull_signals += 0.5
        signals.append(("월봉 RSI", "약매수", f"월봉 강세({m['RSI']:.0f})"))
    else:
        bear_signals += 0.5
        signals.append(("월봉 RSI", "약매도", f"월봉 약세({m['RSI']:.0f})"))

print(f"\n  {'지표':<15} {'신호':<8} {'근거'}")
print(f"  {'─'*15} {'─'*8} {'─'*40}")
for name, signal, reason in signals:
    emoji = "🟢" if "매수" in signal else "🔴" if "매도" in signal else "⚪"
    print(f"  {emoji} {name:<13} {signal:<8} {reason}")

print(f"\n  종합 점수: 매수 {bull_signals}/{total_signals} vs 매도 {bear_signals}/{total_signals}")
bull_pct = bull_signals / total_signals * 100
if bull_pct >= 70:
    verdict = "강력 매수"
elif bull_pct >= 55:
    verdict = "매수"
elif bull_pct >= 45:
    verdict = "중립/관망"
elif bull_pct >= 30:
    verdict = "매도"
else:
    verdict = "강력 매도"
print(f"  종합 판단: ★ {verdict} ★ (매수 비율: {bull_pct:.0f}%)")

# ============================================================
# 13. 코스닥 시장 영향 요인
# ============================================================
print(f"\n{'─' * 80}")
print(f"■ 코스닥150 레버리지 주가에 영향을 미치는 핵심 요인")
print(f"{'─' * 80}")

print("""
  [코스닥150 레버리지 ETF 특성]
  - 코스닥150 지수의 일일 수익률 2배를 추종
  - 상승장에서 수익 극대화, 하락장에서 손실 확대
  - 횡보장에서 변동성 감쇄로 장기 보유 시 불리
  - 단기~중기 트레이딩에 적합, 장기 투자는 권장하지 않음

  [코스닥 상승 동력]
  1. AI/반도체: AI 투자 확대에 따른 팹리스/장비주 수혜
  2. 바이오/제약: 신약 개발 성과, FDA 승인 이벤트
  3. 2차전지 소재: 양극재, 음극재, 전해질 업체
  4. 글로벌 성장주 랠리: 나스닥 강세 시 코스닥 동반 상승
  5. 외국인/기관 수급: 코스닥 순매수 전환 시 강한 상승
  6. 금리 인하 사이클: 성장주 밸류에이션 회복
  7. 정부 코스닥 활성화 정책
  
  [코스닥 하락 리스크]
  1. 미국 금리 인상/긴축 장기화: 성장주 밸류에이션 압박
  2. 글로벌 경기 침체 우려
  3. 반도체 다운사이클
  4. 바이오 임상 실패 이벤트
  5. 코스닥 대형주 실적 부진
  6. 환율 급등 (원화 약세)
  7. 지정학적 리스크 (한반도 등)
  8. 개인투자자 이탈 (코스닥 유동성 감소)
  
  [레버리지 ETF 리스크 추가 요인]
  - 변동성 감쇄: 상승/하락 반복 시 원금 잠식
  - 일일 리밸런싱 비용
  - 추적 오차 누적
  - 극단적 하락 시 원금 회복 매우 어려움
    (예: -50% 하락 후 원금 회복에 +100% 상승 필요)
""")

# ============================================================
# 14. LGES vs 코스닥150 레버리지 비교
# ============================================================
print(f"{'─' * 80}")
print(f"■ LG에너지솔루션 vs 코스닥150 레버리지 비교")
print(f"{'─' * 80}")

try:
    lges = yf.Ticker("373220.KS")
    df_lges = lges.history(period="1y", interval="1d")
    
    if len(df_lges) > 0 and len(df_daily) > 0:
        # 공통 기간 수익률 비교
        for label, days in [('1개월', 21), ('3개월', 63), ('6개월', 126), ('1년', 252)]:
            if len(df_lges) > days and len(df_daily) > days:
                lges_ret = (df_lges['Close'].iloc[-1] / df_lges['Close'].iloc[-days-1] - 1) * 100
                kosdaq_lev_ret = (df_daily['Close'].iloc[-1] / df_daily['Close'].iloc[-days-1] - 1) * 100
                winner = "LG에너지솔루션" if lges_ret > kosdaq_lev_ret else "코스닥150레버리지"
                print(f"\n  {label}:")
                print(f"    LG에너지솔루션:    {lges_ret:+.1f}%")
                print(f"    코스닥150레버리지: {kosdaq_lev_ret:+.1f}%")
                print(f"    → {winner} 우위")
        
        # 변동성 비교
        lges_vol = df_lges['Close'].pct_change().dropna().tail(60).std() * np.sqrt(252) * 100
        kosdaq_vol = daily_returns.tail(60).std() * np.sqrt(252) * 100
        print(f"\n  60일 변동성 비교:")
        print(f"    LG에너지솔루션:    {lges_vol:.1f}%")
        print(f"    코스닥150레버리지: {kosdaq_vol:.1f}%")
except:
    print(f"  (LG에너지솔루션 데이터 비교 불가)")

# ============================================================
# 15. 최종 종합 의견
# ============================================================
print(f"\n{'═' * 80}")
print(f"■ 최종 종합 분석 의견")
print(f"{'═' * 80}")

print(f"""
  현재가: {current_price:,.0f}원
  역대 최고가: {all_time_high:,.0f}원 (현재가 대비 {((all_time_high/current_price)-1)*100:+.1f}%)
  기술적 종합 판단: ★ {verdict} ★

  [단기 전망 (1~3개월)]
  - RSI: {d['RSI']:.0f} ({'과매도 반등 기대' if d['RSI'] < 30 else '과매수 조정 주의' if d['RSI'] > 70 else '약세 구간' if d['RSI'] < 50 else '강세 구간'})
  - MACD: {'골든크로스(매수)' if d['MACD'] > d['Signal'] else '데드크로스(매도)'}
  - 스토캐스틱: %K={d['Stoch_K']:.0f} ({'과매도' if d['Stoch_K'] < 20 else '과매수' if d['Stoch_K'] > 80 else '중립'})
  - 20일 변동성: 연환산 {vol_20:.1f}%
  
  [중기 전망 (3~12개월)]
  - 60일 추세: {slope_60:+,.0f}원/일 ({'상승' if slope_60 > 0 else '하락'})
  - 주봉 MACD: {'매수' if w.get('MACD', 0) > w.get('Signal', 0) else '매도'} 신호
  - 코스닥 시장 전반의 방향성이 핵심
  
  [투자 전략 제안]
  - 레버리지 ETF는 추세 추종 전략에 적합
  - 코스닥 상승 추세 확인 후 진입 권장
  - 이동평균선 정배열 전환 시 매수, 역배열 전환 시 매도
  - 반드시 손절라인 설정 (예: -10~15%)
  - 장기 보유 지양, 추세가 꺾이면 즉시 대응
  
  ⚠️  주의사항: 
  - 레버리지 ETF는 고위험 상품으로 원금 손실 위험이 큼
  - 본 분석은 과거 데이터 기반이며, 미래 수익을 보장하지 않음
  - 투자 판단은 본인의 책임하에 이루어져야 합니다
""")

print("=" * 80)
print("분석 완료")
print("=" * 80)
