#!/usr/bin/env python3
"""
LG에너지솔루션 (373220.KS) 종합 주가 분석
- 일봉/주봉/월봉 기술적 분석
- 이동평균선, RSI, MACD, 볼린저밴드
- 거래량 분석
- 가격 목표 도달 시기 예측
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
print("LG에너지솔루션 (373220.KS) 종합 기술적 분석 리포트")
print(f"분석일: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
print("=" * 80)

ticker = yf.Ticker("373220.KS")

# 일봉 데이터 (2년)
df_daily = ticker.history(period="2y", interval="1d")
# 주봉 데이터
df_weekly = ticker.history(period="5y", interval="1wk")
# 월봉 데이터
df_monthly = ticker.history(period="max", interval="1mo")

if df_daily.empty:
    print("ERROR: 데이터를 가져올 수 없습니다. 네트워크 연결을 확인하세요.")
    exit(1)

print(f"\n데이터 수집 완료:")
print(f"  일봉: {len(df_daily)}일 ({df_daily.index[0].strftime('%Y-%m-%d')} ~ {df_daily.index[-1].strftime('%Y-%m-%d')})")
print(f"  주봉: {len(df_weekly)}주")
print(f"  월봉: {len(df_monthly)}월")

# ============================================================
# 2. 기본 현황
# ============================================================
latest = df_daily.iloc[-1]
prev = df_daily.iloc[-2]
current_price = latest['Close']
change = current_price - prev['Close']
change_pct = (change / prev['Close']) * 100

print(f"\n{'─' * 80}")
print(f"■ 현재 주가 현황")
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

# ============================================================
# 3. 기술적 지표 계산 함수
# ============================================================
def calculate_indicators(df):
    """기술적 지표 계산"""
    # 이동평균선
    df['MA5'] = df['Close'].rolling(window=5).mean()
    df['MA10'] = df['Close'].rolling(window=10).mean()
    df['MA20'] = df['Close'].rolling(window=20).mean()
    df['MA60'] = df['Close'].rolling(window=60).mean()
    df['MA120'] = df['Close'].rolling(window=120).mean()
    df['MA200'] = df['Close'].rolling(window=200).mean()
    
    # RSI (14일)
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
    
    # ADX (Average Directional Index)
    plus_dm = df['High'].diff()
    minus_dm = df['Low'].diff()
    plus_dm[plus_dm < 0] = 0
    minus_dm[minus_dm > 0] = 0
    
    tr1 = pd.DataFrame(df['High'] - df['Low'])
    tr2 = pd.DataFrame(abs(df['High'] - df['Close'].shift(1)))
    tr3 = pd.DataFrame(abs(df['Low'] - df['Close'].shift(1)))
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    
    # OBV (On Balance Volume)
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

# 지표 계산
df_daily = calculate_indicators(df_daily)

# 주봉/월봉에도 간단한 이동평균 추가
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
# 4. 일봉 분석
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

# 이동평균선 배열 분석
ma_values = {}
for ma_name, ma_col in [('5일', 'MA5'), ('10일', 'MA10'), ('20일', 'MA20'), ('60일', 'MA60'), ('120일', 'MA120')]:
    if pd.notna(d[ma_col]):
        ma_values[ma_name] = d[ma_col]

if len(ma_values) >= 4:
    sorted_mas = sorted(ma_values.items(), key=lambda x: x[1], reverse=True)
    arrangement = " > ".join([f"{k}({v:,.0f})" for k, v in sorted_mas])
    
    # 정배열/역배열 판단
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

# MACD 크로스 감지
for i in range(-10, 0):
    if i+1 < 0:
        prev_hist = df_daily['MACD_Hist'].iloc[i]
        curr_hist = df_daily['MACD_Hist'].iloc[i+1]
        if prev_hist < 0 and curr_hist > 0:
            cross_date = df_daily.index[i+1].strftime('%Y-%m-%d')
            print(f"      → 최근 골든크로스: {cross_date}")
        elif prev_hist > 0 and curr_hist < 0:
            cross_date = df_daily.index[i+1].strftime('%Y-%m-%d')
            print(f"      → 최근 데드크로스: {cross_date}")

print(f"\n  [볼린저 밴드]")
print(f"    상단: {d['BB_Upper']:,.0f}원")
print(f"    중간: {d['BB_Mid']:,.0f}원")
print(f"    하단: {d['BB_Lower']:,.0f}원")
print(f"    밴드폭: {d['BB_Width']:.1f}%")
bb_position = (current_price - d['BB_Lower']) / (d['BB_Upper'] - d['BB_Lower']) * 100
print(f"    밴드 내 위치: {bb_position:.1f}% (0=하단, 100=상단)")

print(f"\n  [스토캐스틱]")
print(f"    %K: {d['Stoch_K']:.1f}")
print(f"    %D: {d['Stoch_D']:.1f}")
if d['Stoch_K'] > 80:
    print(f"      → 과매수 구간")
elif d['Stoch_K'] < 20:
    print(f"      → 과매도 구간")

# ============================================================
# 5. 주봉 분석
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

# 최근 주봉 추세 분석
recent_weeks = df_weekly.tail(8)
up_weeks = sum(1 for i in range(1, len(recent_weeks)) if recent_weeks['Close'].iloc[i] > recent_weeks['Close'].iloc[i-1])
down_weeks = len(recent_weeks) - 1 - up_weeks
print(f"\n  최근 {len(recent_weeks)-1}주 추세: 상승 {up_weeks}주 / 하락 {down_weeks}주")

# ============================================================
# 6. 월봉 분석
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

# 월간 수익률 추이
print(f"\n  [최근 6개월 수익률]")
for i in range(-6, 0):
    if abs(i) <= len(df_monthly):
        month_data = df_monthly.iloc[i]
        month_ret = ((month_data['Close'] / month_data['Open']) - 1) * 100
        month_label = month_data.name.strftime('%Y-%m')
        bar = "█" * int(abs(month_ret) / 0.5) if month_ret != 0 else ""
        direction = "+" if month_ret > 0 else ""
        print(f"    {month_label}: {direction}{month_ret:.1f}% {bar}")

# ============================================================
# 7. 거래량 분석
# ============================================================
print(f"\n{'─' * 80}")
print(f"■ 거래량 분석")
print(f"{'─' * 80}")

print(f"\n  당일 거래량: {d['Volume']:,.0f}주")
if pd.notna(d['Vol_MA5']):
    print(f"  5일 평균 거래량: {d['Vol_MA5']:,.0f}주")
if pd.notna(d['Vol_MA20']):
    print(f"  20일 평균 거래량: {d['Vol_MA20']:,.0f}주")
    vol_ratio = d['Volume'] / d['Vol_MA20']
    print(f"  거래량 비율 (당일/20일평균): {vol_ratio:.2f}배")
    if vol_ratio > 2:
        print(f"    → 거래량 급증 (추세 전환 또는 강한 움직임 신호)")
    elif vol_ratio > 1.5:
        print(f"    → 거래량 증가 (관심 증가)")
    elif vol_ratio < 0.5:
        print(f"    → 거래량 급감 (관망세)")

# OBV 추세
obv_recent = df_daily['OBV'].tail(20)
obv_slope = (obv_recent.iloc[-1] - obv_recent.iloc[0]) / len(obv_recent)
print(f"\n  OBV(On Balance Volume) 20일 추세: {'상승' if obv_slope > 0 else '하락'}")
print(f"    → {'매수세 우위 (긍정적)' if obv_slope > 0 else '매도세 우위 (부정적)'}")

# 거래량 가격 괴리 분석
price_up = current_price > df_daily['Close'].iloc[-6]
vol_up = d['Volume'] > d['Vol_MA5'] if pd.notna(d['Vol_MA5']) else False
print(f"\n  [거래량-가격 괴리 분석]")
if price_up and vol_up:
    print(f"    가격↑ + 거래량↑ → 건강한 상승 추세")
elif price_up and not vol_up:
    print(f"    가격↑ + 거래량↓ → 상승 추세 약화 가능성")
elif not price_up and vol_up:
    print(f"    가격↓ + 거래량↑ → 매도 압력 증가 (투매 또는 바닥 근접)")
else:
    print(f"    가격↓ + 거래량↓ → 하락 추세 지속 (관망)")

# ============================================================
# 8. 지지/저항 분석
# ============================================================
print(f"\n{'─' * 80}")
print(f"■ 주요 지지/저항선 분석")
print(f"{'─' * 80}")

# 피봇 포인트
pivot = (latest['High'] + latest['Low'] + latest['Close']) / 3
r1 = 2 * pivot - latest['Low']
r2 = pivot + (latest['High'] - latest['Low'])
r3 = latest['High'] + 2 * (pivot - latest['Low'])
s1 = 2 * pivot - latest['High']
s2 = pivot - (latest['High'] - latest['Low'])
s3 = latest['Low'] - 2 * (latest['High'] - pivot)

print(f"\n  [피봇 포인트]")
print(f"    R3: {r3:,.0f}원")
print(f"    R2: {r2:,.0f}원")
print(f"    R1: {r1:,.0f}원")
print(f"    피봇: {pivot:,.0f}원")
print(f"    S1: {s1:,.0f}원")
print(f"    S2: {s2:,.0f}원")
print(f"    S3: {s3:,.0f}원")

# 주요 심리적 가격대
print(f"\n  [주요 심리적 가격대]")
targets = [300000, 350000, 400000, 450000, 500000, 550000, 600000, 650000, 700000]
for t in targets:
    diff = ((t / current_price) - 1) * 100
    if abs(diff) < 50:
        marker = " ← 현재가 근처" if abs(diff) < 3 else ""
        print(f"    {t:>10,}원 (현재가 대비 {diff:+.1f}%){marker}")

# ============================================================
# 9. 추세 분석 및 가격 도달 예측
# ============================================================
print(f"\n{'─' * 80}")
print(f"■ 추세 분석 및 가격 목표 도달 예측")
print(f"{'─' * 80}")

# 다양한 기간의 수익률 계산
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

# 변동성 계산
daily_returns = df_daily['Close'].pct_change().dropna()
volatility_20d = daily_returns.tail(20).std() * np.sqrt(252) * 100
volatility_60d = daily_returns.tail(60).std() * np.sqrt(252) * 100
print(f"\n  [변동성]")
print(f"    20일 연환산 변동성: {volatility_20d:.1f}%")
print(f"    60일 연환산 변동성: {volatility_60d:.1f}%")

# 추세 강도 분석
print(f"\n  [추세 강도]")
# 최근 60일 선형회귀
recent_60 = df_daily['Close'].tail(60)
x = np.arange(len(recent_60))
slope, intercept = np.polyfit(x, recent_60.values, 1)
daily_trend = slope
annual_trend = slope * 252
print(f"    60일 일일 추세: {daily_trend:+,.0f}원/일")
print(f"    60일 연환산 추세: {annual_trend:+,.0f}원/년")
trend_direction = "상승" if slope > 0 else "하락"
print(f"    추세 방향: {trend_direction}")

# 최근 20일 추세
recent_20 = df_daily['Close'].tail(20)
x20 = np.arange(len(recent_20))
slope_20, _ = np.polyfit(x20, recent_20.values, 1)
print(f"    20일 일일 추세: {slope_20:+,.0f}원/일")

# ============================================================
# 10. 목표가 도달 예측 (여러 시나리오)
# ============================================================
print(f"\n{'─' * 80}")
print(f"■ 목표 가격 도달 시기 예측")
print(f"{'─' * 80}")

target_prices = {
    '50만원': 500000,
    '60만원': 600000,
    '70만원': 700000,
}

# 시나리오별 일일 상승률 계산
# 1) 최근 추세 기반 (선형)
# 2) 낙관적 시나리오 (상위 25% 수익률 구간)
# 3) 보수적 시나리오 (평균 수익률)
# 4) 비관적 시나리오

# 과거 강세장 상승률 참고
positive_returns = daily_returns[daily_returns > 0]
avg_daily_return = daily_returns.tail(60).mean()
optimistic_daily = daily_returns.tail(252).quantile(0.75)
conservative_daily = daily_returns.tail(252).mean()

print(f"\n  현재가: {current_price:,.0f}원")
print(f"  최근 60일 평균 일일 수익률: {avg_daily_return*100:.3f}%")
print(f"  최근 1년 평균 일일 수익률: {conservative_daily*100:.3f}%")

for target_name, target_price in target_prices.items():
    if current_price >= target_price:
        print(f"\n  ■ {target_name} ({target_price:,}원): 이미 달성!")
        continue
    
    gap_pct = ((target_price / current_price) - 1) * 100
    print(f"\n  ■ {target_name} ({target_price:,}원) - 현재가 대비 +{gap_pct:.1f}% 필요")
    print(f"  {'.' * 60}")
    
    # 시나리오 1: 최근 60일 추세 연장 (선형)
    if slope > 0:
        days_linear = (target_price - current_price) / slope
        target_date = datetime.now() + timedelta(days=days_linear * 1.4)  # 영업일→달력일 보정
        print(f"    시나리오1 (60일 추세 연장):")
        print(f"      → 약 {days_linear:.0f} 영업일 ({days_linear/21:.1f}개월)")
        print(f"      → 예상 시기: {target_date.strftime('%Y년 %m월')}경")
    else:
        print(f"    시나리오1 (60일 추세 연장):")
        print(f"      → 현재 하락 추세로 선형 예측 불가")
    
    # 시나리오 2: 낙관적 (연 30% 상승 가정)
    optimistic_annual = 0.30
    optimistic_daily_rate = (1 + optimistic_annual) ** (1/252) - 1
    if optimistic_daily_rate > 0:
        days_opt = np.log(target_price / current_price) / np.log(1 + optimistic_daily_rate)
        target_date_opt = datetime.now() + timedelta(days=days_opt * 1.4)
        print(f"    시나리오2 (낙관적, 연 30% 상승):")
        print(f"      → 약 {days_opt:.0f} 영업일 ({days_opt/21:.1f}개월)")
        print(f"      → 예상 시기: {target_date_opt.strftime('%Y년 %m월')}경")
    
    # 시나리오 3: 보수적 (연 15% 상승 가정)
    conservative_annual = 0.15
    conservative_daily_rate = (1 + conservative_annual) ** (1/252) - 1
    if conservative_daily_rate > 0:
        days_con = np.log(target_price / current_price) / np.log(1 + conservative_daily_rate)
        target_date_con = datetime.now() + timedelta(days=days_con * 1.4)
        print(f"    시나리오3 (보수적, 연 15% 상승):")
        print(f"      → 약 {days_con:.0f} 영업일 ({days_con/21:.1f}개월)")
        print(f"      → 예상 시기: {target_date_con.strftime('%Y년 %m월')}경")
    
    # 시나리오 4: 2차전지 업종 호황 (연 50% 가정)
    boom_annual = 0.50
    boom_daily_rate = (1 + boom_annual) ** (1/252) - 1
    days_boom = np.log(target_price / current_price) / np.log(1 + boom_daily_rate)
    target_date_boom = datetime.now() + timedelta(days=days_boom * 1.4)
    print(f"    시나리오4 (2차전지 호황, 연 50% 상승):")
    print(f"      → 약 {days_boom:.0f} 영업일 ({days_boom/21:.1f}개월)")
    print(f"      → 예상 시기: {target_date_boom.strftime('%Y년 %m월')}경")

# ============================================================
# 11. 종합 시그널 분석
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

# 2. 이평선 대비 현재가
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
# 12. 주요 뉴스/이벤트 영향 요인
# ============================================================
print(f"\n{'─' * 80}")
print(f"■ LG에너지솔루션 주가에 영향을 미치는 핵심 요인")
print(f"{'─' * 80}")

print("""
  [긍정적 요인 (상승 동력)]
  1. 글로벌 EV 판매 성장: 전기차 시장 확대에 따른 배터리 수요 증가
  2. 미국 IRA(인플레이션감축법): 미국 현지 생산 시 보조금 혜택
  3. GM, 현대차, 스텔란티스 등 글로벌 OEM과의 장기 공급 계약
  4. 북미/유럽 기가팩토리 증설: 생산능력 대폭 확대
  5. ESS(에너지저장장치) 시장 성장: 신재생에너지 확대에 따른 수혜
  6. 차세대 배터리 기술 (전고체, 46시리즈 등) R&D 진척
  7. 원통형 배터리 글로벌 점유율 1위 지위
  
  [부정적 요인 (하락 리스크)]
  1. 글로벌 EV 수요 둔화 우려: 주요 시장 보조금 축소
  2. 중국 CATL, BYD 등과의 가격 경쟁 심화
  3. 리튬/니켈 등 원자재 가격 변동성
  4. 대규모 설비투자에 따른 감가상각비 부담
  5. 미국/유럽 공장 건설 지연 리스크
  6. LFP 배터리 확대에 따른 삼원계 수요 불확실성
  7. 환율 변동 리스크 (원/달러)
  8. 높은 PER 대비 실적 기대치 부담
  
  [주요 모니터링 이벤트]
  - 분기별 실적 발표 (매출, 영업이익률)
  - 글로벌 EV 월간 판매 데이터
  - 미국 IRA 관련 정책 변화
  - 리튬/니켈 가격 동향
  - 신규 수주/공급 계약 발표
  - 기가팩토리 건설 진척도
  - 중국 배터리 업체 동향
""")

# ============================================================
# 13. 최종 종합 의견
# ============================================================
print(f"{'═' * 80}")
print(f"■ 최종 종합 분석 의견")
print(f"{'═' * 80}")

print(f"""
  현재가: {current_price:,.0f}원

  [단기 전망 (1~3개월)]
  - 기술적 지표 종합 신호: {verdict}
  - RSI {d['RSI']:.0f}, MACD {'골든' if d['MACD'] > d['Signal'] else '데드'}크로스 상태
  - 20일 추세: 일일 {slope_20:+,.0f}원
  - 변동성(20일): 연환산 {volatility_20d:.1f}%
  
  [중기 전망 (3~12개월)]
  - 60일 추세: 일일 {slope:+,.0f}원 ({trend_direction} 추세)
  - 주봉 MACD: {'매수' if w.get('MACD', 0) > w.get('Signal', 0) else '매도'} 신호
  - 52주 최고가({high_52w:,.0f}원) 대비 {((current_price/high_52w)-1)*100:.1f}%
  
  [목표 가격 도달 예상 (시나리오 중간값)]
  - 50만원: EV 시장 회복 + 실적 개선 시 {'' if current_price >= 500000 else '도달 가능'}
  - 60만원: 업황 호전 + 신규 수주 모멘텀 필요
  - 70만원: 2차전지 슈퍼사이클 재진입 시 가능
  
  ⚠️  주의사항: 본 분석은 과거 데이터 기반의 기술적 분석이며,
  미래 주가를 보장하지 않습니다. 투자 판단은 본인의 책임하에
  이루어져야 합니다.
""")

print("=" * 80)
print("분석 완료")
print("=" * 80)
