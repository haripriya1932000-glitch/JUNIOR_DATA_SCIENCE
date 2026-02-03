# JUNIOR_DATA_SCIENCE
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
trades = pd.read_csv("historical_trader_data.csv")
sentiment = pd.read_csv("fear_greed_index.csv")
trades['Date'] = pd.to_datetime(trades['Timestamp'], unit='ms').dt.date
sentiment['Date'] = pd.to_datetime(sentiment['date']).dt.date
df = pd.merge(trades, sentiment[['Date','classification','value']],
              on='Date', how='left')

df = df.dropna(subset=['classification'])
df['is_win'] = df['Closed Pn'] > 0
df['side_flag'] = df['Side'].map({'BUY':1,'SELL':-1})
sentiment_summary = df.groupby('classification').agg(
    total_pnl=('Closed Pn','sum'),
    avg_pnl=('Closed Pn','mean'),
    win_rate=('is_win','mean'),
    avg_leverage=('Execution Size USD','mean'),
    trades=('Closed Pn','count')
).reset_index()

sentiment_summary
plt.figure()
sns.barplot(data=sentiment_summary, x='classification', y='avg_pnl')
plt.xticks(rotation=45)
plt.title("Average PnL by Market Sentiment")
plt.show()
plt.figure()
sns.barplot(data=sentiment_summary, x='classification', y='avg_pnl')
plt.xticks(rotation=45)
plt.title("Average PnL by Market Sentiment")
plt.show()
plt.figure()
sns.barplot(data=sentiment_summary, x='classification', y='trades')
plt.xticks(rotation=45)
plt.title("Trade Count by Market Sentiment")
plt.show()
trader_size = df.groupby('Account')['Execution Size USD'].mean().reset_index()
threshold = trader_size['Execution Size USD'].quantile(0.75)

df = df.merge(trader_size, on='Account', suffixes=('','_avg'))

df['trader_type'] = np.where(
    df['Execution Size USD_avg'] >= threshold,
    'Whale','Retail'
)
segment_summary = df.groupby(
    ['trader_type','classification']
).agg(
    avg_pnl=('Closed Pn','mean'),
    trade_count=('Closed Pn','count')
).reset_index()

segment_summary
Insights to submit:

Traders take higher risk and trade more frequently during Greed phases

Extreme Greed shows unstable PnL indicating overconfidence

Retail traders underperform during emotional sentiment phases

Some traders profit during Fear, indicating contrarian behavior

Risk control is essential when sentiment is extreme
