import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


class BankStatementAnalyzer:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    def get_summary_stats(self):
        income = self.df[self.df['amount'] > 0]['amount'].sum()
        expenses = self.df[self.df['amount'] < 0]['amount'].sum()
        return {
            'total_income': income,
            'total_expenses': abs(expenses),
            'net_savings': income + expenses,
            'transaction_count': len(self.df),
            'avg_transaction': self.df['amount'].mean(),
            'max_credit': self.df[self.df['amount'] > 0]['amount'].max() if income > 0 else 0,
            'max_debit': self.df[self.df['amount'] < 0]['amount'].min() if expenses < 0 else 0,
        }

    def get_monthly_summary(self):
        df = self.df.copy()
        df['month_period'] = df['date'].dt.to_period('M')
        df['month_str'] = df['date'].dt.strftime('%b %Y')

        monthly = df.groupby(['month_period', 'month_str']).apply(
            lambda x: pd.Series({
                'income': x[x['amount'] > 0]['amount'].sum(),
                'expenses': x[x['amount'] < 0]['amount'].abs().sum(),
                'net': x['amount'].sum(),
                'count': len(x)
            })
        ).reset_index()
        monthly = monthly.sort_values('month_period')
        return monthly

    def generate_insights(self):
        stats = self.get_summary_stats()
        insights = []
        monthly = self.get_monthly_summary()

        # Savings rate
        if stats['total_income'] > 0:
            savings_rate = (stats['net_savings'] / stats['total_income']) * 100
            if savings_rate > 20:
                insights.append(f"🎉 Excellent savings rate of {savings_rate:.1f}%! You're above the 20% benchmark.")
            elif savings_rate > 10:
                insights.append(f"👍 Good savings rate of {savings_rate:.1f}%. Consider pushing toward 20%.")
            elif savings_rate > 0:
                insights.append(f"⚠️ Low savings rate of {savings_rate:.1f}%. Try to cut discretionary spending.")
            else:
                insights.append(f"🚨 Negative savings rate! Expenses exceed income by {abs(savings_rate):.1f}%.")

        # Top spending category
        if 'category' in self.df.columns:
            top_cat = self.df[self.df['amount'] < 0].groupby('category')['amount'].sum().abs().idxmax()
            top_amt = self.df[self.df['amount'] < 0].groupby('category')['amount'].sum().abs().max()
            insights.append(f"📊 Highest spending category: **{top_cat}** ({top_amt:,.0f})")

        # Day of week pattern
        dow_spend = self.df[self.df['amount'] < 0].groupby('day_of_week')['amount'].sum().abs()
        if not dow_spend.empty:
            peak_day = dow_spend.idxmax()
            days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            insights.append(f"📅 You spend the most on **{days[peak_day]}s**.")

        # Monthly trend
        if len(monthly) >= 2:
            last_two = monthly.tail(2)
            if len(last_two) == 2:
                prev_exp = last_two.iloc[0]['expenses']
                curr_exp = last_two.iloc[1]['expenses']
                if prev_exp > 0:
                    change = ((curr_exp - prev_exp) / prev_exp) * 100
                    direction = "increased" if change > 0 else "decreased"
                    insights.append(f"📈 Your spending {direction} by {abs(change):.1f}% compared to last month.")

        # Transaction frequency
        avg_per_day = len(self.df) / max((self.df['date'].max() - self.df['date'].min()).days, 1)
        insights.append(f"🔄 You average **{avg_per_day:.1f} transactions per day**.")

        # Weekend vs weekday
        weekend_spend = self.df[self.df['day_of_week'].isin([5, 6]) & (self.df['amount'] < 0)]['amount'].abs().mean()
        weekday_spend = self.df[~self.df['day_of_week'].isin([5, 6]) & (self.df['amount'] < 0)]['amount'].abs().mean()
        if not np.isnan(weekend_spend) and not np.isnan(weekday_spend) and weekday_spend > 0:
            ratio = weekend_spend / weekday_spend
            if ratio > 1.2:
                insights.append(f"🛍️ Weekend spending is {ratio:.1f}x higher than weekdays.")
            else:
                insights.append(f"✅ Weekend and weekday spending are relatively balanced ({ratio:.1f}x ratio).")

        return insights[:8]

    def get_spending_clusters(self):
        """K-Means clustering on spending behavior."""
        try:
            expense_df = self.df[self.df['amount'] < 0].copy()
            if len(expense_df) < 10:
                return None

            expense_df['amount_abs'] = expense_df['amount'].abs()
            features = expense_df[['day_of_week', 'amount_abs', 'month']].dropna()

            if len(features) < 5:
                return None

            scaler = StandardScaler()
            scaled = scaler.fit_transform(features)

            n_clusters = min(4, len(features) // 3)
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            expense_df.loc[features.index, 'cluster'] = kmeans.fit_predict(scaled).astype(str)
            return expense_df[['day_of_week', 'amount_abs', 'cluster', 'date']].dropna()
        except Exception:
            return None

    def get_ml_patterns(self, df):
        """Return key ML-discovered patterns as metrics."""
        patterns = []

        # Weekend vs weekday
        weekend = df[df['day_of_week'].isin([5, 6]) & (df['amount'] < 0)]['amount'].abs()
        weekday = df[~df['day_of_week'].isin([5, 6]) & (df['amount'] < 0)]['amount'].abs()
        we_avg = weekend.mean() if not weekend.empty else 0
        wd_avg = weekday.mean() if not weekday.empty else 0
        patterns.append(("Weekend Avg Spend", f"{we_avg:,.0f}",
                          f"{((we_avg-wd_avg)/wd_avg*100):+.1f}% vs weekday" if wd_avg > 0 else "N/A"))

        # Largest expense month
        if 'month' in df.columns:
            monthly_exp = df[df['amount'] < 0].groupby('month')['amount'].sum().abs()
            if not monthly_exp.empty:
                peak_month = monthly_exp.idxmax()
                months = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
                patterns.append(("Peak Spending Month", months[int(peak_month)-1],
                                  f"{monthly_exp[peak_month]:,.0f} total"))

        # Anomaly impact
        if 'is_anomaly' in df.columns:
            anomaly_sum = df[df['is_anomaly'] == 1]['amount'].abs().sum()
            patterns.append(("Anomalous Transaction Total", f"{anomaly_sum:,.0f}",
                              f"{df['is_anomaly'].sum()} flagged"))

        return patterns
