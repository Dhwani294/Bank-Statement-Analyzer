import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

from utils.parser import parse_bank_statement
from utils.analyzer import BankStatementAnalyzer
from utils.ml_model import TransactionClassifier, AnomalyDetector, SpendingForecaster

st.set_page_config(
    page_title="Bank Statement Analyzer",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        border-left: 4px solid #667eea;
    }
    .insight-box {
        background: #f0f4ff;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
        border-left: 4px solid #764ba2;
    }
    .alert-box {
        background: #fff3f3;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
        border-left: 4px solid #ff4b4b;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 16px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-header">🏦 AI Bank Statement Analyzer</p>', unsafe_allow_html=True)
st.markdown("##### Upload your bank statement for instant AI-powered financial insights")

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/color/96/bank.png", width=80)
    st.markdown("## ⚙️ Settings")
    
    currency = st.selectbox("Currency", ["INR ₹", "USD $", "EUR €", "GBP £"])
    currency_symbol = currency.split(" ")[1]
    
    st.markdown("---")
    st.markdown("### 📂 Upload Statement")
    uploaded_file = st.file_uploader(
        "Upload CSV or Excel file",
        type=["csv", "xlsx", "xls"],
        help="Upload your bank statement in CSV or Excel format"
    )
    
    st.markdown("---")
    use_sample = st.checkbox("Use sample data", value=not bool(uploaded_file))
    
    st.markdown("---")
    st.markdown("### 🤖 ML Settings")
    anomaly_threshold = st.slider("Anomaly Sensitivity", 0.1, 1.0, 0.5, 
                                   help="Higher = more anomalies detected")
    forecast_days = st.slider("Forecast Days", 7, 90, 30)
    
    st.markdown("---")
    st.markdown("**💡 Supported formats:**")
    st.markdown("- Standard CSV bank exports")
    st.markdown("- Excel (.xlsx/.xls)")
    st.markdown("- Columns: Date, Description, Amount, Balance")

# Load data
@st.cache_data
def load_sample_data():
    from utils.sample_generator import generate_sample_data
    return generate_sample_data()

@st.cache_data
def load_uploaded_data(file):
    return parse_bank_statement(file)

if uploaded_file and not use_sample:
    with st.spinner("Parsing your bank statement..."):
        df, error = load_uploaded_data(uploaded_file)
        if error:
            st.error(f"❌ Error parsing file: {error}")
            st.info("💡 Tip: Ensure your file has columns like Date, Description/Narration, Amount/Debit/Credit, Balance")
            df = load_sample_data()
            st.warning("Showing sample data instead.")
elif use_sample or not uploaded_file:
    df = load_sample_data()
    st.info("📊 Using sample data. Upload your own statement using the sidebar.")
else:
    df = load_sample_data()

if df is not None and not df.empty:
    # Initialize analyzer and ML models
    analyzer = BankStatementAnalyzer(df)
    classifier = TransactionClassifier()
    anomaly_detector = AnomalyDetector(contamination=1 - anomaly_threshold)
    forecaster = SpendingForecaster()

    # Train models
    with st.spinner("🤖 Training AI models..."):
        df = classifier.fit_predict(df)
        df = anomaly_detector.fit_predict(df)
        forecast_df = forecaster.fit_predict(df, days=forecast_days)

    # Summary metrics
    st.markdown("## 📊 Financial Summary")
    stats = analyzer.get_summary_stats()

    col1, col2, col3, col4, col5 = st.columns(5)
    metrics = [
        ("💰 Total Income", f"{currency_symbol}{stats['total_income']:,.0f}", "green"),
        ("💸 Total Expenses", f"{currency_symbol}{stats['total_expenses']:,.0f}", "red"),
        ("📈 Net Savings", f"{currency_symbol}{stats['net_savings']:,.0f}", 
         "green" if stats['net_savings'] > 0 else "red"),
        ("📅 Transactions", str(stats['transaction_count']), "blue"),
        ("⚠️ Anomalies", str(df['is_anomaly'].sum()), "orange"),
    ]

    for col, (label, value, color) in zip([col1, col2, col3, col4, col5], metrics):
        with col:
            st.metric(label=label, value=value)

    st.markdown("---")

    # Tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📈 Overview", "🏷️ Categories", "🤖 ML Insights",
        "⚠️ Anomalies", "🔮 Forecast", "📋 Transactions"
    ])

    with tab1:
        st.markdown("### 💹 Income vs Expenses Over Time")
        monthly = analyzer.get_monthly_summary()
        
        fig = make_subplots(rows=2, cols=2,
                            subplot_titles=('Monthly Income vs Expenses', 'Daily Balance Trend',
                                            'Cumulative Savings', 'Transaction Volume'),
                            vertical_spacing=0.15)

        # Monthly income vs expenses
        fig.add_trace(go.Bar(name='Income', x=monthly['month_str'], y=monthly['income'],
                             marker_color='#00cc96'), row=1, col=1)
        fig.add_trace(go.Bar(name='Expenses', x=monthly['month_str'], y=monthly['expenses'],
                             marker_color='#ef553b'), row=1, col=1)

        # Daily balance
        daily_balance = df.groupby('date')['balance'].last().reset_index()
        fig.add_trace(go.Scatter(x=daily_balance['date'], y=daily_balance['balance'],
                                 mode='lines+markers', name='Balance',
                                 line=dict(color='#636efa', width=2)), row=1, col=2)

        # Cumulative savings
        df_sorted = df.sort_values('date')
        df_sorted['cumulative_savings'] = df_sorted.apply(
            lambda x: x['amount'] if x['amount'] > 0 else 0, axis=1).cumsum() - \
            df_sorted.apply(lambda x: abs(x['amount']) if x['amount'] < 0 else 0, axis=1).cumsum()
        fig.add_trace(go.Scatter(x=df_sorted['date'], y=df_sorted['cumulative_savings'],
                                 mode='lines', name='Net Savings',
                                 fill='tozeroy', line=dict(color='#00cc96')), row=2, col=1)

        # Transaction volume
        daily_vol = df.groupby('date').size().reset_index(name='count')
        fig.add_trace(go.Bar(x=daily_vol['date'], y=daily_vol['count'],
                             name='Transactions', marker_color='#ab63fa'), row=2, col=2)

        fig.update_layout(height=600, showlegend=False, 
                          paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)

        # Key insights
        st.markdown("### 💡 AI-Generated Insights")
        insights = analyzer.generate_insights()
        cols = st.columns(2)
        for i, insight in enumerate(insights):
            with cols[i % 2]:
                st.markdown(f'<div class="insight-box">💡 {insight}</div>', unsafe_allow_html=True)

    with tab2:
        st.markdown("### 🏷️ Spending by Category")
        cat_data = df[df['amount'] < 0].groupby('category')['amount'].sum().abs().reset_index()
        cat_data.columns = ['Category', 'Amount']
        cat_data = cat_data.sort_values('Amount', ascending=False)

        col1, col2 = st.columns([1, 1])
        with col1:
            fig_pie = px.pie(cat_data, values='Amount', names='Category',
                             title='Expense Distribution',
                             color_discrete_sequence=px.colors.qualitative.Set3,
                             hole=0.4)
            fig_pie.update_layout(paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_pie, use_container_width=True)

        with col2:
            fig_bar = px.bar(cat_data, x='Amount', y='Category',
                             orientation='h', title='Expenses by Category',
                             color='Amount',
                             color_continuous_scale='Reds')
            fig_bar.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_bar, use_container_width=True)

        # Monthly category heatmap
        st.markdown("### 🔥 Category Spending Heatmap (Monthly)")
        pivot = df[df['amount'] < 0].copy()
        pivot['month'] = pivot['date'].dt.strftime('%b %Y')
        pivot['amount_abs'] = pivot['amount'].abs()
        heatmap_data = pivot.pivot_table(values='amount_abs', index='category',
                                          columns='month', aggfunc='sum', fill_value=0)
        
        fig_heat = px.imshow(heatmap_data, 
                              color_continuous_scale='Reds',
                              title='Monthly Spending Heatmap by Category',
                              aspect='auto')
        fig_heat.update_layout(paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_heat, use_container_width=True)

    with tab3:
        st.markdown("### 🤖 Machine Learning Insights")
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### 🧠 Transaction Classification")
            st.markdown("*NLP-based auto-categorization of transactions*")
            class_acc = classifier.get_accuracy()
            st.metric("Classification Confidence", f"{class_acc:.1%}")
            
            # Category confidence chart
            conf_df = classifier.get_confidence_df(df)
            if conf_df is not None:
                fig_conf = px.histogram(conf_df, x='confidence', color='category',
                                        title='Classification Confidence Distribution',
                                        nbins=20)
                fig_conf.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig_conf, use_container_width=True)

        with col2:
            st.markdown("#### 📊 Spending Pattern Clusters")
            st.markdown("*K-Means clustering of spending behavior*")
            cluster_df = analyzer.get_spending_clusters()
            if cluster_df is not None:
                fig_cluster = px.scatter(cluster_df, x='day_of_week', y='amount_abs',
                                         color='cluster', size='amount_abs',
                                         title='Spending Clusters by Day & Amount',
                                         labels={'day_of_week': 'Day of Week', 
                                                 'amount_abs': 'Amount'},
                                         color_discrete_sequence=px.colors.qualitative.Set1)
                fig_cluster.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig_cluster, use_container_width=True)

        # Feature importance
        st.markdown("#### 🎯 Key Spending Patterns Discovered")
        patterns = analyzer.get_ml_patterns(df)
        cols = st.columns(3)
        for i, (title, value, delta) in enumerate(patterns):
            with cols[i % 3]:
                st.metric(title, value, delta)

    with tab4:
        st.markdown("### ⚠️ Anomaly Detection")
        st.markdown("*Isolation Forest ML model to detect unusual transactions*")

        anomalies = df[df['is_anomaly'] == 1].copy()
        normal = df[df['is_anomaly'] == 0].copy()

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Anomalies", len(anomalies))
        with col2:
            st.metric("Anomaly Rate", f"{len(anomalies)/len(df)*100:.1f}%")
        with col3:
            if len(anomalies) > 0:
                st.metric("Largest Anomaly", f"{currency_symbol}{anomalies['amount'].abs().max():,.0f}")

        # Anomaly scatter plot
        fig_anom = go.Figure()
        fig_anom.add_trace(go.Scatter(
            x=normal['date'], y=normal['amount'],
            mode='markers', name='Normal',
            marker=dict(color='#636efa', size=5, opacity=0.6)
        ))
        if len(anomalies) > 0:
            fig_anom.add_trace(go.Scatter(
                x=anomalies['date'], y=anomalies['amount'],
                mode='markers', name='Anomaly ⚠️',
                marker=dict(color='red', size=12, symbol='x',
                            line=dict(width=2, color='darkred'))
            ))
        fig_anom.update_layout(title='Transaction Anomalies Over Time',
                                paper_bgcolor='rgba(0,0,0,0)', 
                                plot_bgcolor='rgba(0,0,0,0)',
                                height=400)
        st.plotly_chart(fig_anom, use_container_width=True)

        if len(anomalies) > 0:
            st.markdown("#### 🚨 Flagged Transactions")
            display_cols = ['date', 'description', 'amount', 'category', 'balance']
            display_cols = [c for c in display_cols if c in anomalies.columns]
            
            styled_df = anomalies[display_cols].copy()
            styled_df['date'] = styled_df['date'].dt.strftime('%Y-%m-%d')
            styled_df['amount'] = styled_df['amount'].apply(
                lambda x: f"{currency_symbol}{x:,.2f}")
            styled_df['balance'] = styled_df['balance'].apply(
                lambda x: f"{currency_symbol}{x:,.2f}" if pd.notna(x) else "N/A")
            
            st.dataframe(styled_df, use_container_width=True,
                         column_config={"amount": st.column_config.TextColumn("Amount")})
        else:
            st.success("✅ No anomalies detected in your transactions!")

    with tab5:
        st.markdown("### 🔮 AI Spending Forecast")
        st.markdown(f"*Linear Regression model predicting next {forecast_days} days*")

        if forecast_df is not None and not forecast_df.empty:
            # Historical + forecast plot
            historical_daily = df[df['amount'] < 0].groupby('date')['amount'].sum().abs().reset_index()
            historical_daily.columns = ['date', 'spending']

            fig_forecast = go.Figure()
            fig_forecast.add_trace(go.Scatter(
                x=historical_daily['date'], y=historical_daily['spending'],
                mode='lines', name='Historical Spending',
                line=dict(color='#636efa', width=2)
            ))
            fig_forecast.add_trace(go.Scatter(
                x=forecast_df['date'], y=forecast_df['predicted_spending'],
                mode='lines', name='Forecasted Spending',
                line=dict(color='#ef553b', width=2, dash='dash')
            ))
            if 'upper_bound' in forecast_df.columns:
                fig_forecast.add_trace(go.Scatter(
                    x=pd.concat([forecast_df['date'], forecast_df['date'][::-1]]),
                    y=pd.concat([forecast_df['upper_bound'], forecast_df['lower_bound'][::-1]]),
                    fill='toself', fillcolor='rgba(239,85,59,0.1)',
                    line=dict(color='rgba(255,255,255,0)'),
                    name='Confidence Interval'
                ))
            fig_forecast.update_layout(
                title=f'Spending Forecast - Next {forecast_days} Days',
                xaxis_title='Date', yaxis_title='Daily Spending',
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                height=450
            )
            st.plotly_chart(fig_forecast, use_container_width=True)

            col1, col2, col3 = st.columns(3)
            total_forecast = forecast_df['predicted_spending'].sum()
            avg_daily = forecast_df['predicted_spending'].mean()
            current_avg = historical_daily['spending'].mean() if not historical_daily.empty else 0
            
            with col1:
                st.metric(f"Forecasted {forecast_days}-Day Total",
                          f"{currency_symbol}{total_forecast:,.0f}")
            with col2:
                st.metric("Predicted Daily Average",
                          f"{currency_symbol}{avg_daily:,.0f}")
            with col3:
                change = ((avg_daily - current_avg) / current_avg * 100) if current_avg > 0 else 0
                st.metric("vs Current Average",
                          f"{currency_symbol}{current_avg:,.0f}",
                          f"{change:+.1f}%")

            # Savings recommendation
            monthly_forecast = total_forecast * (30 / forecast_days)
            monthly_income = stats['total_income'] / max(df['date'].dt.to_period('M').nunique(), 1)
            recommended_savings = max(0, monthly_income - monthly_forecast)
            
            st.markdown("#### 💰 AI Savings Recommendation")
            st.info(f"""
            Based on your forecast:
            - **Estimated Monthly Expenses:** {currency_symbol}{monthly_forecast:,.0f}
            - **Average Monthly Income:** {currency_symbol}{monthly_income:,.0f}
            - **Recommended Monthly Savings:** {currency_symbol}{recommended_savings:,.0f}
            - **Savings Rate:** {recommended_savings/monthly_income*100:.1f}% of income
            """)

    with tab6:
        st.markdown("### 📋 All Transactions")
        
        # Filters
        col1, col2, col3 = st.columns(3)
        with col1:
            category_filter = st.multiselect("Filter by Category",
                                              options=df['category'].unique(),
                                              default=list(df['category'].unique()))
        with col2:
            min_amount = st.number_input("Min Amount", value=float(df['amount'].min()))
        with col3:
            max_amount = st.number_input("Max Amount", value=float(df['amount'].max()))

        filtered_df = df[
            (df['category'].isin(category_filter)) &
            (df['amount'] >= min_amount) &
            (df['amount'] <= max_amount)
        ].copy()

        filtered_df['date'] = filtered_df['date'].dt.strftime('%Y-%m-%d')
        filtered_df['amount'] = filtered_df['amount'].apply(lambda x: f"{currency_symbol}{x:,.2f}")
        filtered_df['balance'] = filtered_df['balance'].apply(
            lambda x: f"{currency_symbol}{x:,.2f}" if pd.notna(x) else "N/A")
        filtered_df['anomaly'] = filtered_df['is_anomaly'].apply(lambda x: "⚠️ Yes" if x else "✅ No")

        display_cols = ['date', 'description', 'amount', 'balance', 'category', 'anomaly']
        display_cols = [c for c in display_cols if c in filtered_df.columns]

        st.dataframe(filtered_df[display_cols], use_container_width=True, height=500)
        st.caption(f"Showing {len(filtered_df)} of {len(df)} transactions")

        # Download button
        csv = df.to_csv(index=False)
        st.download_button(
            label="⬇️ Download Analyzed Data (CSV)",
            data=csv,
            file_name="analyzed_bank_statement.csv",
            mime="text/csv"
        )

else:
    st.error("No data available. Please upload a bank statement or use sample data.")

# Footer
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:gray;'>🏦 AI Bank Statement Analyzer | "
    "Built with Streamlit, scikit-learn & Plotly</p>",
    unsafe_allow_html=True
)
