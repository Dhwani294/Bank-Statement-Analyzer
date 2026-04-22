import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random


def generate_sample_data(months: int = 6, seed: int = 42) -> pd.DataFrame:
    """Generate realistic sample bank statement data."""
    np.random.seed(seed)
    random.seed(seed)

    end_date = datetime.today()
    start_date = end_date - timedelta(days=months * 30)

    transactions = []
    balance = 85000.0
    current_date = start_date

    # Salary credit on 1st of every month
    d = start_date.replace(day=1)
    while d <= end_date:
        salary = np.random.normal(65000, 3000)
        balance += salary
        transactions.append({
            'date': d,
            'description': f'SALARY CREDIT - EMPLOYER INC {d.strftime("%b %Y")}',
            'amount': round(salary, 2),
            'balance': round(balance, 2)
        })
        # Move to next month
        if d.month == 12:
            d = d.replace(year=d.year + 1, month=1)
        else:
            d = d.replace(month=d.month + 1)

    # Daily transactions
    transaction_templates = [
        # Food
        ('Swiggy Order', -np.random.uniform(150, 600), 0.4),
        ('Zomato Food Delivery', -np.random.uniform(200, 800), 0.35),
        ('Restaurant Payment UPI', -np.random.uniform(300, 2000), 0.2),
        ('Coffee Shop', -np.random.uniform(100, 400), 0.3),
        # Shopping
        ('Amazon Pay', -np.random.uniform(500, 5000), 0.25),
        ('Flipkart Purchase', -np.random.uniform(300, 8000), 0.2),
        ('Myntra Fashion', -np.random.uniform(800, 3000), 0.1),
        # Transport
        ('Uber Cab Service', -np.random.uniform(80, 400), 0.3),
        ('Ola Ride', -np.random.uniform(60, 350), 0.25),
        ('Petrol Pump', -np.random.uniform(500, 2500), 0.15),
        ('Metro Card Recharge', -np.random.uniform(200, 500), 0.2),
        ('IRCTC Train Booking', -np.random.uniform(500, 3000), 0.05),
        # Bills
        ('Electricity Bill Payment', -np.random.uniform(800, 2500), 0.08),
        ('Jio Recharge', -np.random.uniform(199, 999), 0.12),
        ('Airtel Broadband', -np.random.uniform(700, 1500), 0.08),
        ('Netflix Subscription', -799, 0.05),
        ('Amazon Prime', -1499, 0.03),
        # Healthcare
        ('Apollo Pharmacy', -np.random.uniform(200, 1500), 0.1),
        ('Doctor Consultation', -np.random.uniform(300, 1000), 0.05),
        # Entertainment
        ('BookMyShow Movies', -np.random.uniform(200, 600), 0.15),
        ('Spotify Premium', -119, 0.05),
        # ATM
        ('ATM Cash Withdrawal', -np.random.uniform(2000, 10000), 0.1),
        # Transfer
        ('UPI Transfer PhonePe', -np.random.uniform(500, 5000), 0.2),
        ('NEFT Transfer', -np.random.uniform(2000, 20000), 0.05),
        # Income
        ('Freelance Payment Received', np.random.uniform(5000, 20000), 0.05),
        ('Interest Credit', np.random.uniform(100, 500), 0.05),
        ('Cashback Credit', np.random.uniform(50, 500), 0.1),
    ]

    current_date = start_date
    while current_date <= end_date:
        # Number of transactions per day (1-5)
        n_txns = np.random.poisson(2.5)
        n_txns = max(0, min(n_txns, 6))
        
        # More spending on weekends
        is_weekend = current_date.weekday() in [5, 6]
        if is_weekend:
            n_txns = max(n_txns, 2)

        selected = []
        for _ in range(n_txns):
            # Pick a random transaction type weighted by probability
            weights = [t[2] for t in transaction_templates]
            total_weight = sum(weights)
            norm_weights = [w/total_weight for w in weights]
            template = random.choices(transaction_templates, weights=norm_weights, k=1)[0]
            
            desc_base, amount_base, _ = template
            # Add some noise to amounts
            if isinstance(amount_base, float) or isinstance(amount_base, int):
                amount = amount_base * np.random.uniform(0.8, 1.2)
            else:
                amount = float(amount_base)
            
            amount = round(amount, 2)
            balance += amount

            # Ensure balance doesn't go very negative
            if balance < 1000:
                balance = 1000 + np.random.uniform(0, 5000)

            hour = random.randint(8, 22)
            minute = random.randint(0, 59)
            txn_date = current_date.replace(hour=hour, minute=minute)

            selected.append({
                'date': txn_date,
                'description': desc_base,
                'amount': amount,
                'balance': round(balance, 2)
            })

        transactions.extend(selected)
        current_date += timedelta(days=1)

    # Add a few anomalies
    anomaly_dates = random.sample(
        [start_date + timedelta(days=i) for i in range((end_date - start_date).days)],
        min(8, (end_date - start_date).days)
    )
    for ad in anomaly_dates:
        anomaly_amount = -np.random.uniform(15000, 50000)
        balance += anomaly_amount
        transactions.append({
            'date': ad,
            'description': f'Large Transfer NEFT/UPI - {random.randint(1000,9999)}',
            'amount': round(anomaly_amount, 2),
            'balance': round(max(balance, 1000), 2)
        })

    df = pd.DataFrame(transactions)
    df = df.sort_values('date').reset_index(drop=True)
    df['date'] = pd.to_datetime(df['date'])
    df['day_of_week'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month
    df['year'] = df['date'].dt.year
    df['week'] = df['date'].dt.isocalendar().week.astype(int)

    return df
