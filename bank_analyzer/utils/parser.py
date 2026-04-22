import pandas as pd
import numpy as np
import io
from datetime import datetime


COLUMN_MAPPINGS = {
    'date': ['date', 'transaction date', 'txn date', 'value date', 'posting date', 'trans date'],
    'description': ['description', 'narration', 'particulars', 'details', 'remarks',
                    'transaction details', 'beneficiary', 'merchant', 'memo'],
    'amount': ['amount', 'transaction amount', 'txn amount'],
    'debit': ['debit', 'dr', 'withdrawal', 'withdrawals', 'debit amount'],
    'credit': ['credit', 'cr', 'deposit', 'deposits', 'credit amount'],
    'balance': ['balance', 'closing balance', 'available balance', 'running balance'],
}


def parse_bank_statement(file):
    """Parse uploaded bank statement file into a standardized DataFrame."""
    try:
        filename = file.name.lower()
        
        if filename.endswith('.csv'):
            # Try different encodings
            for encoding in ['utf-8', 'latin1', 'cp1252']:
                try:
                    file.seek(0)
                    df = pd.read_csv(file, encoding=encoding)
                    break
                except Exception:
                    continue
        elif filename.endswith(('.xlsx', '.xls')):
            file.seek(0)
            df = pd.read_excel(file)
        else:
            return None, "Unsupported file format"

        df = standardize_columns(df)
        df = clean_dataframe(df)
        
        if df is None or df.empty:
            return None, "Could not parse the statement. Check column names."
        
        return df, None

    except Exception as e:
        return None, str(e)


def standardize_columns(df):
    """Map file columns to standard column names."""
    df.columns = df.columns.str.strip().str.lower()
    rename_map = {}
    
    for std_col, aliases in COLUMN_MAPPINGS.items():
        for alias in aliases:
            if alias in df.columns and std_col not in rename_map.values():
                rename_map[alias] = std_col
                break

    df = df.rename(columns=rename_map)

    # Combine debit/credit into amount if separate
    if 'amount' not in df.columns:
        if 'debit' in df.columns and 'credit' in df.columns:
            df['debit'] = pd.to_numeric(df['debit'].astype(str).str.replace(',', '').str.strip(), errors='coerce').fillna(0)
            df['credit'] = pd.to_numeric(df['credit'].astype(str).str.replace(',', '').str.strip(), errors='coerce').fillna(0)
            df['amount'] = df['credit'] - df['debit']
        elif 'debit' in df.columns:
            df['amount'] = -pd.to_numeric(df['debit'].astype(str).str.replace(',', ''), errors='coerce').fillna(0)
        elif 'credit' in df.columns:
            df['amount'] = pd.to_numeric(df['credit'].astype(str).str.replace(',', ''), errors='coerce').fillna(0)

    return df


def clean_dataframe(df):
    """Clean and validate the DataFrame."""
    required = ['date', 'description', 'amount']
    if not all(col in df.columns for col in required):
        return None

    # Clean date
    df['date'] = pd.to_datetime(df['date'], infer_datetime_format=True, errors='coerce')
    df = df.dropna(subset=['date'])

    # Clean amount
    if df['amount'].dtype == object:
        df['amount'] = df['amount'].astype(str).str.replace(',', '').str.replace('(', '-').str.replace(')', '')
        df['amount'] = pd.to_numeric(df['amount'], errors='coerce')
    df = df.dropna(subset=['amount'])
    df['amount'] = df['amount'].astype(float)

    # Clean balance
    if 'balance' in df.columns:
        if df['balance'].dtype == object:
            df['balance'] = df['balance'].astype(str).str.replace(',', '')
            df['balance'] = pd.to_numeric(df['balance'], errors='coerce')
    else:
        df['balance'] = df['amount'].cumsum()

    # Clean description
    df['description'] = df['description'].fillna('Unknown').astype(str).str.strip()

    # Drop empty rows
    df = df.dropna(how='all')
    df = df.sort_values('date').reset_index(drop=True)

    # Add helper columns
    df['day_of_week'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month
    df['year'] = df['date'].dt.year
    df['week'] = df['date'].dt.isocalendar().week.astype(int)

    return df
