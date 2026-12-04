"""Clean raw transactions and build (X, y) for churn prediction."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "raw" / "online_retail.csv"

CUTOFF = "2011-09-10"
HORIZON_DAYS = 90

FEATURES = [
    "Recency",
    "Count_Invoice",
    "Sum_TotalPrice",
    "Count_Stock",
    "Mean_TotalPriceSumPerInvoice",
]

#Clean data set
def load_clean(path: Path = DATA_PATH) -> pd.DataFrame:
    """Đọc CSV + làm sạch (xem docs mục 3). Trả về df có thêm cột TotalPrice."""
    data = pd.read_csv(path, parse_dates=['InvoiceDate'])
    data = data.dropna(subset=['CustomerID'])
    data = data[data["Country"] =="United Kingdom"]
    data = data[data['UnitPrice'] > 0].copy()
    data['TotalPrice'] = data['Quantity'] * data['UnitPrice']
    return data


def build_dataset(df: pd.DataFrame, cutoff: str = CUTOFF, horizon_days: int = HORIZON_DAYS):
    """Trả về (X, y). X: 1 dòng / khách, cột = FEATURES. y: churn 0/1 (docs mục 4)."""
    cutoff = pd.to_datetime(cutoff)
    end_date = cutoff + pd.Timedelta(days=horizon_days)

    history = df[df["InvoiceDate"] < cutoff]

    #Exclude cancel order
    bought = history[history['Quantity'] > 0]

    future = df[(df["InvoiceDate"] >= cutoff) &
                (df["InvoiceDate"] < end_date) &
                (df["Quantity"] > 0)]

    X = bought.groupby('CustomerID').agg(
        Recency = ('InvoiceDate', lambda x: (cutoff - x.max()).days),
        Count_Invoice = ('InvoiceNo', 'nunique'),
        Count_Stock=('StockCode', 'nunique'),
    )
    X["Sum_TotalPrice"] = history.groupby("CustomerID")["TotalPrice"].sum() 
    X['Mean_TotalPriceSumPerInvoice']= X['Sum_TotalPrice'] / X['Count_Invoice']

    X = X[X['Sum_TotalPrice'] >0]

    returning_customers = future['CustomerID'].unique()
    y = pd.Series(
        (~X.index.isin(returning_customers)).astype(int),
        index = X.index,
        name = 'Churn'
    )
    return X[FEATURES],y


if __name__ == "__main__":
    df = load_clean()
    X, y = build_dataset(df)
    print(f"Rows: {len(df)} | Customers: {len(y)} | churn rate: {y.mean():.2%}")
    print(X.head())
    print(X.sort_values("Sum_TotalPrice", ascending=False).head(10))
