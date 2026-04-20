# ================================
# RFM CUSTOMER SEGMENTATION PROJECT
# ================================

import pandas as pd
import datetime as dt

# STEP 1: Load Dataset
try:
    df = pd.read_csv("online_retail.csv", encoding='ISO-8859-1')
    print("✅ Dataset loaded successfully")
except Exception as e:
    print("❌ Error loading dataset:", e)
    exit()

# STEP 2: Data Cleaning
df = df.dropna(subset=['Customer ID'])
df = df[(df['Quantity'] > 0) & (df['Price'] > 0)]

df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'], dayfirst=True)
df['TotalPrice'] = df['Quantity'] * df['Price']

print("✅ Data cleaned")

# STEP 3: Create Reference Date
today_date = df['InvoiceDate'].max() + dt.timedelta(days=1)

# STEP 4: RFM Calculation
rfm = df.groupby('Customer ID').agg({
    'InvoiceDate': lambda x: (today_date - x.max()).days,
    'Invoice': 'nunique',
    'TotalPrice': 'sum'
})

rfm.columns = ['Recency', 'Frequency', 'Monetary']

print("✅ RFM created")
print(rfm.head())

# STEP 5: RFM Scoring
rfm['R_score'] = pd.qcut(rfm['Recency'], 4, labels=[4,3,2,1], duplicates='drop')
rfm['F_score'] = pd.qcut(rfm['Frequency'].rank(method='first'), 4, labels=[1,2,3,4])
rfm['M_score'] = pd.qcut(rfm['Monetary'], 4, labels=[1,2,3,4])

rfm['RFM_Score'] = (
    rfm['R_score'].astype(str) +
    rfm['F_score'].astype(str) +
    rfm['M_score'].astype(str)
)

print("✅ RFM scoring done")

# STEP 6: Segmentation
def segment(row):
    if row['RFM_Score'] == '444':
        return 'Best Customers'
    elif row['F_score'] == 4:
        return 'Loyal Customers'
    elif row['M_score'] == 4:
        return 'Big Spenders'
    elif row['R_score'] == 4:
        return 'Recent Customers'
    else:
        return 'At Risk'

rfm['Segment'] = rfm.apply(segment, axis=1)

print("\n📊 Segment Count:")
print(rfm['Segment'].value_counts())

# STEP 7: Save Output
rfm.to_csv("rfm_output.csv")

print("\n✅ Project Completed! File saved as rfm_output.csv")