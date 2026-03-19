import pandas as pd
import random

# CONFIGURATION
INPUT_FILE = "C:/Users/vedan/Downloads/paysim dataset.csv"
OUTPUT_FILE = "paysim_smart.csv"
TARGET_SIZE = 60000  # A bit more to be safe

def smart_sample():
    print(f"📂 Reading {INPUT_FILE}... (This might take 1-2 minutes)")
    # We read the whole file to find the specific needles in the haystack
    # If your laptop freezes, let me know, and we can use 'chunks'
    df = pd.read_csv(INPUT_FILE)
    
    print(f"📊 Total Rows: {len(df)}")
    
    # 1. Get ALL Fraud cases (The Core)
    fraud_df = df[df['isFraud'] == 1]
    print(f"🚨 Found {len(fraud_df)} Fraud Transactions")
    
    # 2. Get Neighbors (The Context)
    # We want transactions involving the Fraudsters' accounts (Sent or Received)
    fraudster_ids = set(fraud_df['nameOrig']).union(set(fraud_df['nameDest']))
    
    # Find all transactions where these people were involved
    # (This recovers the "Spiderweb" around the fraud)
    neighbor_mask = (df['nameOrig'].isin(fraudster_ids)) | (df['nameDest'].isin(fraudster_ids))
    neighbors_df = df[neighbor_mask]
    print(f"🕸️  Found {len(neighbors_df)} context transactions (Fraud + Neighbors)")
    
    # 3. Fill the rest with Safe Transactions (The Noise)
    # We filter out the rows we already grabbed
    remaining_df = df[~df.index.isin(neighbors_df.index)]
    
    rows_needed = TARGET_SIZE - len(neighbors_df)
    if rows_needed > 0:
        print(f"⚖️  Adding {rows_needed} random safe transactions for balance...")
        safe_sample = remaining_df.sample(n=rows_needed, random_state=42)
        final_df = pd.concat([neighbors_df, safe_sample])
    else:
        # If neighbors are huge, just take the top 60k
        final_df = neighbors_df.head(TARGET_SIZE)

    # 4. Save
    print(f"💾 Saving {len(final_df)} rows to {OUTPUT_FILE}...")
    final_df.to_csv(OUTPUT_FILE, index=False)
    print("✅ Done! You have a perfect dataset.")

if __name__ == "__main__":
    smart_sample()