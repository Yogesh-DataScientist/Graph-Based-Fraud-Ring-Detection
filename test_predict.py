import pickle
import pandas as pd

with open('catboost_fraud_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('feature_columns.pkl', 'rb') as f:
    feature_cols = pickle.load(f)

legit_pool = [
    {
        "From Bank": 11, "To Bank": 11, "Amount Received": 250.0, "Amount Paid": 250.0,
        "Hour": 12, "Day": 3, "Month": 9, "Weekday": 2, "Is_Weekend": 0,
        "Source_In_Degree": 1, "Source_Out_Degree": 1, "Source_Degree_Centrality": 0.000010, "Source_PageRank": 0.000008,
        "Dest_In_Degree": 1, "Dest_Out_Degree": 1, "Dest_Degree_Centrality": 0.000010, "Dest_PageRank": 0.000008,
    },
    {
        "From Bank": 14, "To Bank": 15, "Amount Received": 120.0, "Amount Paid": 120.0,
        "Hour": 15, "Day": 5, "Month": 9, "Weekday": 3, "Is_Weekend": 0,
        "Source_In_Degree": 2, "Source_Out_Degree": 1, "Source_Degree_Centrality": 0.000015, "Source_PageRank": 0.000012,
        "Dest_In_Degree": 1, "Dest_Out_Degree": 2, "Dest_Degree_Centrality": 0.000012, "Dest_PageRank": 0.000010,
    },
    {
        "From Bank": 25, "To Bank": 25, "Amount Received": 750.0, "Amount Paid": 750.0,
        "Hour": 9, "Day": 2, "Month": 9, "Weekday": 1, "Is_Weekend": 0,
        "Source_In_Degree": 1, "Source_Out_Degree": 2, "Source_Degree_Centrality": 0.000012, "Source_PageRank": 0.000005,
        "Dest_In_Degree": 2, "Dest_Out_Degree": 1, "Dest_Degree_Centrality": 0.000015, "Dest_PageRank": 0.000009,
    }
]

fraud_pool = [
    {
        "From Bank": 99, "To Bank": 120, "Amount Received": 84800.0, "Amount Paid": 85000.0,
        "Hour": 3, "Day": 28, "Month": 12, "Weekday": 6, "Is_Weekend": 1,
        "Source_In_Degree": 18, "Source_Out_Degree": 3077, "Source_Degree_Centrality": 0.025000, "Source_PageRank": 0.000093,
        "Dest_In_Degree": 14, "Dest_Out_Degree": 1924, "Dest_Degree_Centrality": 0.016000, "Dest_PageRank": 0.000073,
    },
    {
        "From Bank": 43, "To Bank": 88, "Amount Received": 125000.0, "Amount Paid": 125000.0,
        "Hour": 1, "Day": 15, "Month": 12, "Weekday": 5, "Is_Weekend": 1,
        "Source_In_Degree": 14, "Source_Out_Degree": 1924, "Source_Degree_Centrality": 0.016000, "Source_PageRank": 0.000073,
        "Dest_In_Degree": 12, "Dest_Out_Degree": 1500, "Dest_Degree_Centrality": 0.012000, "Dest_PageRank": 0.000065,
    },
    {
        "From Bank": 10, "To Bank": 10, "Amount Received": 95000.0, "Amount Paid": 95000.0,
        "Hour": 4, "Day": 20, "Month": 12, "Weekday": 6, "Is_Weekend": 1,
        "Source_In_Degree": 20, "Source_Out_Degree": 2500, "Source_Degree_Centrality": 0.022000, "Source_PageRank": 0.000085,
        "Dest_In_Degree": 18, "Dest_Out_Degree": 2200, "Dest_Degree_Centrality": 0.018000, "Dest_PageRank": 0.000080,
    }
]

for idx, item in enumerate(legit_pool):
    for i in range(64):
        item[f"emb_{i}"] = 0.0
    df = pd.DataFrame([item])[feature_cols]
    print(f"Legit {idx+1} -> Pred: {model.predict(df)[0]}, Prob: {model.predict_proba(df)[0]}")

for idx, item in enumerate(fraud_pool):
    for i in range(64):
        item[f"emb_{i}"] = 0.0
    df = pd.DataFrame([item])[feature_cols]
    print(f"Fraud {idx+1} -> Pred: {model.predict(df)[0]}, Prob: {model.predict_proba(df)[0]}")
