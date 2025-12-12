import pickle
import pandas as pd
import joblib

def load_pickle(fname):
    with open(fname, 'rb') as f:
        return pickle.load(f)

G = load_pickle("./MulDiGraph.pkl")

rf = joblib.load("rf_phishing_detector.pkl")

node_features = []
for node, data in G.nodes(data=True):
    isp_true = data.get("isp", 0)
    degree = G.degree(node)

    # outgoing + incoming amounts
    out_edges = G.edges(node, data=True)
    in_edges = G.in_edges(node, data=True)

    amounts = [d["amount"] for _, _, d in out_edges] + \
              [d["amount"] for _, _, d in in_edges]

    total_amount = sum(amounts)
    avg_amount = total_amount / len(amounts) if amounts else 0.0
    max_amount = max(amounts) if amounts else 0.0
    freq = len(amounts)
    volatility = pd.Series(amounts).std() if amounts else 0.0

    node_features.append({
        "Node": node,
        "IsPhishingTrue": isp_true,
        "Degree": degree,
        "TotalAmount": total_amount,
        "AvgAmount": avg_amount,
        "MaxAmount": max_amount,
        "TransactionFrequency": freq,
        "TransactionVolatility": volatility
    })

node_df = pd.DataFrame(node_features)
node_df["TransactionVolatility"] = node_df["TransactionVolatility"].fillna(0.0)

print(node_df.head())

# score nodes with RF model --------------------------------------

feature_cols = [
    "Degree",
    "TotalAmount",
    "AvgAmount",
    "MaxAmount",
    "TransactionFrequency",
    "TransactionVolatility",
]

X_all = node_df[feature_cols]

# probability of class 1 (phishing)
probs = rf.predict_proba(X_all)[:, 1]

node_df["PredPhishProb"] = probs

# use a threshold to assign predicted labels because the model is pretty gung-ho about phishing
THRESHOLD = 0.9
node_df["PredPhishLabel"] = (node_df["PredPhishProb"] >= THRESHOLD).astype(int)

# prefer true label when we have it, otherwise use high-confidence prediction
node_df["EffectivePhishLabel"] = node_df.apply(
    lambda row: 1 if row["IsPhishingTrue"] == 1 else row["PredPhishLabel"],
    axis=1
)

total_nodes = len(node_df)
true_phish = (node_df["IsPhishingTrue"] == 1).sum()
predicted_phish = (node_df["PredPhishLabel"] == 1).sum()
effective_phish = (node_df["EffectivePhishLabel"] == 1).sum()

print("Total nodes:", total_nodes)
print("True phishing nodes:", true_phish)
print("Predicted phishing nodes (RF):", predicted_phish)
print("Effective phishing nodes (true OR predicted):", effective_phish)
print("Effective phishing ratio:", effective_phish / total_nodes)

node_df.to_csv("node_phishing_scores.csv", index=False)

label_map = dict(zip(node_df["Node"], node_df["EffectivePhishLabel"]))

# build edge dataframe with phishing flags-----------------------------

# go through edges and label them based on connected nodes
edge_rows = []
for u, v, data in G.edges(data=True):
    amount = data.get("amount", 0.0)
    ts = data.get("timestamp", 0)

    from_label = label_map.get(u, 0)
    to_label = label_map.get(v, 0)

    any_phish = 1 if (from_label == 1 or to_label == 1) else 0

    edge_rows.append({
        "From": u,
        "To": v,
        "Amount": amount,
        "Timestamp": ts,
        "FromIsPhish": from_label,
        "ToIsPhish": to_label,
        "AnyPhish": any_phish,
    })

edge_df = pd.DataFrame(edge_rows)

# convert to datetime + build hourly time series --------------------------------

edge_df["Timestamp"] = pd.to_datetime(edge_df["Timestamp"], unit="s", errors="coerce")
edge_df = edge_df.dropna(subset=["Timestamp"])  # drop any bad timestamps
edge_df = edge_df.set_index("Timestamp").sort_index()

# amount of phishing-related volume
edge_df["PhishAmount"] = edge_df["Amount"] * edge_df["AnyPhish"]

# aggregate per hour
hourly = edge_df.resample("H").agg(
    tx_count=("Amount", "size"),
    total_amount=("Amount", "sum"),
    phish_tx_count=("AnyPhish", "sum"),
    phish_total_amount=("PhishAmount", "sum"),
)

# Avoid division by zero
hourly["phish_tx_ratio"] = hourly["phish_tx_count"] / hourly["tx_count"].where(
    hourly["tx_count"] != 0, 1
)

hourly.to_csv("hourly_phishing_timeseries.csv")
print(hourly.head())
