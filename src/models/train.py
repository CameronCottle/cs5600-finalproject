import pickle
import random
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# NOTE: This file is different from the rest because it is not meant to be ran as a script. This is used by main.py

def load_pickle(fname: str):
    with open(fname, "rb") as f:
        return pickle.load(f)

def train_model(
    graph_path: str = "data/raw/MulDiGraph.pkl",
    model_output_path: str = "src/models/rf_phishing_detector.pkl",
    features_output_path: str = "data/processed/node_phishing_scores.csv",
    sample_nonphish_size: int = 2000,
):
    G = load_pickle(graph_path)

    # extract phishing and non-phishing node lists
    phish_nodes = [n for n, d in G.nodes(data=True) if d.get("isp", 0) == 1]
    nonphish_nodes = [n for n, d in G.nodes(data=True) if d.get("isp", 0) == 0]

    print(f"Phishing nodes: {len(phish_nodes)}")
    print(f"Non-phishing nodes: {len(nonphish_nodes)}")

    # sample the data to balance classes
    sample_nonphish = random.sample(
        nonphish_nodes,
        min(len(nonphish_nodes), sample_nonphish_size),
    )
    sample_phish = phish_nodes

    nodes_to_process = sample_nonphish + sample_phish

    # extract the features for the selected nodes
    node_features = []

    for node in nodes_to_process:
        isp = G.nodes[node].get("isp", 0)
        degree = G.degree(node)

        # outgoing + incoming amounts
        amounts = [data["amount"] for _, _, data in G.edges(node, data=True)] + \
                  [data["amount"] for _, _, data in G.in_edges(node, data=True)]

        total_amount = sum(amounts)
        avg_amount = total_amount / len(amounts) if amounts else 0
        max_amount = max(amounts) if amounts else 0
        freq = len(amounts)
        volatility = pd.Series(amounts).std() if amounts else 0

        node_features.append({
            "Node": node,
            "IsPhishing": isp,
            "Degree": degree,
            "TotalAmount": total_amount,
            "AvgAmount": avg_amount,
            "MaxAmount": max_amount,
            "TransactionFrequency": freq,
            "TransactionVolatility": volatility,
        })

    df = pd.DataFrame(node_features)
    print(df.head())

    # train the random forest model
    feature_cols = [
        "Degree",
        "TotalAmount",
        "AvgAmount",
        "MaxAmount",
        "TransactionFrequency",
        "TransactionVolatility",
    ]
    X = df[feature_cols]
    y = df["IsPhishing"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    rf = RandomForestClassifier(
        n_estimators=20,
        max_depth=12,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )

    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    report = classification_report(y_test, y_pred)
    print(report)

    # same the artifacts produced
    joblib.dump(rf, model_output_path)
    print(f"Model saved to {model_output_path}")

    df.to_csv(features_output_path, index=False)

    return rf, df, report
