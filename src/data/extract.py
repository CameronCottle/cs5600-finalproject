import pickle 
import pandas as pd

# NOTE: This file is not used. This serves as a reference for how to extract node features.

# load the graph from the pickle file
def load_pickle(fname):
    with open(fname, 'rb') as f:
        return pickle.load(f)

G = load_pickle('./MulDiGraph.pkl')

node_features = []
edges_data = []

nodes_to_process = list(G.nodes())[:10000]

# loop through each selected node to get its features (as defined by kaggle owner)
for node in nodes_to_process:
    isp = G.nodes[node].get('isp', 0)
    degree = G.degree(node)
    
    # total transaction amount for each node
    total_amount = sum([data['amount'] for u, v, data in G.edges(node, data=True)]) + \
                   sum([data['amount'] for u, v, data in G.in_edges(node, data=True)])
    
    # average transaction amount
    avg_amount = total_amount / (len(list(G.out_edges(node))) + len(list(G.in_edges(node)))) if len(list(G.out_edges(node))) + len(list(G.in_edges(node))) > 0 else 0
    
    # maximum transaction amount
    max_amount = max([data['amount'] for u, v, data in G.edges(node, data=True)] + 
                     [data['amount'] for u, v, data in G.in_edges(node, data=True)], default=0)
    
    # transaction frequency (determined by the number of edges connected to the node)
    transaction_frequency = len(list(G.out_edges(node))) + len(list(G.in_edges(node)))
    
    # transaction volatility (standard deviation of transaction amounts)
    amounts = [data['amount'] for u, v, data in G.edges(node, data=True)] + \
              [data['amount'] for u, v, data in G.in_edges(node, data=True)]
    transaction_volatility = pd.Series(amounts).std() if amounts else 0
    
    node_features.append({
        'Node': node,
        'Degree': degree,
        'IsPhishing': isp,
        'TotalAmount': total_amount,
        'AvgAmount': avg_amount,
        'MaxAmount': max_amount,
        'TransactionFrequency': transaction_frequency,
        'TransactionVolatility': transaction_volatility
    })

# dataframe for node features
node_df = pd.DataFrame(node_features)
