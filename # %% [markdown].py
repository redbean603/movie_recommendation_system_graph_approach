# %% [markdown]
# ![image.png](attachment:image.png)

# %%
import pandas as pd
movie_df = pd.read_csv('/Users/jangbinlee/Desktop/Study/graph-ml/data/rotten_tomato_movie/movies.csv')
review_df = pd.read_csv('/Users/jangbinlee/Desktop/Study/graph-ml/data/rotten_tomato_movie/reviews.csv')

# %% [markdown]
# ## Graph Embedding with GCN
# - Building Graph
# - Preprocess other features
# - Train with GCN

# %% [markdown]
# ![](attachment:image.png)

# %% [markdown]
# Building Graph

# %% [markdown]
# ![image.png](attachment:image.png)

# %%
from collections import defaultdict
import itertools
import torch

def to_movie_data(df_row):
    return {"movie_id": df_row['movie_title'], "genres": df_row['genres'].split(', '), "actors": df_row['actors'].split(', '), "director": df_row['directors'].split(', '), "year": df_row['original_release_date'].split('-')[0] }

def add_clique_edges(acc, movie_list, w):
    # movie_list 내 모든 쌍에 가중치 w를 더함 (양방향)
    for i, j in itertools.combinations(movie_list, 2):
        acc[(i, j)] += w
        acc[(j, i)] += w

def build_movie_graph_from_attributes(
    num_movies: int,
    movie_to_actors: dict,      # {mid: [actor_id,...]}
    movie_to_genres: dict,      # {mid: [genre_id,...]}
    movie_to_director: dict,    # {mid: director_id}
    movie_to_year: dict,        # {mid: year_int}
    w_actor=1.5, w_genre=1.0, w_director=3.0, w_year=0.5,
    year_bucket=10,
    topk_per_node=30,           # 그래프 너무 빽빽해지는 거 방지 (추천)
):
    # 1) 역색인: attribute -> movies
    actor2movies = defaultdict(list)
    genre2movies = defaultdict(list)
    director2movies = defaultdict(list)
    year2movies = defaultdict(list)

    for m in range(num_movies):
        for a in movie_to_actors.get(m, []):
            actor2movies[a].append(m)
        for g in movie_to_genres.get(m, []):
            genre2movies[g].append(m)
        for d in movie_to_director.get(m, []):
            director2movies[d].append(m)

        y = movie_to_year.get(m, None)
        if y is not None:
            yb = (int(y) // year_bucket) * year_bucket
            year2movies[yb].append(m)

    # 2) (i,j) -> weight 누적
    acc = defaultdict(float)

    for _, ms in actor2movies.items():
        if len(ms) >= 2:
            add_clique_edges(acc, ms, w_actor)

    for _, ms in genre2movies.items():
        if len(ms) >= 2:
            add_clique_edges(acc, ms, w_genre)

    for _, ms in director2movies.items():
        if len(ms) >= 2:
            add_clique_edges(acc, ms, w_director)

    for _, ms in year2movies.items():
        if len(ms) >= 2:
            add_clique_edges(acc, ms, w_year)

    # 3) top-k prune (각 노드에서 weight 큰 이웃만 남김)
    nbrs = defaultdict(list)
    for (i, j), w in acc.items():
        if i != j:
            nbrs[i].append((j, w))

    kept_edges = []
    for i in range(num_movies):
        if i not in nbrs:
            continue
        nbrs[i].sort(key=lambda x: x[1], reverse=True)
        for j, w in nbrs[i][:topk_per_node]:
            kept_edges.append((i, j, w))

    # 4) edge_index, edge_weight 텐서로 변환
    if len(kept_edges) == 0:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_weight = torch.empty((0,), dtype=torch.float)
        return edge_index, edge_weight

    src = torch.tensor([e[0] for e in kept_edges], dtype=torch.long)
    dst = torch.tensor([e[1] for e in kept_edges], dtype=torch.long)
    wts = torch.tensor([e[2] for e in kept_edges], dtype=torch.float)

    edge_index = torch.stack([src, dst], dim=0)
    edge_weight = wts
    return edge_index, edge_weight


# %%

movie_df = movie_df.fillna('0')
movies = [to_movie_data(movie_df.iloc[i]) for i in range(len(movie_df))]

# 1) ID 매핑 만들기
movie2idx, person2idx, genre2idx, year2idx = {}, {}, {}, {}

def get_idx(d, key):
    if key not in d:
        d[key] = len(d)
    return d[key]

for m in movies:
    get_idx(movie2idx, m["movie_id"])
    for d in m['director']:
        get_idx(person2idx, d)
    for a in m["actors"]:
        get_idx(person2idx, a)
    for g in m["genres"]:
        get_idx(genre2idx, g)
    # 연도는 버킷 추천 (예: 2000s)
    y_bucket = (int(m["year"]) // 10) * 10
    get_idx(year2idx, str(y_bucket))


num_movies = len(movies)
movie_to_actors = {movie2idx[movies[i]['movie_id']]:movies[i]['actors'] for i in range(len(movies))}
movie_to_genres = {movie2idx[movies[i]['movie_id']]:movies[i]['genres'] for i in range(len(movies))}
movie_to_director = {movie2idx[movies[i]['movie_id']]:movies[i]['director'] for i in range(len(movies))}
movie_to_year = {movie2idx[movies[i]['movie_id']]:int(movies[i]['year']) for i in range(len(movies))}


# %%
edge_index, edge_weight = build_movie_graph_from_attributes(
    num_movies,
    movie_to_actors,      # {mid: [actor_id,...]}
    movie_to_genres,      # {mid: [genre_id,...]}
    movie_to_director,    # {mid: director_id}
    movie_to_year 
)


torch.save({
    "edge_index": edge_index,
    "edge_weight": edge_weight
}, "movie_graph.pt")

# %%
data = torch.load("movie_graph.pt")

edge_index = data["edge_index"]
edge_weight = data["edge_weight"]

# %% [markdown]
# Preprocess other features

# %%
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sentence_transformers import SentenceTransformer
import torch.nn as nn




# %%
edge_columns = ['genres','actors','directors','original_release_date','streaming_release_date']
movie_otherfeatures = movie_df
for edge_column in edge_columns:
    movie_otherfeatures = movie_otherfeatures.drop(columns=edge_column)
movie_otherfeatures.columns

# %%
movie_otherfeatures['audience_status'].unique()

# %%
bin_features = ['audience_status']
embedding_features = ['tomatometer_status', 'production_company', 'authors']
one_hot_features = ['content_rating']
nl_features = ['critics_consensus','movie_info']

not_num_features = bin_features+embedding_features+one_hot_features+nl_features

num_features = list(movie_otherfeatures.columns.values)
for feature in not_num_features:
    num_features.remove(feature)
num_features.remove('rotten_tomatoes_link')
num_features.remove('movie_title')
num_features

# %%
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# %%
X_bin = movie_otherfeatures[bin_features].copy()

# 예: Yes/No → 1/0
X_bin['audience_status'] = X_bin['audience_status'].map({
    'Spilled': 1,
    'Upright': 0
}).astype(float)

X_onehot = pd.get_dummies(
    movie_otherfeatures[one_hot_features],
    dummy_na=True
).astype(float)



embed_encoders = {}
embed_indices = []

for col in embedding_features:
    le = LabelEncoder()
    idx = le.fit_transform(movie_otherfeatures[col].astype(str))
    embed_encoders[col] = le
    embed_indices.append(torch.tensor(idx, dtype=torch.long))



emb_dims = {
    'tomatometer_status': 4,
    'production_company': 16,
    'authors': 16,
}

embed_layers = nn.ModuleDict({
    col: nn.Embedding(len(embed_encoders[col].classes_), emb_dims[col])
    for col in embedding_features
})


X_embed = []
for col, idx in zip(embedding_features, embed_indices):
    X_embed.append(embed_layers[col](idx.to(device)))

X_embed = torch.cat(X_embed, dim=1)





nl_model = SentenceTransformer("all-MiniLM-L6-v2")

texts = (
    movie_otherfeatures['critics_consensus'].fillna('') + " " +
    movie_otherfeatures['movie_info'].fillna('')
).tolist()

X_text = torch.tensor(
    nl_model.encode(texts, show_progress_bar=True),
    dtype=torch.float
)


scaler = StandardScaler()
X_num = torch.tensor(
    scaler.fit_transform(movie_otherfeatures[num_features]),
    dtype=torch.float
)


# %%
X = torch.cat(
    [
        torch.tensor(X_bin.values, dtype=torch.float),
        torch.tensor(X_onehot.values, dtype=torch.float),
        X_num,
        X_embed,
        X_text
    ],
    dim=1
)



# %% [markdown]
# Embedding with GCN

# %%
class data:
    def __init__(self, X, edge_index, edge_weight, num_nodes):
        self.x = X
        self.edge_index = edge_index
        self.edge_weight = edge_weight
        self.num_nodes = num_nodes

# %%
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

class GCN(torch.nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, out_dim)

    def forward(self, x, edge_index, edge_weight):
        x = self.conv1(x, edge_index, edge_weight)
        x = F.relu(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv2(x, edge_index, edge_weight)
        return x

# %%
X.shape

# %%
num_features = X.shape[1]
embedding_dim = 64
model = GCN(num_features, 16, embedding_dim)
model.train()
data = data(X, 
            edge_index = edge_index,
            edge_weight=edge_weight,
            num_nodes = len(movie_df)
            )

x0 = data.x
print("x0:", x0.shape)

x1 = model.conv1(x0, data.edge_index)
print("after conv1:", x1.shape, "min/max:", float(x1.min()), float(x1.max()))

x2 = F.relu(x1)
print("after relu:", x2.shape)

x3 = model.conv2(x2, data.edge_index)
print("logits:", x3.shape)

pred = x3.argmax(dim=1)
print("pred:", pred.shape, "unique:", pred.unique().numel())

# %%
# Embedding
from torch_geometric.nn import GAE
from torch_geometric.transforms import RandomLinkSplit
import torch
from torch_geometric.data import Data

# edge_weight를 edge_attr로 넣는 게 안전함 (split 과정에서 잘 따라감)

X = torch.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)  
X = (X - X.mean(dim=0, keepdim=True)) / (X.std(dim=0, keepdim=True) + 1e-6) 
X = F.normalize(X, p=2, dim=1) 

X = X.detach().to(device)

edge_weight = torch.nan_to_num(edge_weight, nan=0.0, posinf=0.0, neginf=0.0)
edge_weight = torch.log1p(edge_weight)                      # 큰 값 눌러주기
edge_weight = edge_weight / (edge_weight.max() + 1e-12)     # 0~1 스케일

data = Data(
    x=X,                        # [N, F]
    edge_index=edge_index,      # [2, E]
    edge_attr=edge_weight.view(-1, 1),  # [E, 1]
    num_nodes=X.size(0),
)

# 링크 예측용 train/val/test split (negative sampling 포함)
transform = RandomLinkSplit(
    num_val=0.05, num_test=0.1,
    is_undirected=False,
    add_negative_train_samples=True
)
train_data, val_data, test_data = transform(data)

encoder = GCN(in_dim=data.num_features, hidden_dim=64, out_dim=64).to(device)
model = GAE(encoder).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)

def train():
    model.train()
    optimizer.zero_grad()

    ew = train_data.edge_attr.view(-1)  # 중요
    z = model.encode(train_data.x, train_data.edge_index, ew)

    pos_edge = getattr(train_data, "pos_edge_label_index", train_data.edge_index)
    loss = model.recon_loss(z, pos_edge)

    loss.backward()
    optimizer.step()
    return float(loss)

for epoch in range(1, 201):
    loss = train()
    if epoch % 20 == 0:
        print(f"Epoch {epoch:03d}, loss={loss:.4f}")
model.eval()

with torch.no_grad():
    final_z = model.encode(data.x, data.edge_index, data.edge_attr.view(-1))

torch.save(final_z.cpu(), "movie_embeddings_GCN.pt")


# %% [markdown]
# Top-k related movies based on graph embedding

# %%
i = 120
movie_df.iloc[i]['movie_title']
src, dst = data.edge_index
mask = (src == i)

nbrs = dst[mask]                         
weights = data.edge_attr.view(-1)[mask]
pairs = list(zip(nbrs.tolist(), weights.tolist()))
pairs = sorted(pairs, key=lambda x: x[1], reverse=True)
related_indices = [j for j, w in pairs[:10]]

for j, w in pairs[:10]:
    print(f"{movie_df.iloc[j]['movie_title']}  | weight={w:.3f}")

result_df = pd.concat([
    movie_df.iloc[[i]].assign(type='base'),
    movie_df.iloc[related_indices].assign(type='related')
])  

display(result_df[['type', 'movie_title', 'genres', 'directors']])

# %% [markdown]
# ## HeteroGenous Graph

# %%
from torch_geometric.data import HeteroData
import torch

movie_df = movie_df.fillna('0')

movies = [to_movie_data(movie_df.iloc[i]) for i in range(len(movie_df))]

movies[0]

# %% [markdown]
# ### Set index for every objects from each feature
# movie2idx = {movie1: 0,
#             movie2: 1,
#             ...}
# 
# actor2idx = {actor1: 0,
#             actor2: 1,
#             ...}
# 

# %%
# 1) ID 매핑 만들기
movie2idx, person2idx, genre2idx, year2idx = {}, {}, {}, {}

def get_idx(d, key):
    if key not in d:
        d[key] = len(d)
    return d[key]

for m in movies:
    get_idx(movie2idx, m["movie_id"])
    for d in m['director']:
        get_idx(person2idx, d)
    for a in m["actors"]:
        get_idx(person2idx, a)
    for g in m["genres"]:
        get_idx(genre2idx, g)
    # 연도는 버킷 추천 (예: 2000s)
    y_bucket = (int(m["year"]) // 10) * 10
    get_idx(year2idx, str(y_bucket))



# %% [markdown]
# ### Build Edge List
# - src = source (departure node)
# - dst = destination (arrival node)
# ![image.png](attachment:image.png)

# %%
# 2) edge 리스트 만들기
acted_src, acted_dst = [], []
directed_src, directed_dst = [], []
genre_src, genre_dst = [], []
year_src, year_dst = [], []

for m in movies:
    mid = movie2idx[m["movie_id"]]
    # director
    for d in m["director"]:
        did = person2idx[d]
        directed_src.append(did); directed_dst.append(mid)

    # actors
    for a in m["actors"]:
        aid = person2idx[a]
        acted_src.append(aid); acted_dst.append(mid)

    # genres
    for g in m["genres"]:
        gid = genre2idx[g]
        genre_src.append(mid); genre_dst.append(gid)

    # year bucket
    y_bucket = (int(m["year"]) // 10) * 10
    yid = year2idx[str(y_bucket)]
    year_src.append(mid); year_dst.append(yid)



# %% [markdown]
# ### Build Graph
# ![image.png](attachment:image.png)

# %%
# 3) HeteroData 구성
data = HeteroData()

# 노드 개수만 먼저 알려줘도 됨 (feature는 나중에 추가 가능)
data["movie"].num_nodes = len(movie2idx)
data["person"].num_nodes = len(person2idx)
data["genre"].num_nodes = len(genre2idx)
data["year"].num_nodes  = len(year2idx)

# 엣지 등록
data["person", "acted_in", "movie"].edge_index = torch.tensor([acted_src, acted_dst], dtype=torch.long)
data["person", "directed", "movie"].edge_index = torch.tensor([directed_src, directed_dst], dtype=torch.long)
data["movie", "has_genre", "genre"].edge_index = torch.tensor([genre_src, genre_dst], dtype=torch.long)
data["movie", "released_in", "year"].edge_index = torch.tensor([year_src, year_dst], dtype=torch.long)

# (선택) 역방향 엣지도 추가하면 메시지패싱이 더 자연스러움
data["movie", "rev_acted_in", "person"].edge_index = torch.tensor([acted_dst, acted_src], dtype=torch.long)
data["movie", "rev_directed", "person"].edge_index = torch.tensor([directed_dst, directed_src], dtype=torch.long)
data["genre", "rev_has_genre", "movie"].edge_index = torch.tensor([genre_dst, genre_src], dtype=torch.long)
data["year", "rev_released_in", "movie"].edge_index = torch.tensor([year_dst, year_src], dtype=torch.long)

# %% [markdown]
# ### Message Passing
# ![image.png](attachment:image.png)

# %%
data.metadata()

# %% [markdown]
# ![image.png](attachment:image.png)

# %%
from torch_geometric.nn import HeteroConv, SAGEConv, Linear

class HeteroSAGE(nn.Module):
    def __init__(self, metadata, in_dims, hidden_dim=64, out_dim=64):
        super().__init__()
        # 타입별 입력 차원이 다르니까 movie는 X 차원, 나머지는 hidden_dim으로 맞춰서 들어오게
        self.lin_dict = nn.ModuleDict()
        for ntype, in_dim in in_dims.items():
            self.lin_dict[ntype] = Linear(in_dim, hidden_dim)

        self.conv1 = HeteroConv({
            edge_type: SAGEConv((hidden_dim, hidden_dim), hidden_dim)
            for edge_type in metadata[1]
        }, aggr="sum")

        self.conv2 = HeteroConv({
            edge_type: SAGEConv((hidden_dim, hidden_dim), out_dim)
            for edge_type in metadata[1]
        }, aggr="sum")

    def forward(self, x_dict, edge_index_dict):
        # 타입별 projection (차원 맞추기)
        x_dict = {k: F.relu(self.lin_dict[k](v)) for k, v in x_dict.items()}

        x_dict = self.conv1(x_dict, edge_index_dict)
        x_dict = {k: F.relu(v) for k, v in x_dict.items()}

        x_dict = self.conv2(x_dict, edge_index_dict)
        return x_dict

# %%
data["movie"].x = X
hidden_dim = 64
in_dims = {
    "movie": data["movie"].x.size(1),
    "person": hidden_dim,
    "genre": hidden_dim,
    "year": hidden_dim
}

encoder = HeteroSAGE(data.metadata(), in_dims, hidden_dim=64, out_dim=64)

# %% [markdown]
# ### Objective Function
# - Objective: let the distance between linked nodes more closer, and another further
# - Use dot product

# %%
from torch_geometric.utils import negative_sampling

def edge_logits(z_src, z_dst, edge_index):
    src, dst = edge_index
    return (z_src[src] * z_dst[dst]).sum(dim=1)  # dot product

def recon_loss(z_dict, data, edge_type, num_nodes_src, num_nodes_dst):
    src_type, rel, dst_type = edge_type
    pos_edge = data[edge_type].edge_index

    # positive
    pos_logit = edge_logits(z_dict[src_type], z_dict[dst_type], pos_edge)
    pos_loss = -F.logsigmoid(pos_logit).mean()

    # negative sampling (bipartite)
    neg_edge = negative_sampling(
        edge_index=pos_edge,
        num_nodes=(num_nodes_src, num_nodes_dst),
        num_neg_samples=pos_edge.size(1)
    )
    neg_logit = edge_logits(z_dict[src_type], z_dict[dst_type], neg_edge)
    neg_loss = -F.logsigmoid(-neg_logit).mean()

    return pos_loss + neg_loss

# %%
import torch.nn as nn

class NodeInit(nn.Module):
    def __init__(self, num_person, num_genre, num_year, hidden_dim):
        super().__init__()
        self.person_emb = nn.Embedding(num_person, hidden_dim)
        self.genre_emb  = nn.Embedding(num_genre, hidden_dim)
        self.year_emb   = nn.Embedding(num_year, hidden_dim)

    def forward(self, data):
        device = data["movie"].x.device
        data["person"].x = self.person_emb.weight.to(device)
        data["genre"].x  = self.genre_emb.weight.to(device)
        data["year"].x   = self.year_emb.weight.to(device)
        return data

# %%
hidden_dim = 64

init = NodeInit(
    data["person"].num_nodes,
    data["genre"].num_nodes,
    data["year"].num_nodes,
    hidden_dim
)

# %%
data_hetero = data

# %% [markdown]
# ### Train

# %%
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data = data.to(device)
init = init.to(device)
encoder = encoder.to(device)

opt = torch.optim.Adam(list(init.parameters()) + list(encoder.parameters()), lr=1e-3, weight_decay=1e-5)

train_edge_types = [
    ("person", "acted_in", "movie"),
    ("movie", "has_genre", "genre"),
    ("person", "directed", "movie"),
    ("movie", "released_in", "year"),
]

for epoch in range(1, 101):
    encoder.train()
    opt.zero_grad()

    # init other node features
    data = init(data)

    z_dict = encoder(data.x_dict, data.edge_index_dict)

    loss = 0
    for et in train_edge_types:
        loss = loss + recon_loss(
            z_dict, data, et,
            num_nodes_src=data[et[0]].num_nodes,
            num_nodes_dst=data[et[2]].num_nodes
        )

    loss.backward()
    opt.step()

    if epoch % 10 == 0:
        print(f"Epoch {epoch:03d} | loss={loss.item():.4f}")
    
    encoder.eval()

with torch.no_grad():
    final_z = model.encode(data.x, data.edge_index, data.edge_attr.view(-1))

torch.save(final_z.cpu(), "movie_embeddings_HeteroGraph.pt")

# %%
encoder.eval()
with torch.no_grad():
    data = init(data)
    z = encoder(data.x_dict, data.edge_index_dict)["movie"]   # [num_movies, 64]
    z = F.normalize(z, p=2, dim=1)

i = 120
sim = (z[i] @ z.t())  # cosine since normalized
topk = torch.topk(sim, k=11).indices.tolist()  # 자기 자신 포함
topk = [j for j in topk if j != i][:10]

print("base:", movie_df.iloc[i]["movie_title"])
for j in topk:
    print(movie_df.iloc[j]["movie_title"], float(sim[j]))

# %% [markdown]
# ## Visualization

# %%
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

def visualize_homo(edge_index, num_nodes, sample_nodes=300, seed=0, title="Movie-only (sample)"):
    rng = np.random.default_rng(seed)
    sample_nodes = min(sample_nodes, num_nodes)
    keep = rng.choice(num_nodes, size=sample_nodes, replace=False)
    keep_set = set(keep.tolist())

    src = edge_index[0].cpu().numpy()
    dst = edge_index[1].cpu().numpy()

    # 서브그래프 엣지만 추림
    mask = np.isin(src, keep) & np.isin(dst, keep)
    edges = list(zip(src[mask], dst[mask]))

    G = nx.Graph()
    G.add_nodes_from(keep.tolist())
    G.add_edges_from(edges)

    plt.figure(figsize=(10, 8))
    pos = nx.spring_layout(G, seed=seed)  # 레이아웃(힘 기반)
    nx.draw(G, pos, with_labels=False, node_color = "#5DA5DA", node_size=30, width=0.3)
    plt.title(title)
    plt.axis("off")
    plt.show()

# 사용 예시:
visualize_homo(edge_index, num_nodes=len(movie_df), sample_nodes=400)

# %%
import networkx as nx
import matplotlib.pyplot as plt

def visualize_meta_graph_colored(hetero_data, title="Hetero meta-graph (colored)"):
    node_types, edge_types = hetero_data.metadata()

    MG = nx.DiGraph()
    MG.add_nodes_from(node_types)

    for (src, rel, dst) in edge_types:
        MG.add_edge(src, dst, label=rel)

    # 🎨 노드 색 매핑
    color_map = {
        "movie": "#5DA5DA",   # 파랑
        "person": "#58D68D",  # 초록 (actor/director 통합)
        "genre": "#F1948A",   # 분홍
        "year": "#BB8FCE"     # 보라
    }

    node_colors = [color_map.get(n, "#CCCCCC") for n in MG.nodes()]

    plt.figure(figsize=(7, 5))
    pos = nx.spring_layout(MG, seed=0)

    nx.draw(
        MG, pos,
        with_labels=True,
        node_color=node_colors,
        node_size=2500,
        width=1.5,
        arrows=True,
        font_size=12
    )

    edge_labels = {(u, v): d["label"] for u, v, d in MG.edges(data=True)}
    nx.draw_networkx_edge_labels(
        MG, pos,
        edge_labels=edge_labels,
        font_size=9
    )

    plt.title(title)
    plt.axis("off")
    plt.show()

visualize_meta_graph_colored(data)

# %%
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from collections import defaultdict

def visualize_hetero_local_colored(data, seed_movies=20, per_movie_person=30, 
                                    title="Hetero local view (colored)", seed=0):
    rng = np.random.default_rng(seed)

    Nm = data["movie"].num_nodes
    seed_movies = min(seed_movies, Nm)
    movies = rng.choice(Nm, size=seed_movies, replace=False)

    G = nx.Graph()
    node_types = {}

    def add_bipartite_edges(edge_type, src_prefix, dst_prefix, 
                            src_type_label, dst_type_label,
                            max_neighbors=None):
        ei = data[edge_type].edge_index.cpu().numpy()
        src, dst = ei[0], ei[1]

        if dst_prefix == "movie":
            mask = np.isin(dst, movies)
        elif src_prefix == "movie":
            mask = np.isin(src, movies)
        else:
            mask = np.zeros_like(src, dtype=bool)

        src_f = src[mask]
        dst_f = dst[mask]

        if max_neighbors is not None:
            keep_idx = []
            cnt = defaultdict(int)
            for k in range(len(src_f)):
                if dst_prefix == "movie":
                    m = int(dst_f[k])
                else:
                    m = int(src_f[k])
                if cnt[m] < max_neighbors:
                    keep_idx.append(k)
                    cnt[m] += 1
            src_f = src_f[keep_idx]
            dst_f = dst_f[keep_idx]

        for s, d in zip(src_f, dst_f):
            s_name = f"{src_prefix}:{int(s)}"
            d_name = f"{dst_prefix}:{int(d)}"
            G.add_edge(s_name, d_name)

            node_types[s_name] = src_type_label
            node_types[d_name] = dst_type_label

    # 관계 추가
    add_bipartite_edges(("person","acted_in","movie"),
                        "person", "movie",
                        "actor", "movie",
                        max_neighbors=per_movie_person)

    add_bipartite_edges(("person","directed","movie"),
                        "person", "movie",
                        "director", "movie",
                        max_neighbors=10)

    add_bipartite_edges(("movie","has_genre","genre"),
                        "movie", "genre",
                        "movie", "genre",
                        max_neighbors=5)

    add_bipartite_edges(("movie","released_in","year"),
                        "movie", "year",
                        "movie", "year",
                        max_neighbors=1)

    # 색 매핑
    color_map = {
        "movie": "#5DA5DA",      # 파랑
        "director": "#F4D03F",   # 노랑
        "actor": "#58D68D",      # 초록
        "genre": "#F1948A",      # 분홍
        "year": "#BB8FCE"        # 보라
    }

    node_colors = [color_map[node_types[n]] for n in G.nodes()]

    # 시각화
    plt.figure(figsize=(12, 9))
    pos = nx.spring_layout(G, seed=seed)
    nx.draw(G, pos,
            node_color=node_colors,
            with_labels=False,
            node_size=80,
            width=0.4)

    plt.title(title)
    plt.axis("off")
    plt.show()

visualize_hetero_local_colored(data, seed_movies=30, per_movie_person=20)

# %% [markdown]
# ## Graph Retreiver
# 

# %%
## get embeddings
### GCN embedding
gcn_emb = torch.load("movie_embeddings.pt")

# %%
gcn_emb.shape

# %%
def retrieve_graph(movie_id, top_k = 5, mode = 'GCN'):
    if mode == 'GCN':
        movie_df.iloc[movie_id]['movie_title']
        src, dst = data.edge_index
        mask = (src == movie_id)

        ## target embedding
        target_emb = gcn_emb[movie_id]

        ## neighbor embeddings
        nbrs = dst[mask]
        nbrs_embs = gcn_emb[nbrs]

        ## cosine similarity
        similarity = F.cosine_similarity(target_emb, nbrs_embs).sort(descending=True)[1]
        top_k_indices = similarity[:top_k]


        return movie_df.iloc[top_k_indices]['movie_title'].tolist()

    elif mode == 'HETERO':
        

# %%
retrieve_graph(120)

# %%
i = 120
movie_df.iloc[i]['movie_title']
src, dst = data.edge_index
mask = (src == i)
mask

# %%
src

# %%
data.edge_index

# %%
data

# %%
movie2idx

# %%



