import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF, PCA
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

models = (
    "Course Similarity",
    "User Profile",
    "Clustering",
    "Clustering with PCA",
    "KNN",
    "NMF",
    "Neural Network",
    "Regression with Embedding Features",
)

COURSE_URL = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBM-ML321EN-SkillsNetwork/labs/datasets/course_processed.csv"
GENRE_URL = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBM-ML321EN-SkillsNetwork/labs/datasets/course_genre.csv"
RATING_URL = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMSkillsNetwork-ML0321EN-Coursera/labs/v2/module_3/ratings.csv"
USER_EMB_URL = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBM-ML321EN-SkillsNetwork/labs/datasets/user_embeddings.csv"
ITEM_EMB_URL = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBM-ML321EN-SkillsNetwork/labs/datasets/course_embeddings.csv"

# In-memory cache for trained artifacts
_model_state = {}


def load_courses():
    return pd.read_csv(COURSE_URL)


def load_course_genres():
    return pd.read_csv(GENRE_URL)


def load_ratings():
    return pd.read_csv(RATING_URL)


def load_embeddings():
    return pd.read_csv(USER_EMB_URL), pd.read_csv(ITEM_EMB_URL)


def add_new_ratings(new_courses):
    """Append the test user's selected courses to the ratings dataframe."""
    ratings_df = load_ratings()
    if len(new_courses) > 0:
        new_id = int(ratings_df["user"].max()) + 1
        new_rows = pd.DataFrame(
            {"user": [new_id] * len(new_courses), "item": new_courses, "rating": [3.0] * len(new_courses)}
        )
        ratings_df = pd.concat([ratings_df, new_rows], ignore_index=True)
        return new_id, ratings_df
    return None, ratings_df


def train(model_name, params):
    """Train the selected model and store fitted artifacts in _model_state."""
    selected_courses = params.get("selected_courses", [])
    genres_df = load_course_genres()
    feature_cols = [c for c in genres_df.columns if c not in ["COURSE_ID", "TITLE"]]

    if model_name == models[0]:  # Course Similarity
        sim_matrix = cosine_similarity(genres_df[feature_cols])
        _model_state[model_name] = pd.DataFrame(
            sim_matrix, index=genres_df["COURSE_ID"], columns=genres_df["COURSE_ID"]
        )

    elif model_name == models[1]:  # User Profile
        _model_state[model_name] = genres_df

    elif model_name in (models[2], models[3]):  # Clustering / Clustering with PCA
        n_clusters = params.get("n_clusters", 10)
        X = StandardScaler().fit_transform(genres_df[feature_cols])
        if model_name == models[3]:
            n_components = min(params.get("pca_components", 9), X.shape[1])
            X = PCA(n_components=n_components, random_state=123).fit_transform(X)
        km = KMeans(n_clusters=n_clusters, random_state=123, n_init=10)
        labels = km.fit_predict(X)
        cluster_df = genres_df[["COURSE_ID"]].copy()
        cluster_df["cluster"] = labels
        _model_state[model_name] = cluster_df

    elif model_name == models[4]:  # KNN (Item-Based Cosine)
        _, ratings_df = add_new_ratings(selected_courses)
        items = ratings_df["item"].unique()
        users = ratings_df["user"].unique()
        u_map = {u: i for i, u in enumerate(users)}
        i_map = {it: i for i, it in enumerate(items)}
        mat = csr_matrix(
            (ratings_df["rating"].values, (ratings_df["item"].map(i_map), ratings_df["user"].map(u_map))),
            shape=(len(items), len(users)),
        )
        sim_df = pd.DataFrame(cosine_similarity(mat), index=items, columns=items)
        _model_state[model_name] = sim_df

    elif model_name == models[5]:  # NMF
        new_uid, ratings_df = add_new_ratings(selected_courses)
        n_factors = params.get("n_factors", 16)
        users = ratings_df["user"].unique()
        items = ratings_df["item"].unique()
        u_map = {u: i for i, u in enumerate(users)}
        i_map = {it: i for i, it in enumerate(items)}
        R = csr_matrix(
            (ratings_df["rating"].values, (ratings_df["user"].map(u_map), ratings_df["item"].map(i_map))),
            shape=(len(users), len(items)),
        )
        nmf = NMF(n_components=n_factors, init="random", random_state=123, max_iter=100)
        U = nmf.fit_transform(R)
        I = nmf.components_
        _model_state[model_name] = {"U": U, "I": I, "u_map": u_map, "items": items, "new_uid": new_uid}

    elif model_name in (models[6], models[7]):  # Neural Network / Regression with Embeddings
        ratings_df = load_ratings().sample(n=20000, random_state=123)
        user_emb, item_emb = load_embeddings()
        merged = ratings_df.merge(user_emb, on="user", how="inner").merge(item_emb, on="item", how="inner")
        u_cols = [f"UFeature{i}" for i in range(16)]
        c_cols = [f"CFeature{i}" for i in range(16)]
        X = merged[u_cols].values + merged[c_cols].values
        y = merged["rating"].values

        if model_name == models[6]:
            reg = MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=50, random_state=123)
        else:
            alpha = params.get("alpha", 1.0)
            reg = Ridge(alpha=alpha, random_state=123)
        reg.fit(X, y)
        _model_state[model_name] = {"model": reg, "item_emb": item_emb, "c_cols": c_cols}


def predict(model_name, params):
    """Generate Top-N course recommendations for the test user."""
    selected_courses = params.get("selected_courses", [])
    top_courses = params.get("top_courses", 10)
    courses_df = load_courses()
    all_courses = set(courses_df["COURSE_ID"].tolist())
    unselected = list(all_courses.difference(set(selected_courses)))

    if model_name not in _model_state:
        train(model_name, params)

    scores = {}

    if model_name == models[0]:  # Course Similarity
        sim_threshold = params.get("sim_threshold", 50) / 100.0
        sim_df = _model_state[model_name]
        valid_sel = [c for c in selected_courses if c in sim_df.index]
        for c in unselected:
            if c in sim_df.columns and valid_sel:
                max_sim = float(sim_df.loc[valid_sel, c].max())
                if max_sim >= sim_threshold:
                    scores[c] = max_sim

    elif model_name == models[1]:  # User Profile
        genres_df = _model_state[model_name]
        feature_cols = [c for c in genres_df.columns if c not in ["COURSE_ID", "TITLE"]]
        user_vec = genres_df[genres_df["COURSE_ID"].isin(selected_courses)][feature_cols].sum().values
        unseen_df = genres_df[genres_df["COURSE_ID"].isin(unselected)]
        dot_scores = unseen_df[feature_cols].values.dot(user_vec)
        for cid, sc in zip(unseen_df["COURSE_ID"], dot_scores):
            if sc > 0:
                scores[cid] = float(sc)

    elif model_name in (models[2], models[3]):  # Clustering / Clustering with PCA
        cluster_df = _model_state[model_name]
        user_clusters = set(cluster_df[cluster_df["COURSE_ID"].isin(selected_courses)]["cluster"])
        candidates = cluster_df[(cluster_df["cluster"].isin(user_clusters)) & (cluster_df["COURSE_ID"].isin(unselected))]
        ratings_df = load_ratings()
        pop = ratings_df["item"].value_counts()
        for cid in candidates["COURSE_ID"]:
            scores[cid] = float(pop.get(cid, 1))

    elif model_name == models[4]:  # KNN
        k = params.get("k", 20)
        sim_df = _model_state[model_name]
        valid_sel = [c for c in selected_courses if c in sim_df.index]
        for c in unselected:
            if c in sim_df.columns and valid_sel:
                top_sims = sim_df.loc[valid_sel, c].nlargest(k)
                scores[c] = float(top_sims.mean())

    elif model_name == models[5]:  # NMF
        state = _model_state[model_name]
        uid = state["new_uid"]
        if uid is not None and uid in state["u_map"]:
            u_idx = state["u_map"][uid]
            preds = state["U"][u_idx].dot(state["I"])
            for cid, pred in zip(state["items"], preds):
                if cid in unselected:
                    scores[cid] = float(pred)

    elif model_name in (models[6], models[7]):  # Neural Network / Regression with Embeddings
        state = _model_state[model_name]
        item_emb = state["item_emb"]
        c_cols = state["c_cols"]
        sel_emb = item_emb[item_emb["item"].isin(selected_courses)][c_cols]
        user_emb_est = sel_emb.mean().values if len(sel_emb) > 0 else np.zeros(16)
        unseen_emb = item_emb[item_emb["item"].isin(unselected)]
        if len(unseen_emb) > 0:
            X_test = unseen_emb[c_cols].values + user_emb_est
            preds = state["model"].predict(X_test)
            for cid, pred in zip(unseen_emb["item"], preds):
                scores[cid] = float(pred)

    if not scores:
        return pd.DataFrame(columns=["COURSE_ID", "TITLE", "DESCRIPTION", "SCORE"])

    res_df = pd.DataFrame(list(scores.items()), columns=["COURSE_ID", "SCORE"])
    res_df = res_df.sort_values(by="SCORE", ascending=False).head(top_courses)
    res_df = res_df.merge(courses_df[["COURSE_ID", "TITLE", "DESCRIPTION"]], on="COURSE_ID", how="left")
    res_df["SCORE"] = res_df["SCORE"].round(4)
    return res_df[["COURSE_ID", "TITLE", "DESCRIPTION", "SCORE"]]