import streamlit as st
import pandas as pd
from st_aggrid import AgGrid, GridOptionsBuilder, GridUpdateMode

import backend

st.set_page_config(
    page_title="Course Recommender System",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_course_df():
    return backend.load_courses()


def init_recommender_app():
    st.title("Personalized Learning Recommender")
    st.subheader("1. Select courses that you have audited or completed:")

    course_df = load_course_df()

    # Interactive AgGrid table with checkbox selection, search, and filters
    gb = GridOptionsBuilder.from_dataframe(course_df[["COURSE_ID", "TITLE", "DESCRIPTION"]])
    gb.configure_default_column(enablePivot=True, enableValue=True, enableRowGroup=True)
    gb.configure_selection(selection_mode="multiple", use_checkbox=True)
    gb.configure_side_bar()
    grid_options = gb.build()

    response = AgGrid(
        course_df[["COURSE_ID", "TITLE", "DESCRIPTION"]],
        gridOptions=grid_options,
        enable_enterprise_modules=False,
        update_mode=GridUpdateMode.MODEL_CHANGED,
        height=350,
        fit_columns_on_grid_load=True,
    )

    selected_rows = response["selected_rows"]
    if selected_rows is not None and len(selected_rows) > 0:
        selected_courses_df = pd.DataFrame(selected_rows)
        st.write("Your selected courses:")
        st.dataframe(selected_courses_df[["COURSE_ID", "TITLE"]], use_container_width=True, hide_index=True)
    else:
        selected_courses_df = pd.DataFrame(columns=["COURSE_ID", "TITLE", "DESCRIPTION"])

    return selected_courses_df


# --- Main UI ---
selected_courses_df = init_recommender_app()

# --- Sidebar UI ---
st.sidebar.title("Personalized Learning Recommender")

# 2. Model Selection
st.sidebar.subheader("2. Select recommendation models")
model_selection = st.sidebar.selectbox("Select model:", backend.models)

# 3. Hyper-parameters for each model
st.sidebar.subheader("3. Tune Hyper-parameters:")
params = {
    "selected_courses": selected_courses_df["COURSE_ID"].tolist() if not selected_courses_df.empty else []
}

top_courses = st.sidebar.slider("Top courses", min_value=1, max_value=50, value=10, step=1)
params["top_courses"] = top_courses

if model_selection == backend.models[0]:  # Course Similarity
    params["sim_threshold"] = st.sidebar.slider(
        "Course Similarity Threshold %", min_value=0, max_value=100, value=50, step=10
    )
elif model_selection == backend.models[2]:  # Clustering
    params["n_clusters"] = st.sidebar.slider("Number of Clusters", min_value=2, max_value=30, value=10, step=1)
elif model_selection == backend.models[3]:  # Clustering with PCA
    params["n_clusters"] = st.sidebar.slider("Number of Clusters", min_value=2, max_value=30, value=10, step=1)
    params["pca_components"] = st.sidebar.slider("PCA Components", min_value=2, max_value=14, value=9, step=1)
elif model_selection == backend.models[4]:  # KNN
    params["k"] = st.sidebar.slider("Number of Neighbors (K)", min_value=5, max_value=60, value=20, step=5)
elif model_selection == backend.models[5]:  # NMF
    params["n_factors"] = st.sidebar.slider("Latent Factors", min_value=4, max_value=32, value=16, step=4)
elif model_selection == backend.models[7]:  # Regression with Embedding Features
    params["alpha"] = st.sidebar.slider("Ridge Regularization (Alpha)", min_value=0.1, max_value=100.0, value=1.0, step=0.5)

# 4. Training UI
st.sidebar.subheader("4. Training:")
training_button = st.sidebar.button("Train Model")
if training_button:
    with st.spinner(f"Training {model_selection}..."):
        backend.train(model_selection, params)
    st.sidebar.success(f"{model_selection} trained successfully!")

# 5. Prediction UI
st.sidebar.subheader("5. Prediction")
pred_button = st.sidebar.button("Recommend New Courses")
if pred_button:
    if selected_courses_df.shape[0] > 0:
        with st.spinner("Generating recommendations..."):
            res_df = backend.predict(model_selection, params)
        st.subheader(f"Recommended Courses ({model_selection})")
        st.dataframe(res_df, use_container_width=True, hide_index=True)
    else:
        st.warning("Please select at least one course from the table above first.")