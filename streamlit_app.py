import joblib
import streamlit as st

st.set_page_config(page_title="Course Recommender", layout="wide")

@st.cache_resource
def load_model():
    return joblib.load("models/recommender_model.joblib")

rec = load_model()

st.title("Online Course Recommendation System")
st.markdown("Personalized course recommendations powered by **Hybrid Filtering (SVD + Content-Based)** with cold-start fallback.")

# Sidebar controls
st.sidebar.header("User & Model Settings")
user_mode = st.sidebar.radio("User Type", ["Existing User", "New User (Cold-Start)"])

if user_mode == "Existing User":
    sample_users = rec.user_item_train.index[:200].tolist()
    user_id = st.sidebar.selectbox("Select User ID", sample_users)
else:
    user_id = -1
    st.sidebar.info("New user selected — falling back to Popularity Baseline.")

model_choice = st.sidebar.selectbox(
    "Recommendation Algorithm",
    ["Hybrid (SVD + Content)", "Matrix Factorization (SVD)", "Content-Based", "Item-Based CF", "User-Based CF", "Popularity Baseline"]
)
top_n = st.sidebar.slider("Number of Recommendations", 1, 10, 5)
alpha = st.sidebar.slider("Hybrid Weight (α: SVD vs Content)", 0.0, 1.0, 0.6) if "Hybrid" in model_choice else 0.6

# Display User's Past History
if user_mode == "Existing User":
    user_ratings = rec.user_item_train.loc[user_id]
    taken = user_ratings[user_ratings > 0].sort_values(ascending=False)
    st.subheader(f"User {user_id} — Past Enrollments & Ratings")
    if not taken.empty:
        hist_df = taken.reset_index()
        hist_df.columns = ["Course Name", "User Rating"]
        st.dataframe(hist_df, use_container_width=True, hide_index=True)

# Generate Recommendations
st.subheader(f"Top {top_n} Recommended Courses")

if model_choice == "Popularity Baseline" or user_mode == "New User (Cold-Start)":
    recs = rec.recommend_popularity(top_n=top_n)["course_name"].tolist()
elif model_choice == "Hybrid (SVD + Content)":
    recs = rec.hybrid_recommender(user_id, top_n=top_n, alpha=alpha)
elif model_choice == "Matrix Factorization (SVD)":
    recs = rec.recommend_svd(user_id, top_n=top_n)
elif model_choice == "Content-Based":
    recs = rec.recommend_content_based(user_id, top_n=top_n)
elif model_choice == "Item-Based CF":
    recs = rec.recommend_item_cf(user_id, top_n=top_n)
else:
    recs = rec.recommend_user_cf(user_id, top_n=top_n)

# Join with course stats for rich display
stats_lookup = rec.course_stats.set_index("course_name")
for rank, course in enumerate(recs, start=1):
    row = stats_lookup.loc[course]
    with st.container(border=True):
        col1, col2, col3 = st.columns([3, 1, 1])
        col1.markdown(f"**#{rank} {course}**")
        col2.metric("Avg Rating", f"{row['avg_rating']:.2f} / 5.0")
        col3.metric("Total Enrollments", f"{int(row['total_enrollments']):,}")