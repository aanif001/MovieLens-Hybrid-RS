import streamlit as st
import pandas as pd
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_data_sample
from src.hybrid import HybridRecommender

# Page configuration
st.set_page_config(
    page_title="Movie Recommender System",
    page_icon="🎬",
    layout="wide"
)

# Custom CSS for Brown and Light Silver theme
st.markdown("""
<style>
    /* Main background - Light Silver */
    .stApp {
        background-color: #E8E8E8;
    }
    
    /* Sidebar background - Brown */
    [data-testid="stSidebar"] {
        background-color: #5D4037;
    }
    
    /* Sidebar text color */
    [data-testid="stSidebar"] .stMarkdown, 
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stSlider label,
    [data-testid="stSidebar"] .stButton button {
        color: #FFFFFF !important;
    }
    
    /* Sidebar title color */
    [data-testid="stSidebar"] h1, 
    [data-testid="stSidebar"] h2, 
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] .stMetric label {
        color: #F5E6D3 !important;
    }
    
    /* Sidebar metric value */
    [data-testid="stSidebar"] .stMetric value {
        color: #FFFFFF !important;
    }
    
    /* Sidebar divider color */
    [data-testid="stSidebar"] hr {
        border-color: #8D6E63;
    }
    
    /* Main content background - Light Silver */
    .main-header {
        background: linear-gradient(135deg, #5D4037, #8D6E63);
        padding: 1.5rem;
        border-radius: 10px;
        margin-bottom: 1rem;
        color: white;
        text-align: center;
    }
    
    /* Card styling for metrics */
    .metric-card {
        background-color: #F5F5F5;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        border-left: 4px solid #5D4037;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    /* Recommendation item styling */
    .rec-item {
        background-color: #FFFFFF;
        padding: 0.8rem;
        border-radius: 8px;
        margin-bottom: 0.5rem;
        border-left: 4px solid #5D4037;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background-color: #F5F5F5;
        border-radius: 8px;
        color: #5D4037;
        font-weight: bold;
    }
    
    /* Button styling */
    .stButton button {
        background-color: #5D4037;
        color: white;
        border-radius: 8px;
        border: none;
        transition: all 0.3s ease;
    }
    
    .stButton button:hover {
        background-color: #8D6E63;
        color: white;
    }
    
    /* Dataframe styling */
    .stDataFrame {
        background-color: #FFFFFF;
        border-radius: 8px;
    }
    
    /* Footer styling */
    .footer {
        text-align: center;
        color: #8D6E63;
        font-size: 0.8rem;
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid #D3D3D3;
    }
</style>
""", unsafe_allow_html=True)

# Load data with caching
@st.cache_data
def load_data():
    with st.spinner("Loading movie data..."):
        ratings, movies = load_data_sample(n_rows=100000)
    return ratings, movies

@st.cache_resource
def load_recommender(ratings, movies, alpha):
    with st.spinner("Initializing recommender system..."):
        return HybridRecommender(ratings, movies, alpha)

# Load data
ratings, movies = load_data()

# ==================== SIDEBAR ====================
with st.sidebar:
    st.title("🎬 Movie Recommender")
    
    st.markdown("---")
    
    st.subheader("⚖️ Hybrid Weight")
    alpha = st.slider(
        "α", 
        min_value=0.0, 
        max_value=1.0, 
        value=0.7, 
        step=0.05,
        help="0 = Pure Content, 1 = Pure ALS"
    )
    
    if alpha > 0.7:
        st.success("🔵 **Collaborative Focus** - Based on similar users")
    elif alpha < 0.3:
        st.success("🟢 **Content Focus** - Based on movie genres")
    else:
        st.info("🟣 **Balanced Hybrid** - Best of both worlds")
    
    st.markdown("---")
    
    st.subheader("👤 User Selection")
    user_id = st.selectbox("Select User", ratings['userId'].unique())
    
    # User stats
    user_ratings_count = len(ratings[ratings['userId'] == user_id])
    user_avg_rating = ratings[ratings['userId'] == user_id]['rating'].mean()
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Ratings", user_ratings_count)
    with col2:
        st.metric("Avg Rating", f"{user_avg_rating:.1f}⭐")
    
    st.markdown("---")
    
    top_n = st.slider("Number of Recommendations", 5, 20, 10)
    
    get_recs = st.button("🎬 Get Recommendations", type="primary", use_container_width=True)

# ==================== MAIN CONTENT ====================
# Header
st.markdown("""
<div class="main-header">
    <h1>🎬 Hybrid Movie Recommender System</h1>
    <p>Combining ALS Matrix Factorization with Content-Based Filtering</p>
</div>
""", unsafe_allow_html=True)

# Stats row
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("""
    <div class="metric-card">
        <h3>📊 Total Users</h3>
        <h2>3,238</h2>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-card">
        <h3>🎬 Total Movies</h3>
        <h2>21,509</h2>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-card">
        <h3>⚡ ALS Factors</h3>
        <h2>100</h2>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="metric-card">
        <h3>⚖️ Alpha (α)</h3>
        <h2>{alpha:.2f}</h2>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# User history expander
with st.expander(f"📋 View User {user_id} - Recently Rated Movies"):
    user_history = ratings[ratings['userId'] == user_id].merge(
        movies[['movieId', 'title', 'genres']], on='movieId'
    ).sort_values('rating', ascending=False).head(10)
    
    for _, row in user_history.iterrows():
        stars = "⭐" * int(row['rating'])
        st.write(f"**{row['title']}** - {stars} ({row['rating']}/5)")
        st.caption(f"Genre: {row['genres']}")

# Recommendations
if get_recs:
    recommender = load_recommender(ratings, movies, alpha)
    
    with st.spinner("Generating recommendations..."):
        recommendations = recommender.get_recommendations(user_id, top_n)
    
    if len(recommendations) > 0:
        st.subheader("🎯 Top Recommendations")
        
        for i, (_, row) in enumerate(recommendations.iterrows(), 1):
            st.markdown(f"""
            <div class="rec-item">
                <b>{i}. {row['title']}</b><br>
                🎭 <i>{row['genres']}</i><br>
                <span style="color: #5D4037; font-weight: bold;">Score: {row['hybrid_score']:.3f}</span>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.warning("No recommendations found. Try a different user!")

# Footer
st.markdown("""
<div class="footer">
    Built with ❤️ using Streamlit • ALS Matrix Factorization • TF-IDF Content-Based Filtering
</div>
""", unsafe_allow_html=True)