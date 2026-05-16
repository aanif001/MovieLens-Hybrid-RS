import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class ContentBasedRecommender:
    def __init__(self, movies_df):
        self.movies_df = movies_df.copy()
        self.tfidf_matrix = None
        
    def build_feature_matrix(self):
        """Convert genres into TF-IDF features"""
        genres_filled = self.movies_df['genres'].fillna('unknown')
        
        tfidf = TfidfVectorizer(stop_words='english', max_features=500)
        self.tfidf_matrix = tfidf.fit_transform(genres_filled)
        print(f"✅ Feature matrix: {self.tfidf_matrix.shape}")
        return self.tfidf_matrix
    
    def get_recommendations(self, movie_ids, top_n=10):
        """Get similar movies based on genres"""
        if not isinstance(movie_ids, list):
            movie_ids = [movie_ids]
        
        # Find indices
        indices = []
        for movie_id in movie_ids:
            idx = self.movies_df[self.movies_df['movieId'] == movie_id].index
            if len(idx) > 0:
                indices.append(idx[0])
        
        if not indices:
            return pd.DataFrame()
        
        # Get movie profile
        movie_profile = self.tfidf_matrix[indices].mean(axis=0)
        
        # FIX: Convert to dense numpy array
        movie_profile_dense = np.asarray(movie_profile).reshape(1, -1)
        
        # Convert entire matrix to dense (works for 500 features)
        tfidf_dense = np.asarray(self.tfidf_matrix.toarray())
        
        # Calculate similarities
        similarities = cosine_similarity(movie_profile_dense, tfidf_dense).flatten()
        
        # Get top N
        similar_indices = similarities.argsort()[::-1]
        similar_indices = [i for i in similar_indices if i not in indices][:top_n]
        
        results = self.movies_df.iloc[similar_indices][['movieId', 'title', 'genres']].copy()
        results['similarity_score'] = similarities[similar_indices]
        
        return results