import pandas as pd
import numpy as np
from src.content_based import ContentBasedRecommender
from src.collaborative import CollaborativeRecommender

class HybridRecommender:
    def __init__(self, ratings_df, movies_df, alpha=0.7):
        self.alpha = alpha
        self.ratings_df = ratings_df
        self.movies_df = movies_df
        
        print("Initializing Hybrid Recommender...")
        self.content_rec = ContentBasedRecommender(movies_df)
        self.content_rec.build_feature_matrix()
        self.collab_rec = CollaborativeRecommender(ratings_df)
        
    def get_recommendations(self, user_id, top_n=10):
        # Get user's ratings
        user_ratings = self.ratings_df[self.ratings_df['userId'] == user_id]
        
        # Cold start: user has no ratings
        if len(user_ratings) == 0:
            popular = self.collab_rec.get_popular_movies(top_n)
            return popular.merge(self.movies_df[['movieId', 'title', 'genres']], on='movieId')
        
        # Get user's top rated movies
        top_user_movies = user_ratings.nlargest(3, 'rating')['movieId'].tolist()
        
        # Get content recommendations
        content_recs = self.content_rec.get_recommendations(top_user_movies, top_n=top_n*2)
        
        if content_recs.empty:
            popular = self.collab_rec.get_popular_movies(top_n)
            return popular.merge(self.movies_df[['movieId', 'title', 'genres']], on='movieId')
        
        # Get popular movies as collaborative signal
        popular_movies = self.collab_rec.get_popular_movies(top_n*2)
        
        # Combine scores
        all_recs = {}
        
        # Add popular movies
        for _, row in popular_movies.iterrows():
            all_recs[row['movieId']] = {'collab_score': 1.0, 'content_score': 0.0}
        
        # Add content recommendations
        for _, row in content_recs.iterrows():
            if row['movieId'] in all_recs:
                all_recs[row['movieId']]['content_score'] = row['similarity_score']
            else:
                all_recs[row['movieId']] = {'collab_score': 0.0, 'content_score': row['similarity_score']}
        
        # Calculate hybrid scores
        results = []
        user_watched = set(user_ratings['movieId'].tolist())
        
        # Find max content score for normalization
        max_content = max([s['content_score'] for s in all_recs.values()]) if all_recs else 1
        
        for movie_id, scores in all_recs.items():
            if movie_id in user_watched:
                continue
            
            # Normalize content score
            content_norm = scores['content_score'] / max_content if max_content > 0 else 0
            
            # Hybrid score: weighted combination
            hybrid_score = (self.alpha * scores['collab_score'] + (1 - self.alpha) * content_norm)
            
            results.append({
                'movieId': movie_id,
                'hybrid_score': hybrid_score,
                'collab_score': scores['collab_score'],
                'content_score': content_norm
            })
        
        # Sort and get top N
        if not results:
            popular = self.collab_rec.get_popular_movies(top_n)
            return popular.merge(self.movies_df[['movieId', 'title', 'genres']], on='movieId')
        
        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values('hybrid_score', ascending=False).head(top_n)
        
        # Add movie details
        results_df = results_df.merge(self.movies_df[['movieId', 'title', 'genres']], on='movieId')
        
        return results_df