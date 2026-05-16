import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix

class CollaborativeRecommender:
    def __init__(self, ratings_df):
        self.ratings_df = ratings_df
        
    def get_popular_movies(self, top_n=10):
        """Return most rated movies (popularity baseline)"""
        popularity = self.ratings_df.groupby('movieId').size().reset_index(name='count')
        popularity = popularity.sort_values('count', ascending=False).head(top_n)
        return popularity[['movieId']]