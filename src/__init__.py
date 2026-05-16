import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix

def load_data_sample(ratings_path='data/ratings.csv', movies_path='data/movies.csv', 
                     n_rows=1000000):
    """Load sample data for development"""
    print("Loading ratings sample...")
    ratings = pd.read_csv(ratings_path, nrows=n_rows)
    movies = pd.read_csv(movies_path)
    print(f"Loaded {len(ratings)} ratings and {len(movies)} movies")
    return ratings, movies

def load_full_data(ratings_path='data/ratings.csv', movies_path='data/movies.csv',
                   tags_path='data/tags.csv'):
    """Load full dataset (use with caution)"""
    ratings = pd.read_csv(ratings_path)
    movies = pd.read_csv(movies_path)
    tags = pd.read_csv(tags_path)
    return ratings, movies, tags