import pandas as pd

def load_data_sample(ratings_path='data/ratings.csv', movies_path='data/movies.csv', n_rows=100000):
    """Load sample data for development"""
    print("Loading ratings sample...")
    ratings = pd.read_csv(ratings_path, nrows=n_rows)
    movies = pd.read_csv(movies_path)
    print(f"Loaded {len(ratings)} ratings and {len(movies)} movies")
    return ratings, movies