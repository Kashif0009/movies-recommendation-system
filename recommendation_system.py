# recommendation_system.py

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

class MovieRecommender:
    def __init__(self, dataset_path):
        self.df = pd.read_csv(dataset_path)
        self._preprocess()
        self._build_similarity()

    def _preprocess(self):
        # Fill missing values
        self.df['Genre'] = self.df['Genre'].fillna('')
        self.df['Lead Actors'] = self.df['Lead Actors'].fillna('')
        self.df['Director'] = self.df['Director'].fillna('')
        
        # Combine features
        self.df['Combined Features'] = self.df.apply(
            lambda row: f"{row['Genre']} {row['Lead Actors']} {row['Director']}", axis=1
        )
        
        # Create a lowercase title column for case-insensitive matching
        self.df['Title_Lower'] = self.df['Movie Title'].str.lower()

    def _build_similarity(self):
        # Initialize TF-IDF Vectorizer
        tfidf = TfidfVectorizer(stop_words='english')
        self.tfidf_matrix = tfidf.fit_transform(self.df['Combined Features'])
        
        # Compute cosine similarity matrix
        self.cosine_sim = linear_kernel(self.tfidf_matrix, self.tfidf_matrix)
        
        # Mapping from movie title to index
        self.indices = pd.Series(self.df.index, index=self.df['Title_Lower']).drop_duplicates()

    def get_recommendations(self, title, top_n=5):
        title = title.lower()
        if title not in self.indices:
            return []
        
        idx = self.indices[title]
        sim_scores = list(enumerate(self.cosine_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:top_n+1]  # Exclude the input movie itself
        movie_indices = [i[0] for i in sim_scores]
        return self.df['Movie Title'].iloc[movie_indices].tolist()

