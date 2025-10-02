# app.py

from flask import Flask, render_template, request
from recommendation_system.py import MovieRecommender

app = Flask(__name__)

# Initialize the recommender system
recommender = MovieRecommender('bollywood_movies_2023_2024.csv')

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/recommend', methods=['POST'])
def recommend():
    movie_name = request.form.get('movie_name')
    if not movie_name:
        return render_template('recommendations.html', movies=[], message="Please enter a movie name.")
    
    recommendations = recommender.get_recommendations(movie_name)
    
    if not recommendations:
        message = "Movie not found in the dataset. Please try another movie."
        return render_template('recommendations.html', movies=[], message=message)
    
    return render_template('recommendations.html', movies=recommendations, message=None)

if __name__ == '__main__':
    app.run(debug=True)
