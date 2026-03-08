import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
from flask import Flask, request, jsonify, render_template
import joblib

app = Flask(__name__)

class DataManager:
    def __init__(self):
        self.df_artists = self.load_data('data/test_artists_valid_ids.csv')
        self.df_tracks = self.load_data('data/final_filtered_tracks.csv')
        
    def load_data(self, filename):
        return pd.read_csv(filename)
		
class ModelManager:
    def __init__(self):
        self.model = None
        self.model_advanced = None
		
    def evaluate(self, X_test, y_test):
        y_pred = self.model.predict(X_test)
        return classification_report(y_test, y_pred, output_dict=True)

    def evaluate_advanced(self, X_test, y_test):
        y_pred = self.model_advanced.predict(X_test)
        return classification_report(y_test, y_pred, output_dict=True)

    def load_model(self, filename, advanced_model=False):
        model = joblib.load(filename)
        if advanced_model:
            self.model_advanced = model
        else:
            self.model = model
			
class RandomGenreClassifier:
    def __init__(self, genres):
        self.genres = genres
    
    def predict(self, X):
        return np.random.choice(self.genres, size=len(X))

data_manager = DataManager()
model_manager = ModelManager()

@app.route('/')
def home():
    return render_template('index.html', artists=data_manager.df_artists.to_dict(orient='records'))

@app.route('/predict/artist/', defaults={'artist_id': None}, methods=['GET'])
@app.route('/predict/artist/<artist_id>', methods=['GET'])
def predict_genre_for_artist(artist_id):
    if not artist_id:
        return jsonify({'error': 'Artist ID is required'}), 400

    artist_tracks = data_manager.df_tracks[data_manager.df_tracks['id_artist'] == artist_id]
    
    if artist_tracks.empty:
        return jsonify({'error': 'No tracks found for this artist'}), 404
    
    track_features = artist_tracks.drop(columns=['id_artist'])
    model_type = request.args.get('model', 'simple')
    model = model_manager.model if model_type == 'simple' else model_manager.model_advanced
    
    if model is None:
        return jsonify({'error': f'{model_type.capitalize()} model not loaded'}), 500
    
    predicted_genres = model.predict(track_features)
    
    predicted_genre_set = set(predicted_genres)
    actual_genres = data_manager.df_artists[data_manager.df_artists['id'] == artist_id]['genres'].values[0].split(';')
    actual_genre_set = set(actual_genres)
    
    common_genres = predicted_genre_set.intersection(actual_genre_set)
    success = len(common_genres) > 0
    
    return jsonify({
        'predicted_genres': list(predicted_genre_set),
        'actual_genres': list(actual_genre_set),
        'common_genres': list(common_genres),
        'success': success
    })

if __name__ == '__main__':
    # model_manager.load_model('models/random_model.joblib')
    # model_manager.load_model('models/random_model.joblib', advanced_model=True)
    model_manager.load_model('models/basic_model.joblib')
    model_manager.load_model('models/best_random_forest_model.joblib', advanced_model=True)
    app.run(debug=False)
