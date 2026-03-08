import requests
import random
import pandas as pd

# URL serwera Flask
url = 'http://127.0.0.1:5000/predict/artist/'

# Wczytaj listę artystów
artists_df = pd.read_csv('data/test_artists_valid_ids.csv')

# Lista dostępnych modeli
models = ['simple', 'advanced']

# Funkcja do losowego wybierania artystów i modelu oraz wysyłania zapytań
def simulate_ab_test(num_requests=2000):
    results = []
    for _ in range(num_requests):
        artist_id = random.choice(artists_df['id'])
        model = random.choice(models)
        response = requests.get(f'{url}{artist_id}?model={model}')
        if response.status_code == 200:
            result = response.json()
            results.append({
                'artist_id': artist_id,
                'model': model,
                'predicted_genres': result['predicted_genres'],
                'actual_genres': result['actual_genres'],
                'common_genres': result['common_genres'],
                'success': result['success']
            })
        else:
            print(f"Error for artist {artist_id} with model {model}: {response.json()['error']}")

    return pd.DataFrame(results)

# Przeprowadź symulację
df_results = simulate_ab_test()

# Analiza wyników
print(df_results.head())

# Zapisz wyniki do pliku
df_results.to_csv('ab_test_analysis/ab_test_results.csv', index=False)

