import pandas as pd

# Wczytanie wyników symulacji eksperymentu A/B
df_results = pd.read_csv('ab_test_analysis/ab_test_results.csv')

# Podstawowa analiza danych
# Podsumowanie wyników dla obu modeli
summary = df_results.groupby('model').agg({
    'success': ['mean', 'sum', 'count'],
    'artist_id': 'nunique'
}).reset_index()

# Zmiana nazw kolumn
summary.columns = ['Model', 'Mean Success Rate', 'Total Successes', 'Total Attempts', 'Unique Artists']

# Wyświetlenie podsumowania
print(summary)

# Dodatkowa analiza różnic w sukcesach między modelami
success_diff = summary.loc[summary['Model'] == 'advanced', 'Mean Success Rate'].values[0] - \
               summary.loc[summary['Model'] == 'simple', 'Mean Success Rate'].values[0]

print(f"\nRóżnica w średnim wskaźniku sukcesu (advanced - simple): {success_diff:.2%}")

# Zapisanie podsumowania do pliku CSV
summary.to_csv('ab_test_analysis/ab_test_summary.csv', index=False)
