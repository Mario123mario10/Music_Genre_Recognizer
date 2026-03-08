from scipy import stats
import pandas as pd

# Wczytanie wyników symulacji eksperymentu A/B
df_results = pd.read_csv('ab_test_analysis/ab_test_results.csv')

# Oddzielenie wyników dla dwóch modeli
advanced_success = df_results[df_results['model'] == 'advanced']['success']
simple_success = df_results[df_results['model'] == 'simple']['success']

# Wykonanie testu t-studenta
t_stat, p_value = stats.ttest_ind(advanced_success, simple_success, equal_var=False)  # Użycie equal_var=False dla różnych wariancji

# Wyniki testu
print(f"T-statistic: {t_stat}")
print(f"P-value: {p_value}")

# Poziom istotności
alpha = 0.1

# Interpretacja wyników
if p_value < alpha:
    result = "Różnica między modelami jest statystycznie istotna"
else:
    result = "Różnica między modelami nie jest statystycznie istotna"
	
result += f" na poziomie istotności {alpha}"

# Zapisanie wyników do pliku tekstowego
with open('ab_test_analysis/t_test_results.txt', 'w') as f:
    f.write(f"T-statistic: {t_stat}\n")
    f.write(f"P-value: {p_value}\n")
    f.write(f"Interpretacja: {result}\n")

# Wyświetlenie wyników
print(result)
