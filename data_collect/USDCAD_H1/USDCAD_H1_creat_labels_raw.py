import pandas as pd
import numpy as np

# --- НАСТРОЙКИ ---
# Путь к файлу, который создал новый feature_engineering.py
INPUT_FILE = "data/USDCAD/H1/USDCAD_H1_raw_features.csv"
OUTPUT_FILE = "data/USDCAD/H1/ready_for_training_raw_USDCAD_H1.csv"
# ------------------

print("🏷️ Создание целевой переменной (Label) для классификации...")

try:
    df = pd.read_csv(INPUT_FILE)
    print(f"Данные с индикаторами загружены. Количество строк: {len(df)}")
except FileNotFoundError:
    print(f"❌ Ошибка: Файл {INPUT_FILE} не найден.")
    print("Сначала нужно запустить feature_engineering.py")
    quit()

# --- СОЗДАНИЕ ЛАБЕЛА (ЦЕЛЕВОЙ ПЕРЕМЕННОЙ) ДЛЯ КЛАССИФИКАЦИИ ---

# 1. Определяем имена колонок для текущей и будущей цены закрытия.
# В новом формате это всегда последние цены в окне (t_49_close) и первая цена следующего окна.
current_close_col = 't_49_close' # Цена закрытия последнего бара в окне из 50 баров

# Сдвигаем всю таблицу, чтобы получить цену закрытия следующего окна
df['next_window_close'] = df[current_close_col].shift(-1)

# 2. Создаем бинарную метку: 1 если цена выросла, 0 если упала
df['target'] = np.where(df['next_window_close'] > df[current_close_col], 1, 0)

# --- НОВОЕ: ФИЛЬТРАЦИЯ ШУМА ---
# Мы будем использовать только те окна, где был заметный размах (High-Low) в последнем баре.

# Вычисляем средний диапазон свечи (для последнего бара в окне) за весь период
last_bar_high_col = 't_49_high'
last_bar_low_col = 't_49_low'
avg_candle_range = (df[last_bar_high_col] - df[last_bar_low_col]).mean()
print(f"Средний диапазон свечи: {avg_candle_range:.5f}")

# Создаем фильтр: оставляем только окна, где размах последнего бара больше среднего
mask = (df[last_bar_high_col] - df[last_bar_low_col]) > avg_candle_range

# Применяем фильтр к целевой переменной. "Плоские" окна помечаем как NaN.
df.loc[~mask, 'target'] = np.nan

print("✅ Применен фильтр для отсечения рыночного шума.")


# 3. Удаляем вспомогательную колонку 'next_window_close'
df.drop('next_window_close', axis=1, inplace=True)

# --- ОЧИСТКА ДАННЫХ ---
# Удаляем строки, где в 'target' стоит NaN (отфильтрованные окна) или есть пропуски в индикаторах.
df = df.dropna(subset=['target'])

print(f"✅ Целевая переменная создана и отфильтрована. Осталось строк: {len(df)}")
print(f"📊 Распределение классов после фильтрации: {df['target'].value_counts().to_dict()}")

# --- СОХРАНЕНИЕ ---
df.to_csv(OUTPUT_FILE, index=False)
print(f"✅ УСПЕХ! Файл для обучения готов: {OUTPUT_FILE}")
print(f"Итоговая форма данных: {df.shape}")