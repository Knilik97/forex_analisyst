import pandas as pd
import numpy as np

# --- НАСТРОЙКИ ---
INPUT_FILE = "data/USDCAD/H1/USDCAD_H1_with_features.csv"
OUTPUT_FILE = "data/USDCAD/H1/ready_for_training_USDCAD_H1.csv"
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

# 1. Сдвигаем цену закрытия, чтобы получить будущую цену
df['close_next'] = df['close'].shift(-3)

# 2. Создаем базовую бинарную метку: 1 если цена выросла, 0 если упала
df['target'] = np.where(df['close_next'] > df['close'], 1, 0)

# --- НОВОЕ: ФИЛЬТРАЦИЯ ШУМА ---
# Мы будем использовать только те свечи, где был заметный размах (High-Low).

# Вычисляем средний диапазон свечи за весь период
avg_candle_range = (df['high'] - df['low']).mean()
print(f"Средний диапазон свечи: {avg_candle_range:.5f}")

# Создаем фильтр: оставляем только свечи, чей диапазон больше среднего
mask = (df['high'] - df['low']) > avg_candle_range

# Применяем фильтр к целевой переменной. "Плоские" свечи помечаем как NaN.
df.loc[~mask, 'target'] = np.nan

print("✅ Применен фильтр для отсечения рыночного шума.")


# 3. Удаляем вспомогательную колонку 'close_next'
df.drop('close_next', axis=1, inplace=True)

# --- ОЧИСТКА ДАННЫХ ---
# Удаляем строки, где в 'target' стоит NaN (отфильтрованные свечи) или есть пропуски в индикаторах.
df = df.dropna(subset=['target'])

print(f"✅ Целевая переменная создана и отфильтрована. Осталось строк: {len(df)}")
print(f"📊 Распределение классов после фильтрации: {df['target'].value_counts().to_dict()}")

# --- СОХРАНЕНИЕ ---
df.to_csv(OUTPUT_FILE, index=False)
print(f"✅ УСПЕХ! Файл для обучения готов: {OUTPUT_FILE}")
print(f"Итоговая форма данных: {df.shape}")