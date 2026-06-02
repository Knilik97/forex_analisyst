import pandas as pd
import numpy as np

# --- НАСТРОЙКИ ---
INPUT_FILE = "data/USDCAD/H1/USDCAD_H1.csv"
OUTPUT_FILE = "data/USDCAD/H1/USDCAD_H1_with_features.csv"
# ------------------

print("🔧 Запуск расчета технических индикаторов...")

try:
    df = pd.read_csv(INPUT_FILE)
    print(f"Данные загружены. Количество строк: {len(df)}")
except FileNotFoundError:
    print(f"❌ Ошибка: Файл {INPUT_FILE} не найден.")
    print("Сначала нужно запустить data_collector.py")
    quit()

# --- РАСЧЕТ ИНДИКАТОРОВ С ЗАДЕРЖКОЙ (LAG) ---
# Чтобы избежать утечки данных, сдвигаем все исходные данные на 1 шаг вперед.
# Индикаторы для текущего бара будут рассчитываться по данным ПРЕДЫДУЩЕГО бара.
df_shifted = df.shift(1)

# Используем сдвинутые данные для расчета
close_prices = df_shifted['close']
volume = df_shifted['tick_volume']

# 1. Скользящие средние (EMA)
df['EMA_20'] = close_prices.ewm(span=20, adjust=False).mean()
df['EMA_50'] = close_prices.ewm(span=50, adjust=False).mean()
df['EMA_100'] = close_prices.ewm(span=100, adjust=False).mean()

# 2. Схождение/расхождение скользящих средних (MACD)
EMA_12 = close_prices.ewm(span=12, adjust=False).mean()
EMA_26 = close_prices.ewm(span=26, adjust=False).mean()
df['MACD'] = EMA_12 - EMA_26
df['Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
df['Histogram'] = df['MACD'] - df['Signal']

# 3. Индекс относительной силы (RSI)
delta = close_prices.diff()
gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
rs = gain / loss.replace(0, np.nan)
df['RSI'] = 100 - (100 / (1 + rs))

# 4. Индикатор объема: On-Balance Volume (OBV)
df['OBV'] = np.where(
    close_prices > close_prices.shift(1), volume,
    np.where(close_prices < close_prices.shift(1), -volume, 0)
).cumsum()

# --- ОЧИСТКА ДАННЫХ ---
# После сдвига и расчета индикаторов в начале DataFrame будет много NaN.
# Удаляем эти строки.
df = df.dropna()

print(f"✅ Индикаторы рассчитаны БЕЗ утечки данных. Удалено строк с NaN. Осталось: {len(df)}")

# --- СОХРАНЕНИЕ ---
df.to_csv(OUTPUT_FILE, index=False)
print(f"✅ УСПЕХ! Данные с индикаторами сохранены в {OUTPUT_FILE}")
print(f"Итоговая форма данных: {df.shape}")