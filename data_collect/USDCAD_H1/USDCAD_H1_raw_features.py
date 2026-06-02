import pandas as pd
import numpy as np

# --- НАСТРОЙКИ ---
INPUT_FILE = "data/USDCAD/H1/USDCAD_H1.csv"
OUTPUT_FILE = "data/USDCAD/H1/USDCAD_H1_raw_features.csv"
SEQ_LENGTH = 50 # Это должно совпадать с SEQ_LENGTH в train_model.py
# ------------------

print("🔧 Подготовка данных из сырых свечей...")

try:
    df = pd.read_csv(INPUT_FILE)
    print(f"Данные загружены. Количество строк: {len(df)}")
except FileNotFoundError:
    print(f"❌ Ошибка: Файл {INPUT_FILE} не найден.")
    print("Сначала нужно запустить data_collector.py")
    quit()

# --- ПОДГОТОВКА ДАННЫХ БЕЗ ИНДИКАТОРОВ ---
# Мы не будем считать EMA, MACD и т.д.
# Мы просто сдвинем данные, чтобы избежать заглядывания в будущее.
# Сдвигаем весь датафрейм на 1 шаг, чтобы индикаторы (в нашем случае - цены) считались по прошлому.
df_shifted = df.shift(1).copy() 

# --- СОЗДАНИЕ ПОСЛЕДОВАТЕЛЬНОСТЕЙ (ОКОН) ---
# Формируем массивы X (входные данные) и y (цели)
X_data = []
y_data = []

# Проходим по датафрейму, начиная с SEQ_LENGTH-1, чтобы у нас было достаточно данных для окна
for i in range(SEQ_LENGTH - 1, len(df_shifted) - 1): # -1 здесь критически важно для совпадения длин
    # Берем окно из SEQ_LENGTH свечей
    window = df_shifted.iloc[i - SEQ_LENGTH + 1 : i + 1]
    
    # Берем только OHLC (Open, High, Low, Close) для каждой свечи в окне
    # Для 50 свечей и 4 цен это даст нам 200 признаков
    flattened_window = window[['open', 'high', 'low', 'close']].values.flatten()
    X_data.append(flattened_window)
    
    # Цель (target) - это цена закрытия следующей свечи из НЕсдвинутого (!) датафрейма
    # Это гарантирует, что мы не подглядываем в будущее при создании цели.
    next_close = df['close'].iloc[i + 1]
    y_data.append(next_close)

# Преобразуем списки в массивы NumPy
X_raw = np.array(X_data)
y_raw = np.array(y_data)

print(f"✅ Окна данных сформированы.")
print(f"Форма X (входы): {X_raw.shape}")
print(f"Форма y (цели): {y_raw.shape}")

# Объединяем X и y в один датафрейм для удобства
column_names = [f't_{i}_{p}' for i in range(SEQ_LENGTH) for p in ['open', 'high', 'low', 'close']]
final_df = pd.DataFrame(X_raw, columns=column_names)
final_df['target'] = y_raw

# --- ОЧИСТКА ДАННЫХ ---
final_df = final_df.dropna()

print(f"✅ Данные из сырых свечей подготовлены. Осталось строк: {len(final_df)}")
print(f"Итоговая форма данных: {final_df.shape}")

# --- СОХРАНЕНИЕ ---
final_df.to_csv(OUTPUT_FILE, index=False)
print(f"✅ УСПЕХ! Файл с сырыми данными сохранен в {OUTPUT_FILE}")