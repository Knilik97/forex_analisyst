import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, Conv1D
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, Conv1D, BatchNormalization, Activation
import joblib
import os
import json

# --- НАСТРОЙКИ ---
INPUT_FILE = "ready_for_training_raw_USDCAD_H1.csv"
MODEL_SAVE_PATH = "models/usdcad_h1_lstm_raw.h5"
SCALER_SAVE_PATH = "models/scaler_usdcad_h1_raw.pkl"
HISTORY_SAVE_PATH = "models/training_history_raw.json"
SEQ_LENGTH = 120 
N_FEATURES = 200 
N_SPLITS = 5
BATCH_SIZE = 32
EPOCHS = 200
# ------------------

print("🚀 Запуск обучения модели LSTM на сырых данных...")

try:
    df = pd.read_csv(INPUT_FILE)
    print(f"✅ Данные для обучения загружены. Форма: {df.shape}")
except FileNotFoundError:
    print(f"❌ Ошибка: Файл {INPUT_FILE} не найден.")
    print("Сначала нужно запустить label_creation.py")
    exit()

def build_model(input_shape):
    inputs = Input(shape=input_shape)  # Форма: (seq_length, num_features)
    
    # Блок 1: Conv1D + BatchNormalization + Активация
    conv_out = Conv1D(filters=32, kernel_size=3)(inputs)  # Без активации
    conv_out = BatchNormalization()(conv_out)  # Сначала нормализация
    conv_out = Activation('relu')(conv_out)  # Потом активация
    conv_out = Dropout(0.3)(conv_out)
    
    # Блок 2: LSTM + BatchNormalization + Активация
    lstm_out = LSTM(64, return_sequences=False)(conv_out)
    lstm_out = BatchNormalization()(lstm_out)  # Сначала нормализация
    lstm_out = Activation('relu')(lstm_out)  # Потом активация
    lstm_out = Dropout(0.3)(lstm_out)
    
    # Финальные слои для классификации
    dense = Dense(32, activation='relu')(lstm_out)
    dense = Dropout(0.2)(dense)
    
    # Выходной слой: один нейрон с сигмоидой для бинарной классификации (вверх/вниз)
    outputs = Dense(1, activation='sigmoid')(dense)
    
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001), 
                 loss='binary_crossentropy', metrics=['accuracy'])
    
    model.summary()
    return model

# --- ПОДГОТОВКА ДАННЫХ И ОБУЧЕНИЕ ---
X_raw = df.drop('target', axis=1).values
y_raw = df['target'].values

tscv = TimeSeriesSplit(n_splits=N_SPLITS)
fold_no = 1
all_histories = []

for train_index, test_index in tscv.split(X_raw):
    print(f"\n===== FOLD {fold_no}/{N_SPLITS} =====")
    
    X_train_raw, X_test_raw = X_raw[train_index], X_raw[test_index]
    y_train_raw, y_test_raw = y_raw[train_index], y_raw[test_index]
    
    scaler = StandardScaler()
    scaler.fit(X_train_raw)
    X_train_scaled = scaler.transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)
    
    # --- ИСПРАВЛЕНИЕ: Отбрасываем лишние строки, чтобы количество делилось на SEQ_LENGTH ---
    train_rows = X_train_scaled.shape[0]
    train_rows_fit = (train_rows // SEQ_LENGTH) * SEQ_LENGTH # Находим ближайшее меньшее число, кратное SEQ_LENGTH
    
    if train_rows_fit < train_rows:
        print(f"   Отброшено {train_rows - train_rows_fit} строк из тренировочного набора для корректного reshape.")
        X_train_scaled = X_train_scaled[:train_rows_fit]
        y_train_raw = y_train_raw[:train_rows_fit]
        
    # Теперь reshape безопасен
    X_train_seq = X_train_scaled.reshape((-1, SEQ_LENGTH, N_FEATURES))
    y_train_seq = y_train_raw.reshape((-1, SEQ_LENGTH)) # Меняем форму целей тоже

    # Для валидации делаем то же самое (но обычно там данных меньше, и проблема не так актуальна)
    test_rows = X_test_scaled.shape[0]
    test_rows_fit = (test_rows // SEQ_LENGTH) * SEQ_LENGTH
    if test_rows_fit < test_rows:
        print(f"   Отброшено {test_rows - test_rows_fit} строк из валидационного набора.")
        X_test_scaled = X_test_scaled[:test_rows_fit]
        y_test_raw = y_test_raw[:test_rows_fit]
        
    X_test_seq = X_test_scaled.reshape((-1, SEQ_LENGTH, N_FEATURES))
    y_test_seq = y_test_raw.reshape((-1, SEQ_LENGTH))
    
    # Поскольку у нас теперь цель для каждого из 50 шагов в окне,
    # нам нужно решить, как ее использовать.
    # Самый простой способ - брать цель только для последнего шага в окне.
    # Это соответствует нашей задаче: предсказать будущее на основе прошлого окна.
    y_train_seq_final = y_train_seq[:, -1] # Берем только последний шаг из каждого окна
    y_test_seq_final = y_test_seq[:, -1]

    print(f"Форма данных для модели (X_train): {X_train_seq.shape}")
    print(f"Форма целей для модели (y_train): {y_train_seq_final.shape}")
    
    model = build_model((SEQ_LENGTH, N_FEATURES))
    
    early_stopping = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
    
    history = model.fit(
        X_train_seq, y_train_seq_final,
        validation_data=(X_test_seq, y_test_seq_final),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stopping],
        verbose=1,
        shuffle=False
    )
    
    all_histories.append(history.history)
    fold_no += 1

# --- СОХРАНЕНИЕ РЕЗУЛЬТАТОВ ---
print("\n💾 Сохранение истории обучения...")
os.makedirs(os.path.dirname(HISTORY_SAVE_PATH), exist_ok=True)
with open(HISTORY_SAVE_PATH, 'w') as f:
    json.dump(all_histories, f)
print(f"✅ История обучения сохранена в {HISTORY_SAVE_PATH}")

# --- ФИНАЛЬНОЕ ОБУЧЕНИЕ НА ВСЕХ ДАННЫХ ---
print("\n🔄 Обучение финальной модели на всех данных...")
scaler_final = StandardScaler()
scaler_final.fit(X_raw)
X_scaled_all = scaler_final.transform(X_raw)

all_rows = X_scaled_all.shape[0]
all_rows_fit = (all_rows // SEQ_LENGTH) * SEQ_LENGTH

if all_rows_fit < all_rows:
    print(f"   Отброшено {all_rows - all_rows_fit} строк из финального набора.")
    X_scaled_all = X_scaled_all[:all_rows_fit]
    y_all_raw = y_raw[:all_rows_fit]
else:
    y_all_raw = y_raw

X_seq_all = X_scaled_all.reshape((-1, SEQ_LENGTH, N_FEATURES))
y_seq_all = y_all_raw.reshape((-1, SEQ_LENGTH))
y_seq_all_final = y_seq_all[:, -1] # Берем цель последнего шага

final_model = build_model((SEQ_LENGTH, N_FEATURES))
final_model.fit(X_seq_all, y_seq_all_final, epochs=EPOCHS-10, batch_size=BATCH_SIZE, verbose=1)

os.makedirs("models", exist_ok=True)
final_model.save(MODEL_SAVE_PATH)
joblib.dump(scaler_final, SCALER_SAVE_PATH)
print(f"\n✅ Модель сохранена в {MODEL_SAVE_PATH}")
print(f"✅ Scaler сохранен в {SCALER_SAVE_PATH}")