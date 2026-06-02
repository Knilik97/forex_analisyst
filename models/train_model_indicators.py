import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
import joblib
import os
import json

# --- НАСТРОЙКИ ---
INPUT_FILE = "ready_for_training_USDCAD_H1.csv"
MODEL_SAVE_PATH = "models/usdcad_h1_lstm_attention.h5"
SCALER_SAVE_PATH = "models/scaler_usdcad_h1.pkl"
HISTORY_SAVE_PATH = "models/training_history.json"
SEQ_LENGTH = 50
N_SPLITS = 5
BATCH_SIZE = 64
EPOCHS = 50
# ------------------

print("🚀 Запуск обучения модели LSTM с Attention...")

# --- ЗАГРУЗКА ДАННЫХ ---
try:
    df = pd.read_csv(INPUT_FILE)
    print(f"✅ Данные для обучения загружены. Форма: {df.shape}")
except FileNotFoundError:
    print(f"❌ Ошибка: Файл {INPUT_FILE} не найден.")
    print("Сначала нужно запустить label_creation.py")
    exit()


# --- АРХИТЕКТУРА МОДЕЛИ С ВНИМАНИЕМ ---
class SelfAttention(tf.keras.layers.Layer):
    def __init__(self, return_sequences=True, **kwargs):
        super(SelfAttention, self).__init__(**kwargs)
        self.return_sequences = return_sequences

    def build(self, input_shape):
        feature_dim = input_shape[2]
        self.WQ = self.add_weight(shape=(feature_dim, feature_dim),
                                  initializer='glorot_uniform',
                                  trainable=True,
                                  name='WQ')
        self.WK = self.add_weight(shape=(feature_dim, feature_dim),
                                  initializer='glorot_uniform',
                                  trainable=True,
                                  name='WK')
        self.WV = self.add_weight(shape=(feature_dim, feature_dim),
                                  initializer='glorot_uniform',
                                  trainable=True,
                                  name='WV')
        super(SelfAttention, self).build(input_shape)

    def call(self, inputs):
        query = tf.matmul(inputs, self.WQ)
        key = tf.matmul(inputs, self.WK)
        value = tf.matmul(inputs, self.WV)

        attention_scores = tf.matmul(query, key, transpose_b=True)
        attention_scores = attention_scores / tf.sqrt(tf.cast(tf.shape(inputs)[2], tf.float32))
        attention_weights = tf.nn.softmax(attention_scores, axis=-1)

        context_vector = tf.matmul(attention_weights, value)
        return context_vector

def build_model(input_shape):
    inputs = Input(shape=input_shape) # Форма: (seq_length, num_features)
    
    # Основной блок LSTM. Возврат последовательностей для Attention.
    lstm_1 = LSTM(128, return_sequences=True)(inputs) # Увеличили до 128
    lstm_2 = LSTM(64, return_sequences=True)(lstm_1) # Добавили второй слой
    lstm_out = Dropout(0.3)(lstm_2) # Чуть больше Dropout для регуляризации
    
    # Блок Self-Attention: фокусируемся на важных шагах в последовательности
    attention_output = SelfAttention(return_sequences=True)(lstm_out)
    
    # Объединяем выход LSTM и выход Attention (сложение - классический подход)
    combined = tf.keras.layers.add([lstm_out, attention_output])
    
    # Сводим последовательность к вектору для финального решения
    pooled_output = tf.keras.layers.GlobalAveragePooling1D()(combined)
    
    # Финальные слои для классификации
    dense = Dense(32, activation='relu')(pooled_output)
    dense = Dropout(0.2)(dense)
    
    # Выходной слой: один нейрон с сигмоидой для бинарной классификации (вверх/вниз)
    outputs = Dense(1, activation='sigmoid')(dense)
    
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    model.summary()
    return model

# --- ФУНКЦИЯ ДЛЯ СОЗДАНИЯ ПОСЛЕДОВАТЕЛЬНОСТЕЙ (ОКОН) ---
def create_sequences(X, y, seq_length):
    Xs, ys = [], []
    for i in range(len(X) - seq_length):
        Xs.append(X[i:i+seq_length])
        ys.append(y[i+seq_length])
    return np.array(Xs), np.array(ys)


# --- ПОДГОТОВКА ДАННЫХ И ОБУЧЕНИЕ ---
# --- ИСПРАВЛЕНИЕ: Исключаем колонку 'time' здесь ---
df_features_for_scaling = df.drop('target', axis=1).drop('time', axis=1) # Исключаем 'time'
X_raw = df_features_for_scaling.values
y_raw = df['target'].values

tscv = TimeSeriesSplit(n_splits=N_SPLITS)
fold_no = 1
all_histories = []

for train_index, test_index in tscv.split(X_raw):
    print(f"\n===== FOLD {fold_no}/{N_SPLITS} =====")
    
    X_train_raw, X_test_raw = X_raw[train_index], X_raw[test_index]
    y_train_raw, y_test_raw = y_raw[train_index], y_raw[test_index]
    
    scaler = StandardScaler()
    scaler.fit(X_train_raw) # Теперь здесь только числа
    X_train_scaled = scaler.transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)
    
    # Создаем последовательности (окна) для LSTM
    X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train_raw, SEQ_LENGTH)
    X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test_raw, SEQ_LENGTH)
    
    print(f"Форма данных после создания окон (X_train): {X_train_seq.shape}")
    
    model = build_model((SEQ_LENGTH, X_train_seq.shape[2]))
    
    early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    
    history = model.fit(
        X_train_seq, y_train_seq,
        validation_data=(X_test_seq, y_test_seq),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stopping],
        verbose=1,
        shuffle=False # Нельзя перемешивать временные ряды!
    )
    
    all_histories.append(history.history)
    fold_no += 1

# --- СОХРАНЕНИЕ РЕЗУЛЬТАТОВ ---
print("\n💾 Сохранение истории обучения...")
os.makedirs(os.path.dirname(HISTORY_SAVE_PATH), exist_ok=True)
with open(HISTORY_SAVE_PATH, 'w') as f:
    json.dump(all_histories, f)
print(f"✅ История обучения сохранена в {HISTORY_SAVE_PATH}")

# Обучаем финальную модель на ВСЕХ данных для сохранения и торговли
print("\n🔄 Обучение финальной модели на всех данных...")
scaler_final = StandardScaler()
scaler_final.fit(X_raw) # Обучаем на всех данных без 'time'
X_scaled_all = scaler_final.transform(X_raw)
X_seq_all, y_seq_all = create_sequences(X_scaled_all, y_raw, SEQ_LENGTH)

final_model = build_model((SEQ_LENGTH, X_seq_all.shape[2]))
final_model.fit(X_seq_all, y_seq_all, epochs=EPOCHS-10, batch_size=BATCH_SIZE, verbose=1)

os.makedirs("models", exist_ok=True)
final_model.save(MODEL_SAVE_PATH)
joblib.dump(scaler_final, SCALER_SAVE_PATH)
print(f"\n✅ Модель сохранена в {MODEL_SAVE_PATH}")
print(f"✅ Scaler сохранен в {SCALER_SAVE_PATH}")