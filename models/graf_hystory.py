import json
import matplotlib.pyplot as plt

# --- НАСТРОЙКИ ---
HISTORY_FILE = "models/training_history.json"
# ------------------

print("📈 Загрузка истории обучения и построение графиков...")

try:
    with open(HISTORY_FILE, 'r') as f:
        history_data = json.load(f)
except FileNotFoundError:
    print(f"❌ Ошибка: Файл с историей {HISTORY_FILE} не найден.")
    print("Сначала нужно запустить train_model.py")
    exit()

# Мы возьмем историю из последнего фолда для наглядности
history = history_data[-1]

plt.figure(figsize=(12, 6))

# График функции потерь (Loss)
plt.subplot(1, 2, 1)
plt.plot(history['loss'], label='Train Loss')
plt.plot(history['val_loss'], label='Validation Loss')
plt.title('Loss over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

# График точности (Accuracy)
plt.subplot(1, 2, 2)
plt.plot(history['accuracy'], label='Train Accuracy')
plt.plot(history['val_accuracy'], label='Validation Accuracy')
plt.title('Accuracy over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()