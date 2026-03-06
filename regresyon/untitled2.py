import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
from tensorflow.keras.utils import to_categorical

# Veri yolları
data_dir = 'C:/Users/Admin/Desktop/face/train/'  # Train dosyasının bulunduğu klasör yolu
categories = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']  # Etiketler
img_size = 48  # Resim boyutu

# Modeli yükle
model = load_model('C:/Users/Admin/Desktop/face/trainpy/emotion_detection_model.h5')

# Veri setini ve etiketleri hazırlama
def load_data():
    data = []
    labels = []

    for category in categories:
        path = os.path.join(data_dir, category)
        class_num = categories.index(category)  # Her klasör için etiket
        for img in os.listdir(path):
            try:
                img_array = cv2.imread(os.path.join(path, img), cv2.IMREAD_GRAYSCALE)
                resized_img = cv2.resize(img_array, (img_size, img_size))
                data.append(resized_img)
                labels.append(class_num)  # Etiketler
            except Exception as e:
                print(f"Hata: {e}")

    return np.array(data), np.array(labels)

# Verileri yükle
X, y = load_data()

# Verilerin normalize edilmesi
X = X / 255.0  # 0-255 aralığındaki piksel değerlerini 0-1 aralığına çekeriz

# Eğitim ve test seti olarak bölme
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Veri setinin boyutlarını düzenleme
X_train = X_train.reshape(-1, img_size, img_size, 1)
X_test = X_test.reshape(-1, img_size, img_size, 1)

# Modeli eğitme
y_train_one_hot = to_categorical(y_train, num_classes=len(categories))
y_test_one_hot = to_categorical(y_test, num_classes=len(categories))

# Model ile tahmin yapma
predictions = model.predict(X_train)

# Model çıktısını sayısal bir regresyon hedefine dönüştürme
y_train_regression = np.argmax(y_train_one_hot, axis=1)  # Kategorilerden sayısal etiketlere dönüştürme
y_test_regression = np.argmax(y_test_one_hot, axis=1)

# Regresyon modellerini tanımlama

# 1. Random Forest Regressor
rf_regressor = RandomForestRegressor(n_estimators=100, random_state=42)
rf_regressor.fit(X_train.reshape(-1, img_size * img_size), y_train_regression)

# 2. Support Vector Regressor (SVR)
svr_regressor = SVR(kernel='linear')
svr_regressor.fit(X_train.reshape(-1, img_size * img_size), y_train_regression)

# 3. Decision Tree Regressor
dt_regressor = DecisionTreeRegressor(random_state=42)
dt_regressor.fit(X_train.reshape(-1, img_size * img_size), y_train_regression)

# Test seti üzerinde tahminler
rf_predictions = rf_regressor.predict(X_test.reshape(-1, img_size * img_size))
svr_predictions = svr_regressor.predict(X_test.reshape(-1, img_size * img_size))
dt_predictions = dt_regressor.predict(X_test.reshape(-1, img_size * img_size))

# Performans değerlendirmesi
rf_mse = mean_squared_error(y_test_regression, rf_predictions)
svr_mse = mean_squared_error(y_test_regression, svr_predictions)
dt_mse = mean_squared_error(y_test_regression, dt_predictions)

print(f"Random Forest MSE: {rf_mse}")
print(f"SVR MSE: {svr_mse}")
print(f"Decision Tree MSE: {dt_mse}")

# Performansı görselleştirme
plt.figure(figsize=(12, 8))

# Random Forest Performansı
plt.subplot(1, 3, 1)
plt.plot(rf_predictions, label="Random Forest Predicted", color='r')
plt.plot(y_test_regression, label="True Labels", color='b')
plt.title("Random Forest Regressor")
plt.legend()

# SVR Performansı
plt.subplot(1, 3, 2)
plt.plot(svr_predictions, label="SVR Predicted", color='g')
plt.plot(y_test_regression, label="True Labels", color='b')
plt.title("Support Vector Regressor")
plt.legend()

# Decision Tree Performansı
plt.subplot(1, 3, 3)
plt.plot(dt_predictions, label="Decision Tree Predicted", color='orange')
plt.plot(y_test_regression, label="True Labels", color='b')
plt.title("Decision Tree Regressor")
plt.legend()

plt.tight_layout()
plt.show()
