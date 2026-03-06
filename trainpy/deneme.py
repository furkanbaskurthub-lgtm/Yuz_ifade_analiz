import os
import cv2
import numpy as np
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Veri yolları
data_dir = 'C:/Users/Admin/Desktop/face/train/'  # Train dosyasının bulunduğu klasör yolu
categories = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']  # Etiketler

# Veri setini ve etiketleri hazırlama
img_size = 48  # FER-2013 veri setinde resimler 48x48 boyutunda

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
                labels.append(class_num)
            except Exception as e:
                print(f"Hata: {e}")

    return np.array(data), np.array(labels)

# Verileri yükle
X, y = load_data()

# Verilerin normalize edilmesi
X = X / 255.0  # 0-255 aralığındaki piksel değerlerini 0-1 aralığına çekeriz

# Etiketlerin one-hot encoding'e çevrilmesi
y = to_categorical(y, num_classes=len(categories))

# Eğitim ve test seti olarak bölme
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Veri setinin boyutlarını düzenleme
X_train = X_train.reshape(-1, img_size, img_size, 1)
X_test = X_test.reshape(-1, img_size, img_size, 1)

# CNN modelini oluşturma
model = Sequential()

# 1. Katman: Convolutional layer + Pooling
model.add(Conv2D(64, (3, 3), activation='relu', input_shape=(img_size, img_size, 1)))
model.add(MaxPooling2D(pool_size=(2, 2)))

# 2. Katman: Convolutional layer + Pooling
model.add(Conv2D(128, (3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

# 3. Katman: Convolutional layer + Pooling
model.add(Conv2D(256, (3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

# Flatten layer (verileri tam bağlanmış katman için düzleştirme)
model.add(Flatten())

# Fully connected layer (tam bağlanmış katman)
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.5))

# Çıkış katmanı (7 sınıf: angry, disgust, fear, happy, etc.)
model.add(Dense(len(categories), activation='softmax'))

# Modeli derleme
model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])

# Modeli eğitme
history = model.fit(X_train, y_train, epochs=30, validation_data=(X_test, y_test), batch_size=64)

# Eğitimin sonuçlarını görselleştirme
plt.plot(history.history['accuracy'], label='Eğitim Başarısı')
plt.plot(history.history['val_accuracy'], label='Doğrulama Başarısı')
plt.xlabel('Epoch')
plt.ylabel('Başarım')
plt.legend(loc='lower right')
plt.show()

# Modeli kaydetme
model.save('emotion_detection_model.h5')
