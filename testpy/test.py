import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical  # Burayı ekleyin
import matplotlib.pyplot as plt

# Modeli yükle
model = load_model('C:/Users/Admin/Desktop/face/trainpy/emotion_detection_model.h5')  # Eğitilmiş model dosyasının yolu

# Test veri yolu
test_data_dir = 'C:/Users/Admin/Desktop/face/test/'  # Test klasörünün yolu
categories = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']  # Etiketler

# Test veri setini yükleme
def load_test_data():
    test_data = []
    test_labels = []

    for category in categories:
        path = os.path.join(test_data_dir, category)
        class_num = categories.index(category)  # Her klasör için etiket
        for img in os.listdir(path):
            try:
                img_array = cv2.imread(os.path.join(path, img), cv2.IMREAD_GRAYSCALE)
                resized_img = cv2.resize(img_array, (48, 48))  # FER-2013'deki boyut
                test_data.append(resized_img)
                test_labels.append(class_num)
            except Exception as e:
                print(f"Hata: {e}")

    return np.array(test_data), np.array(test_labels)

# Test verilerini yükle
X_test, y_test = load_test_data()

# Verilerin normalize edilmesi
X_test = X_test / 255.0

# Test verilerinin boyutlarını düzenleme
X_test = X_test.reshape(-1, 48, 48, 1)

# Model ile tahmin yapma
predictions = model.predict(X_test)

# En yüksek olasılığa sahip sınıfı bulma
predicted_classes = np.argmax(predictions, axis=1)

# Gerçek etiketleri one-hot encoding'den geri çevirme
# Bu kısım aslında gereksiz çünkü y_test zaten sayısal etiketler içeriyor
# Ancak aşağıda gerçek etiketlerin sınıf numaralarını kullanarak doğrudan karşılaştırma yapılabilir
# y_test_classes = np.argmax(to_categorical(y_test, num_classes=len(categories)), axis=1)

# Başarı oranını hesaplama
accuracy = np.mean(predicted_classes == y_test)
print(f"Modelin Doğruluğu: {accuracy * 100:.2f}%")

# İlk birkaç tahmini görselleştirme
def visualize_predictions(images, true_labels, predicted_labels):
    plt.figure(figsize=(12, 8))
    for i in range(10):  # İlk 10 örneği göster
        plt.subplot(2, 5, i + 1)
        plt.imshow(images[i].reshape(48, 48), cmap='gray')
        plt.title(f"Gerçek: {categories[true_labels[i]]}\nTahmin: {categories[predicted_labels[i]]}")
        plt.axis('off')
    plt.tight_layout()
    plt.show()

# İlk 10 tahmini görselleştir
visualize_predictions(X_test, y_test, predicted_classes)
