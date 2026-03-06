# Yüz İfadesi Analiz Sistemi

Gerçek zamanlı yüz ifadesi tanıma ve analiz sistemi. Derin öğrenme ve makine öğrenmesi algoritmaları kullanarak yüz ifadelerini tespit eder ve sınıflandırır.

## Özellikler

- 🎥 Gerçek zamanlı kamera ile yüz ifadesi tespiti
- 🧠 7 farklı duygu durumu tanıma (kızgın, iğrenme, korku, mutlu, nötr, üzgün, şaşkın)
- 📊 Regresyon modelleri ile performans analizi
- 🖥️ Kullanıcı dostu Tkinter arayüzü

## Teknolojiler

- Python 3.x
- TensorFlow/Keras
- OpenCV
- scikit-learn
- NumPy
- Tkinter
- PIL

## Kurulum

```bash
pip install tensorflow opencv-python numpy scikit-learn matplotlib pillow
```

## Kullanım

### Kamera Uygulaması
```bash
python kameratest/camface.py
```

### Regresyon Analizi
```bash
python regresyon/untitled2.py
```

## Proje Yapısı

```
├── kameratest/
│   └── camface.py          # Gerçek zamanlı kamera uygulaması
├── regresyon/
│   └── untitled2.py        # Regresyon modelleri ve analiz
└── README.md
```

## Model

Proje, önceden eğitilmiş bir CNN modeli kullanır. Model 48x48 piksel gri tonlamalı yüz görüntüleri üzerinde eğitilmiştir.

## Duygu Kategorileri

1. Angry (Kızgın)
2. Disgust (İğrenme)
3. Fear (Korku)
4. Happy (Mutlu)
5. Neutral (Nötr)
6. Sad (Üzgün)
7. Surprise (Şaşkın)

## Notlar

- Model dosyası (.h5) ve veri setleri boyut nedeniyle repository'e dahil edilmemiştir
- Kamera uygulaması için webcam erişimi gereklidir
- Regresyon analizi için eğitim verisi gereklidir

## Lisans

MIT
