import cv2
import numpy as np
from tensorflow.keras.models import load_model
import tkinter as tk
from tkinter import Label, Button
from PIL import Image, ImageTk

class EmotionDetectionApp:
    def __init__(self, master):
        self.master = master
        self.master.title("Yüz İfadesi Tanıma")
        
        self.model = load_model('C:/Users/Admin/Desktop/face/trainpy/emotion_detection_model.h5')
        self.categories = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
        
        self.video_source = 0
        self.vid = cv2.VideoCapture(self.video_source)
        
        self.label = Label(master)
        self.label.pack()
        
        self.btn_start = Button(master, text="Kamerayı Aç", command=self.start_camera)
        self.btn_start.pack()

        self.btn_stop = Button(master, text="Kamerayı Kapat", command=self.stop_camera)
        self.btn_stop.pack()

    def start_camera(self):
        self.update()

    def stop_camera(self):
        self.vid.release()
        self.master.quit()

    def update(self):
        ret, frame = self.vid.read()
        if ret:
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=5)

            for (x, y, w, h) in faces:
                face_roi = gray_frame[y:y+h, x:x+w]
                resized_face = cv2.resize(face_roi, (48, 48))
                normalized_face = resized_face / 255.0
                reshaped_face = normalized_face.reshape(-1, 48, 48, 1)

                predictions = self.model.predict(reshaped_face)
                predicted_class = np.argmax(predictions, axis=1)[0]
                emotion_text = self.categories[predicted_class]

                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                cv2.putText(frame, emotion_text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame)
            imgtk = ImageTk.PhotoImage(image=img)
            self.label.imgtk = imgtk
            self.label.configure(image=imgtk)

        self.label.after(10, self.update)

# Tkinter uygulamasını başlat
root = tk.Tk()
app = EmotionDetectionApp(root)
root.mainloop()
