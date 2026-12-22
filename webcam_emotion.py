
import cv2
import torch

from model import EmotionCNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ckpt = torch.load("emotion_cnn.pth", map_location=device)
classes = ckpt["classes"]
model = EmotionCNN(num_classes=len(classes)).to(device)
model.load_state_dict(ckpt["state_dict"])
model.eval()

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Webcam nahi khuli. Camera index 0 ki jagah 1 try karo.")

while True:
    ok, frame = cap.read()
    if not ok:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(60, 60))

    for (x, y, w, h) in faces:
        roi = cv2.resize(gray[y:y + h, x:x + w], (48, 48))        # crop + resize to 48x48
        t = torch.from_numpy(roi).float().div(255.0)              # same preprocessing as training
        t = ((t - 0.5) / 0.5).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(t), dim=1)[0]
        conf, idx = probs.max(0)
        label = f"{classes[idx.item()]} {conf.item() * 100:.0f}%"
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow("Emotion Detector (q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()