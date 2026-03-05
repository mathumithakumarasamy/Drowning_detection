# ================= IMPORT LIBRARIES =================
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from pygame import mixer

# ================= INITIALIZE SOUND =================
mixer.init()
alarm = mixer.Sound("alarm.wav")

# ================= LOAD TRAINED MODEL =================
model = load_model("trained_model.h5")

# ================= CLASS LABELS =================
# ⚠ Change order if your class_indices are reversed
classes = ["Drowning", "Non Drowning"]

# ================= OPEN VIDEO =================
# For video file:
cap = cv2.VideoCapture("video.mp4")

# For webcam use this instead:
# cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error opening video")
    exit()

alert_counter = 0

# ================= START DETECTION =================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize frame
    img = cv2.resize(frame, (224, 224))

    # Convert to array & normalize
    img = img.astype("float32") / 255.0

    # Expand dimensions
    img = np.expand_dims(img, axis=0)

    # Predict
    prediction = model.predict(img, verbose=0)
    class_index = np.argmax(prediction)
    confidence = np.max(prediction)

    result = classes[class_index]

    # Display text
    text = f"{result} ({confidence*100:.2f}%)"

    if result == "Drowning":
        color = (0, 0, 255)   # Red
    else:
        color = (0, 255, 0)   # Green

    cv2.putText(frame, text, (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, color, 2)

    cv2.imshow("Drowning Detection", frame)

    # ================= ALERT LOGIC =================
    if result == "Drowning" and confidence > 0.80:
        alert_counter += 1
        if alert_counter >= 20:  # 20 continuous frames
            alarm.play()
    else:
        alert_counter = 0
        alarm.stop()

    # Press Q to quit
    if cv2.waitKey(25) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
