import threading
import pickle
import time
import cv2
import mediapipe as mp
import numpy as np
import pyttsx3

model_dict = pickle.load(open('./model.p', 'rb'))
model = model_dict['model']
cap = cv2.VideoCapture(2)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

build_mode = False  

labels_dict = {
    0:'A',1:'B',2:'C',3:'D',4:'E',5:'F',6:'G',7:'H',8:'I',
    9:'SPACE', 10:'BACK', 11:'ENTER', 12:'ESC'
}

last_prediction_time = 0
prediction_delay = 1  # seconds
last_character = ""
sentence = ""

def speak_async(text):
    def run_tts(t):
        engine = pyttsx3.init()
        engine.setProperty('rate', 170)
        engine.setProperty('volume', 1.0)
        engine.say(t)
        engine.runAndWait()
        engine.stop()
    threading.Thread(target=run_tts, args=(text,), daemon=True).start()

print("\n  System Started. Ready to Detect Hand Signs!\n")

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    H, W, _ = frame.shape
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)
    predicted_character = ""  

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style())

        if time.time() - last_prediction_time > prediction_delay:

            for hand_landmarks in results.multi_hand_landmarks:
                x_ = [lm.x for lm in hand_landmarks.landmark]
                y_ = [lm.y for lm in hand_landmarks.landmark]

                x_min = min(x_)
                y_min = min(y_)

                data_aux = [(lm.x - x_min, lm.y - y_min) for lm in hand_landmarks.landmark]
                data_aux = np.array(data_aux).flatten()

            x1 = int(min(x_) * W) - 10
            y1 = int(min(y_) * H) - 10
            x2 = int(max(x_) * W) + 10
            y2 = int(max(y_) * H) + 10

            prediction = model.predict([data_aux])
            predicted_character = labels_dict[int(prediction[0])]
            print(f" Detected: {predicted_character}")

            if build_mode:

                if predicted_character == "SPACE":
                    if last_character != "SPACE": 
                        sentence += " "
                        print(f" Space Added. Sentence: {sentence}")
                    last_character = "SPACE"

                elif predicted_character == "BACK":
                    sentence = sentence[:-1]
                    print(f" last character Removed. Sentence: {sentence}")

                elif predicted_character == "ENTER":
                    if last_character != "ENTER": 
                        if sentence.strip() != "":
                            print(f" Speaking Sentence: {sentence.strip()}")
                            speak_async(sentence.strip())
                    last_character = "ENTER"

                elif predicted_character == "ESC":
                    last_character = ""
                    print(" ESC allowing repeats")

                else:
                    if predicted_character != last_character:
                        sentence += predicted_character
                        last_character = predicted_character
                        print(f" Sentence Updated: {sentence}")

            else:
                # Letter only mode
                last_character = predicted_character
                print(f" Letter-Only Mode Showing: {predicted_character}")

            last_prediction_time = time.time()

            #   Draw bounding box + predicted character
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,0,0), 4)
            cv2.putText(frame, predicted_character, (x1, y1 - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,0,0), 3)
    
    cv2.putText(frame, "Sentence: " + sentence, (20, H - 60),cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
    mode_text = "MODE: Sentence BUILDING" if build_mode else "MODE: LETTER ONLY"
    cv2.putText(frame, mode_text, (20, 40),cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,0), 3)
    cv2.imshow("frame", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('c'):
        build_mode = not build_mode
        print("\n MODE CHANGED →", "Sentence BUILDING" if build_mode else "LETTER ONLY", "\n")

    if key == 27:  
        print("\n Exiting Program...\n")
        break

cap.release()
cv2.destroyAllWindows()