# test_webcam.py
import cv2
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open webcam")
    exit()
print("Webcam opened. Press 'q' to quit.")
while True:
    ret, frame = cap.read()
    if not ret:
        print("Frame read failed")
        break
    cv2.putText(frame, "Webcam OK - Press q to quit", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
    cv2.imshow("Webcam Test", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
