import cv2
from ultralytics import YOLO

# Load lightweight YOLO model
# IMPORTANT: Use a model trained to detect QR codes
# If you don't have one, you'll need a custom-trained model

model = YOLO("yolov8n.pt")
#model = YOLO("best.pt")   # Replace with your QR-trained model

# Open camera
cap = cv2.VideoCapture(0)

# OpenCV QR decoder
qr_decoder = cv2.QRCodeDetector()

last_detected_value = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize for better performance on Pi 5
    frame = cv2.resize(frame, (640, 480))

    # Run YOLO inference (small image size for speed)
    results = model(frame, imgsz=320, verbose=False)

    for result in results:
        for box in result.boxes:

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Draw GREEN bounding box from YOLO
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Crop detected region
            qr_crop = frame[y1:y2, x1:x2]

            # Decode using OpenCV
            data, bbox, _ = qr_decoder.detectAndDecode(qr_crop)

            if data:
                # Only print if new value
                if data != last_detected_value:
                    print("New QR detected:", data)
                    last_detected_value = data

                # Display decoded text above box
                cv2.putText(frame,
                            data,
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 0),
                            2)

    cv2.imshow("YOLO QR Scanner", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()