import cv2
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolov8n.pt")

# Open webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # Better for Windows

if not cap.isOpened():
    print("Error: Cannot open webcam.")
    exit()

print("Webcam started. Press 'Q' to quit.")

while True:
    # Read a frame
    ret, frame = cap.read()

    if not ret:
        print("Failed to read frame.")
        break

    # Detect objects
    results = model(frame)

    # Draw bounding boxes
    annotated_frame = results[0].plot()

    # Show webcam window
    cv2.imshow("YOLOv8 Object Detection", annotated_frame)

    # Exit when Q is pressed
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()