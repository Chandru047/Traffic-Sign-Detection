import cv2

# Open the default camera (usually the built-in camera)
cap = cv2.VideoCapture(0)

# Check if the camera is opened successfully
if not cap.isOpened():
    print("Camera not opened!")
    exit()

while True:
    # Capture frame-by-frame
    ret, frame = cap.read()

    # If the frame was read correctly, ret will be True
    if ret:
        # Display the frame
        cv2.imshow('Camera Feed', frame)

        # Break the loop when 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    else:
        print("Error reading frame!")

# Release the camera when done
cap.release()
cv2.destroyAllWindows()
