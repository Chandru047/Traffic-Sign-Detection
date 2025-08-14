# Import necessary libraries
import numpy as np
import cv2
import pickle
import serial
import time
import argparse

# Configuration Constants
FRAME_WIDTH = 320
FRAME_HEIGHT = 240
BRIGHTNESS = 180
FONT = cv2.FONT_HERSHEY_SIMPLEX
MODEL_PATH = "model_trained.p"
PREDICTION_THRESHOLD = 0.75
INPUT_SHAPE = (32, 32)

CLASS_NAMES = {
    0: 'Speed Limit 20 km/h', 1: 'Speed Limit 30 km/h', 2: 'Speed Limit 50 km/h',
    3: 'Speed Limit 60 km/h', 4: 'Speed Limit 70 km/h', 5: 'Speed Limit 80 km/h',
    6: 'End of Speed Limit 80 km/h', 7: 'Speed Limit 100 km/h', 8: 'Speed Limit 120 km/h',
    9: 'No passing', 10: 'No passing for vechiles over 3.5 metric tons',
    11: 'Right-of-way at the next intersection', 12: 'Priority road', 13: 'Yield',
    14: 'Stop', 15: 'No vechiles', 16: 'Vechiles over 3.5 metric tons prohibited',
    17: 'No entry', 18: 'General caution', 19: 'Dangerous curve to the left',
    20: 'Dangerous curve to the right', 21: 'Double curve', 22: 'Bumpy road',
    23: 'Slippery road', 24: 'Road narrows on the right', 25: 'Road work',
    26: 'Traffic signals', 27: 'Pedestrians', 28: 'Children crossing',
    29: 'Bicycles crossing', 30: 'Beware of ice/snow', 31: 'Wild animals crossing',
    32: 'End of all speed and passing limits', 33: 'Turn right ahead',
    34: 'Turn left ahead', 35: 'Ahead only', 36: 'Go straight or right',
    37: 'Go straight or left', 38: 'Keep right', 39: 'Keep left',
    40: 'Roundabout mandatory', 41: 'End of no passing',
    42: 'End of no passing by vechiles over 3.5 metric tons'
}

def initialize_camera():
    """Initializes and configures the video camera."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return None
    cap.set(3, FRAME_WIDTH)
    cap.set(4, FRAME_HEIGHT)
    cap.set(10, BRIGHTNESS)
    return cap

def load_model(path):
    """Loads the trained model from a pickle file."""
    try:
        with open(path, "rb") as f:
            model = pickle.load(f)
        return model
    except FileNotFoundError:
        print(f"Error: Model file not found at {path}")
        return None

def initialize_serial(port, baud_rate=9600):
    """Initializes serial communication with Arduino."""
    try:
        arduino = serial.Serial(port, baud_rate)
        print(f"Connected to Arduino on {port}")
        arduino.write(b'S40')  # Set initial motor speed
        return arduino
    except serial.SerialException:
        print(f"Error: Could not connect to Arduino on {port}. Running without Arduino.")
        return None

def preprocess_image(img):
    """Preprocesses the image for model prediction."""
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_equalized = cv2.equalizeHist(img_gray)
    img_normalized = img_equalized / 255.0
    img_resized = cv2.resize(img_normalized, INPUT_SHAPE)
    img_reshaped = img_resized.reshape(1, *INPUT_SHAPE, 1)
    return img_reshaped

def get_class_name(class_no):
    """Returns the class name for a given class number."""
    return CLASS_NAMES.get(class_no, "Unknown Sign")

def predict_sign(model, img):
    """Predicts the traffic sign from an image."""
    processed_img = preprocess_image(img)
    predictions = model.predict(processed_img)
    probability_value = np.max(predictions)

    if probability_value > PREDICTION_THRESHOLD:
        class_index = np.argmax(predictions)
        return get_class_name(class_index)
    return None

def main(com_port):
    """Main function to run the traffic sign detection."""
    cap = initialize_camera()
    model = load_model(MODEL_PATH)
    arduino = initialize_serial(com_port)

    if not cap or not model:
        return

    try:
        while True:
            success, img_original = cap.read()
            if not success:
                print("Error: Failed to read frame from camera.")
                break

            detected_sign = predict_sign(model, img_original)

            if detected_sign:
                print(f"Detected Sign: {detected_sign}")
                cv2.putText(img_original, detected_sign, (50, 50), FONT, 0.75, (0, 0, 255), 2, cv2.LINE_AA)
                
                if arduino:
                    if "Speed Limit" in detected_sign:
                        try:
                            speed = int(detected_sign.split()[-2])
                            arduino.write(f'S{speed}'.encode())
                        except (IndexError, ValueError):
                            print("Could not parse speed from sign.")
                    else:
                        # You can define other commands for other signs if needed
                        pass

            cv2.imshow("Result", img_original)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if arduino:
            arduino.close()
            print("Arduino connection closed.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Traffic Sign Detection")
    parser.add_argument('--com', type=str, default='COM9', help='COM port for Arduino connection.')
    args = parser.parse_args()
    main(args.com)
