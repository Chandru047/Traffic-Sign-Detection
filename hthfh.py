import serial
import time

# Establish serial connection
ser = serial.Serial('COM8', 9600)  # Replace 'COM3' with your Arduino's serial port


def set_speed_limit(zone):
    ser.write(zone.encode() + b'\n')  # Send the command to Arduino


while True:
    print("Select a speed limit:")
    print("1. School Zone")
    print("2. College Zone")
    print("3. Normal Zone")
    print("0. Exit")

    choice = input("Enter your choice: ")

    if choice == "1":
        set_speed_limit("school_zone")
    elif choice == "2":
        set_speed_limit("college_zone")
    elif choice == "3":
        set_speed_limit("normal_zone")
    elif choice == "0":
        break
    else:
        print("Invalid choice. Please enter a valid option.")

    time.sleep(2)  # Optional delay

# Close the serial connection
ser.close()
