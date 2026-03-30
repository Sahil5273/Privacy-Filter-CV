import cv2

# Step 1: Load the built-in face detection tool from OpenCV
# This uses a Haar Cascade, which is a pre-trained model for finding faces.
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Step 2: Turn on the webcam (0 is usually the default laptop camera)
cap = cv2.VideoCapture(0)

print("Press 'q' to quit the program.")

while True:
    # Read the current frame from the camera
    success, frame = cap.read()
    if not success:
        print("Could not read from camera.")
        break

    # Convert the color image to grayscale. 
    # The face detector works much faster on black-and-white images.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Step 3: Find faces in the image
    # This returns a list of rectangles where faces are located (x, y, width, height)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    # Step 4: Loop through every face found and blur it
    for (x, y, w, h) in faces:
        # Cut out just the face area from the picture
        face_area = frame[y:y+h, x:x+w]
        
        # Apply a heavy Gaussian Blur to that area
        # The numbers (99, 99) make the blur very strong so the face is hidden
        blurred_face = cv2.GaussianBlur(face_area, (99, 99), 30)
        
        # Put the blurred face back into the main video frame
        frame[y:y+h, x:x+w] = blurred_face

    # Step 5: Show the final video frame on the screen
    cv2.imshow('Instant Privacy Filter', frame)

    # Wait for the user to press the 'q' key to stop the program
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up and turn off the camera when done
cap.release()
cv2.destroyAllWindows()