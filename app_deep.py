import cv2
import face_recognition
import os
import pickle
from datetime import datetime

DATASET_PATH = "dataset"
ENCODINGS_FILE = "encodings.pkl"

# ------------------ GENERATE ENCODINGS ------------------

def generate_encodings():
    known_encodings = []
    known_names = []

    print("Generating encodings...")

    for student in os.listdir(DATASET_PATH):
        student_path = os.path.join(DATASET_PATH, student)

        if not os.path.isdir(student_path):
            continue

        for img_name in os.listdir(student_path):
            img_path = os.path.join(student_path, img_name)
            image = face_recognition.load_image_file(img_path)

            encodings = face_recognition.face_encodings(image)

            if encodings:
                known_encodings.append(encodings[0])
                known_names.append(student)

    data = {"encodings": known_encodings, "names": known_names}

    with open(ENCODINGS_FILE, "wb") as f:
        pickle.dump(data, f)

    print("Encodings saved.")


# ------------------ START AI ATTENDANCE ------------------

def start_ai_attendance():
    print("Loading encodings...")

    with open(ENCODINGS_FILE, "rb") as f:
        data = pickle.load(f)

    known_encodings = data["encodings"]
    known_names = data["names"]

    cam = cv2.VideoCapture(0)

    previous_positions = {}
    present_students = set()
    session_start_time = {}

    print("AI Deep Attendance Started")

    while True:
        ret, frame = cam.read()
        if not ret:
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        face_locations = face_recognition.face_locations(rgb)
        face_encodings = face_recognition.face_encodings(rgb, face_locations)

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):

            matches = face_recognition.compare_faces(
                known_encodings, face_encoding, tolerance=0.45
            )

            face_distances = face_recognition.face_distance(
                known_encodings, face_encoding
            )

            name = "Unknown"

            if True in matches:
                best_match_index = face_distances.argmin()
                name = known_names[best_match_index]

                center_x = (left + right) // 2

                if name not in previous_positions:
                    previous_positions[name] = center_x
                else:
                    previous_x = previous_positions[name]

                    # --------- ENTER (Right Movement) ----------
                    if center_x > previous_x + 20:
                        if name not in present_students:
                            present_students.add(name)
                            session_start_time[name] = datetime.now()
                            print(f"{name} ENTERED - Marked Present")

                    # --------- EXIT (Left Movement) ----------
                    elif center_x < previous_x - 20:
                        if name in present_students:
                            present_students.remove(name)
                            session_time = datetime.now() - session_start_time[name]
                            minutes = session_time.seconds / 60
                            print(f"{name} EXITED - Duration: {round(minutes,1)} mins")

                    previous_positions[name] = center_x

                cv2.rectangle(frame, (left, top), (right, bottom), (0,255,0), 2)
                cv2.putText(frame, name,
                            (left, top-10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0,255,0), 2)

        cv2.putText(frame,
                    f"Currently Inside: {len(present_students)}",
                    (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255,0,0),
                    2)

        cv2.putText(frame,
                    "Press Q to Stop",
                    (10,60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0,0,255),
                    2)

        cv2.imshow("Deep AI Attendance - Direction Based", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()
    print("Session Ended")


# ------------------ MAIN ------------------

if __name__ == "__main__":

    if not os.path.exists(ENCODINGS_FILE):
        generate_encodings()

    start_ai_attendance()