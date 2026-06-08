from flask import Flask, render_template, request, redirect, session, flash
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from datetime import datetime
import cv2
import os
import numpy as np
import threading

app = Flask(__name__)
app.secret_key = "college_ai_secret"

app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///database.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["UPLOAD_FOLDER"] = "static/uploads"

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

db = SQLAlchemy(app)

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), unique=True)
    password = db.Column(db.String(200))
    role = db.Column(db.String(20))

class Attendance(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    roll_no = db.Column(db.String(50))
    date = db.Column(db.String(20))
    in_time = db.Column(db.String(20))
    out_time = db.Column(db.String(20))
    total_minutes = db.Column(db.Float, default=0.0)

class Permission(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    roll_no = db.Column(db.String(50))
    filename = db.Column(db.String(200))
    status = db.Column(db.String(20), default="Pending")
    date_submitted = db.Column(db.String(20))

with app.app_context():
    db.create_all()

    if not User.query.filter_by(username="teacher1").first():
        db.session.add(User(
            username="teacher1",
            password=generate_password_hash("srivasavi"),
            role="teacher"
        ))

    if not User.query.filter_by(username="cse-hod-1").first():
        db.session.add(User(
            username="cse-hod-1",
            password=generate_password_hash("srivasavi"),
            role="teacher"
        ))

    if not User.query.filter_by(username="cst-301").first():
        db.session.add(User(
            username="cst-301",
            password=generate_password_hash("srivasavi"),
            role="class"
        ))

    db.session.commit()

def capture_faces(roll_no):
    path = os.path.join("dataset", roll_no)
    os.makedirs(path, exist_ok=True)

    cam = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    count = 0

    while True:
        ret, frame = cam.read()
        if not ret:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]
            cv2.imwrite(f"{path}/{count}.jpg", face)
            count += 1
            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

        cv2.imshow("Capture Faces - Press Q", frame)

        if cv2.waitKey(1) & 0xFF == ord('q') or count >= 50:
            break

    cam.release()
    cv2.destroyAllWindows()

def train_model():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    faces = []
    labels = []
    label_map = {}
    label_id = 0

    if not os.path.exists("dataset"):
        return None

    for student in os.listdir("dataset"):
        student_path = os.path.join("dataset", student)
        if not os.path.isdir(student_path):
            continue

        label_map[label_id] = student

        for img in os.listdir(student_path):
            gray = cv2.imread(os.path.join(student_path, img), cv2.IMREAD_GRAYSCALE)
            if gray is not None:
                faces.append(gray)
                labels.append(label_id)

        label_id += 1

    if len(faces) == 0:
        return None

    recognizer.train(faces, np.array(labels))
    recognizer.save("trainer.yml")
    return label_map

def start_ai():
    label_map = train_model()
    if label_map is None:
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read("trainer.yml")

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    cam = cv2.VideoCapture(0)

    student_sessions = {}
    buffer_time = 10 

    while True:
        ret, frame = cam.read()
        if not ret:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        current_time = datetime.now()
        detected_rolls = []

        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]

            try:
                label, confidence = recognizer.predict(face)
            except:
                continue

            if confidence < 80:
                roll = label_map[label]
                detected_rolls.append(roll)

                if roll not in student_sessions:
                    student_sessions[roll] = {
                        "first_in": current_time,
                        "session_start": current_time,
                        "last_seen": current_time,
                        "is_active": True,
                        "cumulative_sec": 0
                    }
                else:
                    st = student_sessions[roll]
                    if not st["is_active"]:
                        st["is_active"] = True
                        st["session_start"] = current_time
                    st["last_seen"] = current_time

                cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
                cv2.putText(frame, roll, (x,y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        for roll, st in student_sessions.items():
            if st["is_active"] and roll not in detected_rolls:
                time_away = (current_time - st["last_seen"]).total_seconds()
                if time_away > buffer_time:
                    st["is_active"] = False
                    st["cumulative_sec"] += (st["last_seen"] - st["session_start"]).total_seconds()

        active_count = sum(1 for st in student_sessions.values() if st["is_active"])

        cv2.putText(frame, f"Currently Present: {active_count}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,0,0), 2)
        cv2.putText(frame, "Press Q to Stop & Save", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

        cv2.imshow("AI Attendance Tracking", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()

    with app.app_context():
        today = datetime.now().strftime("%Y-%m-%d")
        for roll, st in student_sessions.items():
            if st["is_active"]:
                st["cumulative_sec"] += (current_time - st["session_start"]).total_seconds()

            total_mins = round(st["cumulative_sec"] / 60.0, 2)
            first_in_str = st["first_in"].strftime("%H:%M:%S")
            last_out_str = current_time.strftime("%H:%M:%S")

            record = Attendance.query.filter_by(roll_no=roll, date=today).first()
            if record:
                record.total_minutes = record.total_minutes + total_mins
                record.out_time = last_out_str
            else:
                record = Attendance(
                    roll_no=roll,
                    date=today,
                    in_time=first_in_str,
                    out_time=last_out_str,
                    total_minutes=total_mins
                )
                db.session.add(record)
        db.session.commit()

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/login/<role>", methods=["GET","POST"])
def login(role):
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        user = User.query.filter_by(username=username, role=role).first()

        if user and check_password_hash(user.password, password):

            if role == "class":
                if not request.remote_addr.startswith("192.168.29."):
                    flash("Access denied. Not connected to class network.")
                    return redirect(f"/login/{role}")

            session["user"] = username
            session["role"] = role
            return redirect(f"/{role}_dashboard")

        flash("Invalid credentials")

    return render_template("login.html", role=role)

@app.route("/update_permission/<int:perm_id>/<action>")
def update_permission(perm_id, action):
    if session.get("role") != "teacher" or session.get("user") != "cse-hod-1":
        return redirect("/")
        
    perm = Permission.query.get(perm_id)
    if perm:
        if action == "accept":
            perm.status = "Approved"
        elif action == "regret":
            perm.status = "Rejected"
        db.session.commit()
        
    return redirect("/teacher_dashboard")

@app.route("/teacher_dashboard")
def teacher_dashboard():
    if session.get("role") != "teacher":
        return redirect("/")

    records = Attendance.query.all()
    processed = []

    for r in records:
        minutes = r.total_minutes if r.total_minutes else 0
        status = "Present" if minutes >= 40 else "Absent"

        processed.append({
            "roll": r.roll_no,
            "date": r.date,
            "in_time": r.in_time,
            "out_time": r.out_time,
            "minutes": round(minutes,1),
            "status": status
        })

    is_hod = session.get("user") == "cse-hod-1"
    
    if is_hod:
        permissions = Permission.query.all()
        stats = {}
        for p in permissions:
            if p.roll_no not in stats:
                stats[p.roll_no] = 0
            if p.status == "Approved":
                stats[p.roll_no] += 1
        return render_template("teacher_dashboard.html", records=processed, is_hod=is_hod, permissions=permissions, stats=stats)
    else:
        approved_permissions = Permission.query.filter_by(status="Approved").all()
        return render_template("teacher_dashboard.html", records=processed, is_hod=is_hod, permissions=approved_permissions)

@app.route("/student_dashboard")
def student_dashboard():
    if session.get("role") != "student":
        return redirect("/")

    roll = session.get("user")
    records = Attendance.query.filter_by(roll_no=roll).all()

    total = len(records)
    present_count = 0
    processed = []

    for r in records:
        minutes = r.total_minutes if r.total_minutes else 0
        status = "Present" if minutes >= 40 else "Absent"

        if status == "Present":
            present_count += 1

        processed.append({
            "date": r.date,
            "in_time": r.in_time,
            "out_time": r.out_time,
            "minutes": round(minutes,1),
            "status": status
        })

    percentage = (present_count / total * 100) if total > 0 else 0

    return render_template("student_dashboard.html",
                           records=processed,
                           percentage=round(percentage,2))

@app.route("/student_permissions", methods=["GET", "POST"])
def student_permissions():
    if session.get("role") != "student":
        return redirect("/")
        
    roll = session.get("user")
    
    if request.method == "POST":
        if "file" in request.files:
            file = request.files["file"]
            if file.filename != "":
                filename = secure_filename(file.filename)
                save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
                file.save(save_path)
                
                new_perm = Permission(
                    roll_no=roll,
                    filename=filename,
                    date_submitted=datetime.now().strftime("%Y-%m-%d")
                )
                db.session.add(new_perm)
                db.session.commit()
                
        return redirect("/student_permissions")
        
    permissions = Permission.query.filter_by(roll_no=roll).all()
    return render_template("student_permissions.html", permissions=permissions)

@app.route("/class_dashboard")
def class_dashboard():
    if session.get("role") != "class":
        return redirect("/")
    return render_template("class_dashboard.html")

@app.route("/add_student", methods=["POST"])
def add_student():
    roll = request.form["roll"]

    if not User.query.filter_by(username=roll).first():
        db.session.add(User(
            username=roll,
            password=generate_password_hash("srivasavi"),
            role="student"
        ))
        db.session.commit()

    capture_faces(roll)
    train_model()
    
    return redirect("/class_dashboard")

@app.route("/start_ai_attendance", methods=["POST"])
def start_ai_attendance():
    threading.Thread(target=start_ai).start()
    return redirect("/class_dashboard")

@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)