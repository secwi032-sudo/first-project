# attend.py
from flask import Flask, render_template, Response, redirect, url_for, jsonify,session
import cv2
import dlib
import numpy as np
import tensorflow as tf
import joblib
import sqlite3
from sklearn.preprocessing import StandardScaler
from PIL import ImageFont, ImageDraw, Image
import time

app = Flask(__name__)



# 사전 훈련된 모델 경로 설정
db_path = r'C:\Users\User\Desktop\project_facerecognition(sbp2 eyes1)\university.db'
predictor_model = r'C:\Users\User\Desktop\project_facerecognition(sbp2 eyes2)\shape_predictor_68_face_landmarks.dat'
face_descriptor_model = r'C:\Users\User\Desktop\project_facerecognition(sbp2 eyes2)\dlib_face_recognition_resnet_model_v1.dat'
model_path = r'C:\Users\User\Desktop\project_facerecognition(sbp2 eyes2)\classified_model\keras_face_recognition_model.keras'
scaler_path = r'C:\Users\User\Desktop\project_facerecognition(sbp2 eyes2)\classified_model\scaler.pkl'


# dlib의 얼굴 감지기 및 포즈 예측기 초기화
face_detector = dlib.get_frontal_face_detector()
face_pose_predictor = dlib.shape_predictor(r'C:\Users\User\Desktop\project_facerecognition(sbp2)\shape_predictor_68_face_landmarks.dat')
face_descriptor_extractor = dlib.face_recognition_model_v1(r'C:\Users\User\Desktop\project_facerecognition(sbp2)\dlib_face_recognition_resnet_model_v1.dat')

# 실제 라벨 매핑
actual_labels = {
   0: '김우경',
   1: '김인서',
   2: '국소희',
   3: '안유진',
   4: '김채린'
}

# Keras 모델 및 스케일러 로드
loaded_model = tf.keras.models.load_model(model_path)
scaler = joblib.load(scaler_path)
# 폰트 설정
font_path = "C:/Windows/Fonts/malgun.ttf"
try:
    font = ImageFont.truetype(font_path, 20)
except IOError:
    print(f"폰트를 찾을 수 없습니다: {font_path}")
    exit()

# 비디오 캡처 초기화
video_capture = cv2.VideoCapture(0)  # 기본 카메라 사용

#전역변수 추가
is_running=True 
start_time = None # 캠 시작 시간을 저장할 변수

def record_attendance(student_id, class_id, status="출석"):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO attendance (student_id, class_id, status)
        VALUES (?, ?, ?)
    ''', (student_id, class_id, status))
    conn.commit()
    conn.close()

def get_student_id_by_name(name):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute('''
        SELECT studentID FROM users WHERE username = ?
    ''', (name,))
    student_id = cursor.fetchone()
    conn.close()
    return student_id[0] if student_id else None

def get_current_class_id():
    return 1 #예시 = 1

def generate_frames():
    global is_running, start_time
    if not video_capture.isOpened():
        print("카메라를 열 수 없습니다")
        return

    start_time = time.time()  # 캠 시작 시간을 기록합니다.

    while is_running:
        success, frame = video_capture.read()
        if not success:
            break
        else:
            # 시간 체크: 10초가 경과했는지 확인
            if time.time() - start_time >= 10:
                is_running = False  # 10초가 지나면 is_running을 False로 설정

            # (기존 얼굴 감지 및 처리 코드)
            rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            detected_faces = face_detector(rgb_image, 1)

            for face_rect in detected_faces:
                # 얼굴 영역에 사각형 그리기
                x1 = face_rect.left()
                y1 = face_rect.top()
                x2 = face_rect.right()
                y2 = face_rect.bottom()
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # 얼굴 특징점 예측
                shape = face_pose_predictor(rgb_image, face_rect)
                face_descriptor = face_descriptor_extractor.compute_face_descriptor(rgb_image, shape)
                embedding = np.array(face_descriptor).reshape(1, -1)

                # 데이터 정규화
                new_embedding_scaled = scaler.transform(embedding)

                # 예측
                prediction_prob = loaded_model.predict(new_embedding_scaled)
                predicted_class = np.argmax(prediction_prob, axis=1)[0]
                confidence = prediction_prob[0][predicted_class]
                label = actual_labels.get(predicted_class, "Unknown")
                if label != "Unknown":
                    student_id = get_student_id_by_name(label)
                    class_id = get_current_class_id()
                    record_attendance(student_id, class_id, "출석")
                text = f"{label}: {confidence:.2f}"

                pil_image = Image.fromarray(frame)
                draw = ImageDraw.Draw(pil_image)

                # 텍스트 크기 계산
                text_bbox = draw.textbbox((x1 + 2, y1 - 28), text, font=font)
                text_size = (text_bbox[2] - text_bbox[0], text_bbox[3] - text_bbox[1])

                # 텍스트 배경 추가 (가독성 향상)
                text_background = [(x1, y1 - 30), (x1 + text_size[0] + 4, y1 - 10)]
                draw.rectangle(text_background, fill=(0, 255, 0, 128))

                # 텍스트를 이미지에 그리기
                draw.text((x1 + 2, y1 - 28), text, font=font, fill=(0, 0, 0, 255))

                # PIL 이미지를 다시 OpenCV 형식으로 변환
                frame = np.array(pil_image)

            # 프레임을 JPEG 형식으로 인코딩
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()

            # 멀티파트 형식으로 프레임 전송
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    video_capture.release()  # 비디오 캡처 리소스를 해제합니다.

            
@app.route('/')
def index():
    return redirect(url_for('attendance'))

@app.route('/attendance')
def attendance():
    return render_template('attendance.html')

@app.route('/attendancecheck')
def attendancecheck():
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute('''
        SELECT a.attendance_id, u.username, c.class_name, a.attendance_date, a.status
        FROM attendance a
        JOIN users u ON a.student_id = u.studentID
        JOIN classes c ON a.class_id = c.class_id
        ORDER BY a.attendance_date DESC
    ''')
    record_attendance = cursor.fetchall()
    conn.close()
    return render_template('attendancecheck.html', records=record_attendance)  # 출결 페이지 렌더링

@app.route('/get_attendance')
def get_attendance():
    # 출석한 학생의 이름을 리스트 형태로 반환
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute('SELECT username FROM attendance JOIN users ON attendance.student_id = users.studentID WHERE status = "출석"')
    students = cursor.fetchall()
    conn.close()

    # 학생 이름만 추출하여 리스트로 반환
    student_names = list(set(student[0] for student in students))
    return jsonify(student_names)

# 종료 라우트에서 is_running을 False로 설정
@app.route('/stop', methods=['POST'])
def stop():
    global is_running
    is_running = False
    return jsonify(success=True)

@app.route('/account')
def account():
    return render_template('account.html') 

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')  # 대시보드 페이지 렌더링

@app.route('/calendar')
def calendar():
    return render_template('calendar.html')  # 캘린더 페이지 렌더링

@app.route('/studentlist')
def studentlist():
    return render_template('studentlist.html')  # 학생 조회 페이지 렌더링

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/logout')
def logout():
    # 여기서 세션을 지우는 로직을 수행
    session.clear()
    return redirect(url_for('account'))  # 로그아웃 후 account 페이지로 이동

if __name__ == '__main__':
    app.run(debug=True, port=5001)