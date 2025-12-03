from flask import Flask, render_template, Response, redirect, url_for, jsonify, session, request, flash
import cv2
import dlib
import numpy as np
import tensorflow as tf
import joblib
import sqlite3
from sklearn.preprocessing import StandardScaler
from PIL import ImageFont, ImageDraw, Image
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import date, datetime, timedelta
import re
import time
import traceback
import math
import recognize_util as ru
import os
from threading import Thread


app = Flask(__name__)
app.secret_key = '1234'

db_path = r'C:\Users\User\Desktop\project_facerecognition(sbp2 eyes2)\university.db'

# 사전 훈련된 모델 경로 설정
predictor_model = r'C:\Users\User\Desktop\project_facerecognition(sbp2 eyes2)\shape_predictor_68_face_landmarks.dat'
face_descriptor_model = r'C:\Users\User\Desktop\project_facerecognition(sbp2 eyes2)\dlib_face_recognition_resnet_model_v1.dat'
model_path = r'C:\Users\User\Desktop\project_facerecognition(sbp2 eyes2)\classified_model\keras_face_recognition_model.keras'
scaler_path = r'C:\Users\User\Desktop\project_facerecognition(sbp2 eyes2)\classified_model\scaler.pkl'
pca_svm_model_path= r'C:\Users\User\Desktop\project_facerecognition(sbp2 eyes2)\classified_model\pca_svm_face_recognition_model.pkl'

# dlib의 얼굴 감지기 및 포즈 예측기 초기화
face_detector = dlib.get_frontal_face_detector()
face_pose_predictor = dlib.shape_predictor(predictor_model)
face_descriptor_extractor = dlib.face_recognition_model_v1(face_descriptor_model)
pca_svm_model = joblib.load(pca_svm_model_path)

video_capture = cv2.VideoCapture(0)
video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)


# 실제 라벨 매핑
actual_labels = {
   0: '국소희',
   1: '김채린',
   2: '김채린',
   3: '김채린',
   4: '김채린'
}

# Keras 모델 및 스케일러 로드
loaded_model = tf.keras.models.load_model(model_path)
scaler = joblib.load(scaler_path)

# 한글 폰트 경로 설정 (예: 나눔고딕 폰트)
font_path = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"  # 환경에 따라 경로 수정
font = ImageFont.truetype(font_path, 24)

# 전역 변수로 초기화
is_running = True
attended_students = set()
start_time = None

# 비디오 캡처 초기화
video_capture = None
stream_active = False
capture_active = False


# 트레킹 전역 변수 정의
tracking_students = {"present": [], "late": []}  # 출석, 지각 대상 학생
tracking_active = False  # 트레킹 모드 활성화 상태
missing_students = []  # 감지되지 않은 학생 목록
resolved_students = set()  # 버튼 처리가 완료된 학생을 저장
initial_tracking_complete = False  # 첫 번째 60초 처리 여부를 나타내는 플래그

# 전역 변수로 알림 저장
notifications = []

def add_notification(message):
    """
    알림 추가.
    """
    global notifications
    notifications.append(message)

@app.route('/get_notifications', methods=['GET'])
def get_notifications():
    global notifications
    response = {"notifications": notifications}  # 전체 알림 리스트 반환
    notifications = []  # 알림 리스트 초기화
    return jsonify(response)


def record_attendance(student_id, class_id, week, status="출석"):
    """
    출석 기록을 삽입하거나, 기존 기록이 있는 경우 상태를 갱신합니다.
    """
    global notifications  # 알림 메시지 저장을 위한 전역 변수
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    try:
        # 기존 기록 확인
        cursor.execute('''
            SELECT status FROM attendance
            WHERE student_id = ? AND class_id = ? AND week = ?
        ''', (student_id, class_id, week))
        existing_record = cursor.fetchone()

        student_name = get_student_name_by_id(student_id)  # 학생 이름 가져오기

        if existing_record:
            # 상태가 다를 경우에만 업데이트
            existing_status = existing_record[0]
            if existing_status != status:
                cursor.execute('''
                    UPDATE attendance
                    SET status = ?, attendance_date = ?
                    WHERE student_id = ? AND class_id = ? AND week = ?
                ''', (status, date.today(), student_id, class_id, week))
                print(f"출석 기록 업데이트: 학생 ID={student_id}, 상태={existing_status} -> {status}")
                # 알림 메시지 추가
                notifications.append(f"{student_name} 학생: {existing_status}에서 {status}로 변경되었습니다.")
        else:
            # 기존 기록이 없으면 새로 삽입
            cursor.execute('''
                INSERT INTO attendance (student_id, class_id, week, status, attendance_date)
                VALUES (?, ?, ?, ?, ?)
            ''', (student_id, class_id, week, status, date.today()))
            print(f"새로운 출석 기록 삽입: 학생 ID={student_id}, 상태={status}")
            # 알림 메시지 추가
            notifications.append(f"{student_name} 학생: {status} 처리되었습니다.")

        conn.commit()
    except sqlite3.Error as e:
        print(f"출석 기록 처리 중 오류 발생: {e}")
    finally:
        conn.close()



### 학생 이름으로 ID 조회 ###
def get_student_id_by_name(name):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT studentID FROM users WHERE username = ?", (name,))
    result = cursor.fetchone()
    conn.close()
    
    if result:
        return result[0]  # studentID
    else:
        return None  # 이름이 없을 경우
    

def get_student_name_by_id(student_id):
    """
    주어진 학생 ID로 학생 이름을 반환합니다.
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT username FROM users WHERE studentID = ?", (student_id,))
    result = cursor.fetchone()
    conn.close()
    
    if result:
        return result[0]  # 학생 이름
    else:
        return None  # ID에 해당하는 이름이 없을 경우


def get_current_class_id():
    class_id = request.args.get('class_id', type=int)
    if class_id is None:
        print("Error: No class_id provided in request.")
    return class_id


def generate_video_feed(capture_flag=False, num_images=10, output_dir='captured_images', tracking_flag=False):
    """
    실시간 비디오 스트리밍 함수.
    얼굴 감지 및 이름/인식률 표시.
    """
    global video_capture, stream_active, capture_active

    # 비디오 캡처 초기화 확인
    if video_capture is None or not video_capture.isOpened():
        video_capture = cv2.VideoCapture(0)  # 비디오 캡처 초기화    
        video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        if not video_capture.isOpened():
            print("Error: 카메라를 초기화할 수 없습니다.")
            return  # 스트리밍 중단

    capture_count = 0
    captured_images = []

    # 캡처 디렉토리가 없으면 생성
    if capture_flag and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    while stream_active:
        ret, frame = video_capture.read()
        if not ret:
            print("Warning: 카메라에서 프레임을 읽을 수 없습니다.")
            continue

        # 얼굴 감지
        detected_faces = face_detector(frame, 1)  # Dlib 얼굴 감지
        
        # OpenCV로 이미지를 JPEG 형식으로 인코딩
        ret, jpeg = cv2.imencode('.jpg', frame)
        if ret:
            # MJPEG 형식으로 데이터를 보내는 응답을 스트리밍
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n\r\n')

        # 캡처 모드가 활성화된 경우 이미지 저장
        if capture_active and capture_count < num_images:
            image_path = os.path.join(output_dir, f"img_{capture_count + 1}.jpg")
            cv2.imwrite(image_path, frame)
            captured_images.append(image_path)
            capture_count += 1

        # 지정된 개수만큼 이미지를 캡처한 후 캡처 종료
        if capture_active and capture_count >= num_images:
            print(f"Capture complete. {capture_count} images saved.")
            capture_active = False

    # 스트리밍 종료 시 비디오 캡처 해제
    if video_capture:
        video_capture.release()
        video_capture = None
        print("Video capture released.")

           
# 비디오 스트리밍 라우트
@app.route('/video_feed')
def video_feed():
    global stream_active
    stream_active = True
    class_id = request.args.get('class_id')
    week = request.args.get('week')
    return Response(generate_video_feed(), mimetype='multipart/x-mixed-replace; boundary=frame')


# 출석 시작 라우트
@app.route('/start_attendance', methods=['POST'])
def start_attendance():
    global capture_active
    data = request.get_json()
    class_id = data.get('class_id')
    week = data.get('week')
    
    capture_active = True
    perform_attendance(class_id, week)  # 캡처 및 얼굴 인식 수행
    return jsonify({"status": "Attendance started"})


@app.route('/end_attendance', methods=['POST'])
def end_attendance():
    """
    출석 및 트레킹 종료 처리: 종료 후 studentlist.html로 리다이렉트
    """
    global stream_active, video_capture, tracking_active

    # POST 데이터 가져오기
    data = request.get_json()
    class_id = data.get('class_id')
    week = data.get('week')

    # 스트림 및 트레킹 종료
    stream_active = False
    tracking_active = False
    print("스트리밍 및 트레킹이 종료되었습니다.")

    # 비디오 캡처 해제
    if video_capture:
        video_capture.release()
        video_capture = None
        print("카메라가 종료되었습니다.")

    # 종료 후 studentlist.html로 리다이렉트
    return jsonify({
        "status": "Attendance ended",
        "message": "출결 및 트레킹 종료 완료",
        "redirect_url": url_for('studentlist', class_id=class_id, week=week)
    })

@app.route('/get_attendance', methods=['GET'])
def get_attendance():
    class_id = request.args.get('class_id', type=int)
    week = request.args.get('week', type=int)

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # 출석 학생 조회
    cursor.execute('''
        SELECT u.username
        FROM attendance a
        JOIN users u ON a.student_id = u.studentID
        WHERE a.class_id = ? AND a.week = ? AND a.status = "출석"
    ''', (class_id, week))
    present_students = [row[0] for row in cursor.fetchall()]

    # 지각 학생 조회
    cursor.execute('''
        SELECT u.username
        FROM attendance a
        JOIN users u ON a.student_id = u.studentID
        WHERE a.class_id = ? AND a.week = ? AND a.status = "지각"
    ''', (class_id, week))
    late_students = [row[0] for row in cursor.fetchall()]

    # 결석 학생 조회
    cursor.execute('''
        SELECT u.username
        FROM attendance a
        JOIN users u ON a.student_id = u.studentID
        WHERE a.class_id = ? AND a.week = ? AND a.status = "결석"
    ''', (class_id, week))
    absent_students = [row[0] for row in cursor.fetchall()]

    conn.close()

    # JSON 형태로 각 상태별 학생 리스트 반환
    return jsonify({
        "present_students": present_students,
        "late_students": late_students,
        "absent_students": absent_students
    })


# 얼굴 인식 및 출석 수행 함수
def perform_attendance(class_id, week):
    image_folder = 'captured_images'
    #ru.capture_images(num_images=10, output_dir=image_folder)
    recognized_students=ru.recognize_faces_in_images(image_folder, loaded_model, pca_svm_model, scaler, class_id, week)
    current_date = date.today()  # 현재 날짜
    for student_id in recognized_students:
        record_attendance(student_id, class_id, week, status="출석")


# 트레킹 시작 라우트
@app.route('/start_tracking', methods=['POST'])
def start_tracking():
    """
    트레킹 시작 라우트.
    캠을 활성화하고 트레킹 루프를 시작합니다.
    """
    global stream_active, tracking_active, video_capture

    # POST 요청에서 class_id와 week 가져오기
    data = request.get_json()
    class_id = data.get('class_id')
    week = data.get('week')

    # 캠 초기화 확인 및 활성화
    if video_capture is None or not video_capture.isOpened():
        video_capture = cv2.VideoCapture(0)
        video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not video_capture.isOpened():
            return jsonify({"status": "Error", "message": "카메라를 초기화할 수 없습니다."}), 500

    # 스트리밍 및 트레킹 활성화
    stream_active = True
    tracking_active = True

    # 트레킹 대상 설정
    try:
        tracking_students["present"], tracking_students["late"] = get_tracking_targets(class_id, week)
        tracking_students["absent"] = []  # 트레킹 중 결석 상태 초기화
    except Exception as e:
        return jsonify({"status": "Error", "message": "트레킹 대상 설정 중 오류가 발생했습니다."}), 500

    # 트레킹 루프 시작
    try:
        tracking_thread = Thread(target=tracking_loop, args=(class_id, week))
        tracking_thread.daemon = True
        tracking_thread.start()
    except Exception as e:
        return jsonify({"status": "Error", "message": "트레킹 루프를 시작하는 중 오류가 발생했습니다."}), 500

    return jsonify({"status": "Tracking started", "tracking_students": tracking_students})


# 트래킹 종료
@app.route('/stop_tracking', methods=['POST'])
def stop_tracking():
    """
    트레킹 종료 처리.
    캠을 멈추지 않고 트레킹 기능만 종료.
    """
    global tracking_active, stream_active

    # 트레킹 종료 처리
    tracking_active = False
    stream_active = False if not capture_active else True  # 출석이 활성 상태면 스트리밍 유지

    return jsonify({
        "status": "Tracking stopped",
        "message": "트레킹 기능이 종료되었습니다."
    })



def get_tracking_targets(class_id, week):
    """
    출석 및 지각 학생 ID를 가져옵니다.
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # 출석 학생 가져오기
    cursor.execute('''
        SELECT student_id 
        FROM attendance 
        WHERE class_id = ? AND week = ? AND status = "출석"
    ''', (class_id, week))
    present_students = [row[0] for row in cursor.fetchall()]

    # 지각 학생 가져오기
    cursor.execute('''
        SELECT student_id 
        FROM attendance 
        WHERE class_id = ? AND week = ? AND status = "지각"
    ''', (class_id, week))
    late_students = [row[0] for row in cursor.fetchall()]

    conn.close()
    return present_students, late_students


def tracking_loop(class_id, week):
    """
    트래킹 루프: 첫 번째 60초는 특별 처리, 이후는 기존 트래킹 로직 유지.
    """
    global tracking_active, missing_students, initial_tracking_complete

    # 트래킹 시작 시간 기록
    start_time = datetime.now()
    initial_tracking_complete = False  # 첫 번째 60초 처리를 위한 플래그

    while tracking_active:
        current_time = datetime.now()
        elapsed_time = (current_time - start_time).total_seconds()

        # 첫 번째 60초 동안은 10초 간격으로 루프 실행
        loop_interval = 10 if not initial_tracking_complete else 60

        print(f"트래킹: 얼굴 감지 중... 경과 시간: {elapsed_time:.2f}초")

        try:
            # 얼굴 감지 및 현재 교실에 있는 학생 ID 확인
            detected_students = perform_tracking_face_detection(class_id, week, elapsed_time)
        except Exception as e:
            print(f"Error during face detection: {e}")
            continue

        if not initial_tracking_complete:
            # 첫 번째 60초 동안 특별 처리
            for student_id in get_all_students_in_class(class_id):
                if student_id not in detected_students:
                    if 30 < elapsed_time <= 60 and student_id not in tracking_students["late"]:
                        # 30초 초과 -> 지각 처리
                        record_attendance(student_id, class_id, week, status="지각")
                        tracking_students["late"].append(student_id)
                        print(f"학생 {student_id}: 지각 처리됨.")
                    elif elapsed_time > 60 and student_id not in tracking_students["absent"]:
                        # 60초 초과 -> 결석 처리
                        record_attendance(student_id, class_id, week, status="결석")
                        tracking_students["absent"].append(student_id)
                        print(f"학생 {student_id}: 결석 처리됨.")

            # 60초가 지나면 첫 번째 처리 완료
            if elapsed_time > 60:
                print("첫 번째 60초 특별 처리가 완료되었습니다.")
                initial_tracking_complete = True
        else:
            # 기존 트래킹 로직
            print("기존 트래킹 로직 수행 중...")
            missing_students = [
                student for student in tracking_students["present"] + tracking_students["late"]
                if student not in detected_students
            ]

            # 감지된 학생이 결석 상태에서 다시 돌아온 경우
            for student_id in detected_students:
                if student_id in tracking_students["absent"]:
                    tracking_students["absent"].remove(student_id)
                    print(f"학생 {student_id}: 결석 상태에서 복구됨.")

        # 루프 실행 간격 설정
        time.sleep(loop_interval)


def perform_tracking_face_detection(class_id, week, elapsed_time):
    """
    트레킹 중 얼굴 감지 수행.
    """
    detected_students = []

    if video_capture is None or not video_capture.isOpened():
        print("카메라가 비활성화 상태입니다.")
        return detected_students

    ret, frame = video_capture.read()
    if not ret:
        print("트래킹 중 카메라 오류 발생")
        return detected_students

    detected_faces = face_detector(frame, 1)
    for face in detected_faces:
        try:
            # 얼굴 임베딩 추출
            face_embedding = ru.extract_face_embedding(frame, face)
            prob_svm = pca_svm_model.predict_proba([face_embedding])
            predicted_label_svm = np.argmax(prob_svm)
            student_name = actual_labels.get(predicted_label_svm, "Unknown")
            student_id = get_student_id_by_name(student_name)

            if student_id:
                detected_students.append(student_id)
        except Exception as e:
            print(f"얼굴 처리 중 오류 발생: {e}")

    return detected_students


def get_all_students_in_class(class_id):
    """
    해당 수업에 등록된 모든 학생 ID를 반환합니다.
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    try:
        cursor.execute("SELECT student_id FROM enrollment WHERE class_id = ?", (class_id,))
        students = [row[0] for row in cursor.fetchall()]
    except sqlite3.Error as e:
        print(f"Database error occurred: {e}")
        students = []
    finally:
        conn.close()
    
    return students


@app.route('/check_missing_students', methods=['GET'])
def check_missing_students():
    class_id = request.args.get('class_id')
    week = request.args.get('week')
    elapsed_time = 0  # 적절한 경과 시간으로 초기화
    # 감지되지 않은 학생 목록 반환
    try:
        missing_students = get_missing_students(class_id, week,elapsed_time)
        print("Missing students:", missing_students)  # 디버깅 로그
        return jsonify({"missing_students": missing_students})
    except Exception as e:
        print(f"Error retrieving missing students: {str(e)}")
        return jsonify({"status": "Error", "message": "감지되지 않은 학생 데이터를 가져오는 중 오류가 발생했습니다."}), 500

### 학생 상태 업데이트 ###
@app.route('/resolve_missing_student', methods=['POST'])
def resolve_missing_student():
    """
    교사의 응답을 받아 학생 상태를 갱신합니다.
    """
    data = request.get_json()
    student_id = data.get("student_id")
    action = data.get("action")  # "confirmed" 또는 "not_confirmed"
    class_id = data.get("class_id")
    week = data.get("week")

    if action == "not_confirmed":
        record_attendance(student_id, class_id, week, status="결석")
        tracking_students["present"].remove(student_id)
        tracking_students["absent"].append(student_id)

    return jsonify({"status": "success", "action": action})

@app.route('/teacher_response', methods=['POST'])
def teacher_response():
    """
    교사의 응답 처리.
    """
    data = request.get_json()
    student_id = data.get("student_id")
    response = data.get("response")  # "confirmed" 또는 "unconfirmed"
    class_id = data.get("class_id")
    week = data.get("week")

    if response == "unconfirmed":
        # 결석으로 상태 업데이트
        record_attendance(student_id, class_id, week, status="결석")

    # 응답 메시지 반환
    return jsonify({
        "status": "success",
        "message": f"응답 처리 완료: {response}",
        "student_id": student_id
    })

def get_missing_students(class_id, week,elapsed_time):
    """
    트래킹 중 감지되지 않은 학생 목록 반환.
    """
    global tracking_students, missing_students

    # 트래킹 루프에서 감지된 학생 확인
    detected_students = perform_tracking_face_detection(class_id,week,elapsed_time)

    # 누락된 학생 목록 업데이트
    missing_students = [
        student_id for student_id in tracking_students["present"]
        if student_id not in detected_students
    ]

    # 누락된 학생 ID를 이름으로 매핑
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    try:
        cursor.execute('''
            SELECT studentID, username FROM users
            WHERE studentID IN ({})
        '''.format(','.join(['?'] * len(missing_students))), missing_students)
        missing_students = [{"id": row[0], "name": row[1]} for row in cursor.fetchall()]
    finally:
        conn.close()

    return missing_students


def mark_absent_students(class_id, week):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    # attendance 테이블에 없는 학생들을 결석 처리
    cursor.execute('''
        INSERT INTO attendance (student_id, class_id, week, status, attendance_date)
        SELECT studentID, ?, ?, "결석", ?
        FROM users
        WHERE studentID NOT IN (
            SELECT student_id FROM attendance
            WHERE class_id = ? AND week = ? AND attendance_date = ?
        )
    ''', (class_id, week, date.today(), class_id, week, date.today()))
    conn.commit()
    conn.close()


@app.route('/')
def home():
    # 로그인 상태를 확인하는 조건을 추가하세요.
    is_logged_in = False  # 이 값을 로그인 상태에 따라 True 또는 False로 설정하세요.

    if is_logged_in:
        return render_template('dashboard.html')  # 로그인한 경우 대시보드로 리다이렉트
    else:
        return render_template('login.html')  # 로그인하지 않은 경우 로그인 페이지 렌더링

# 회원가입 라우트
@app.route('/register', methods=['GET','POST'])
def register():
    if request.method == 'POST' and 'username' in request.form and 'password' in request.form:
        username = request.form['username']
        password = request.form['password']
        email = request.form['email']
        studentID = request.form['studentID']

        # 중복 이메일 및 아이디 확인
        conn = sqlite3.connect('university.db')
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM users WHERE email = %s OR studentID = %s', (email, studentID))
        account = cursor.fetchone()

        if account:
            return '이미 등록된 이메일 또는 아이디입니다.'
        elif not re.match(r'[^@]+@[^@]+\.[^@]+', email):
            return '유효하지 않은 이메일 형식입니다.'
        elif not username or not password or not email or not studentID:
            return '모든 필드를 입력해주세요.'
        else:
            # 비밀번호 해시화 후 저장
            hashed_password = generate_password_hash(password)
            cursor.execute('INSERT INTO users (username, password, email, studentID) VALUES (%s, %s, %s, %s)',
                           (username, hashed_password, email, studentID))
            sqlite3.connection.commit()
            cursor.close()
            return redirect(url_for('login'))

    return render_template('register.html')

# 로그인 라우트
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST' and 'studentID' in request.form and 'password' in request.form:
        studentID = request.form['studentID']
        password = request.form['password']

        conn = sqlite3.connect('university.db')
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute('SELECT * FROM users WHERE studentID = ?', (studentID,))
        account = cursor.fetchone()

        if account and account['password'] == password:
            # 로그인 성공 처리
            session['loggedin'] = True
            session['id'] = account['id']
            session['username'] = account['username']
            session['is_admin'] = account['is_admin']  # is_admin: 0 = student, 1 = professor
            session['studentID'] = account['studentID']
            return redirect(url_for('dashboard'))
        else:
            # 로그인 실패 시 flash 메시지 추가
            flash("아이디 혹은 비밀번호가 틀렸습니다")
            return redirect(url_for('login'))  # 로그인 페이지로 다시 리다이렉트

    return render_template('login.html')

# 대시보드 라우트
@app.route('/dashboard')
def dashboard():
    if 'loggedin' in session:
        # DB 연결 설정
        conn = sqlite3.connect('university.db')
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        # 로그인된 사용자 정보 가져오기
        username = session['username']
        is_admin = session['is_admin']

        # 사용자 수강 과목 정보 불러오기
        if is_admin == 1:  # 교수인 경우
            cursor.execute('''
                SELECT DISTINCT classes.class_id, classes.class_name, classes.section
                FROM classes
                INNER JOIN users ON classes.professor_id = users.id
                WHERE users.id = ?
            ''', (session['id'],))
        elif is_admin == 0:  # 학생인 경우
            cursor.execute('''
                SELECT DISTINCT classes.class_id, classes.class_name, classes.section
                FROM classes
                INNER JOIN enrollment ON classes.class_id = enrollment.class_id
                INNER JOIN users ON enrollment.student_id = users.studentID
                WHERE users.studentID = ?
            ''', (session['studentID'],))
        
        # 수강 과목 목록을 가져와서 변수에 저장
        classes = cursor.fetchall()

        # 다가오는 일정 불러오기 (studentID 사용)
        cursor.execute('''
            SELECT title, start_date, end_date, 
                   CASE WHEN julianday(start_date) - julianday('now') <= 7 THEN 1 ELSE 0 END AS is_urgent
            FROM events
            WHERE studentID = ? AND julianday(start_date) >= julianday('now')  -- 지난 일정 제외
            ORDER BY start_date ASC
            LIMIT 5
        ''', (session['studentID'],))  # studentID를 사용하여 필터링

        # 다가오는 일정 목록을 변수에 저장하면서 종료 날짜 조정
        upcoming_events = []
        for event in cursor.fetchall():
            # 종료 날짜를 하루 줄여서 표시
            end_date_adjusted = (datetime.strptime(event['end_date'], '%Y-%m-%d') - timedelta(days=1)).strftime('%Y-%m-%d')
            upcoming_events.append({
                "title": event['title'],
                "start_date": event['start_date'],
                "end_date": end_date_adjusted,
                "is_urgent": event['is_urgent']
            })

        # DB 연결 종료
        conn.close()

        # 템플릿 렌더링, 필요한 데이터 전달
        return render_template(
            'dashboard.html',
            classes=classes,
            upcoming_events=upcoming_events,
            username=username,
            is_admin=is_admin,
            active_page='dashboard'
        )
    return redirect(url_for('login'))

# 계정 페이지 라우트
@app.route('/account')
def account():
    if 'loggedin' in session:
        conn = sqlite3.connect('university.db')
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        # 로그인한 사용자의 정보를 가져옴
        cursor.execute('SELECT * FROM users WHERE id = ?', (session['id'],))
        user_info = cursor.fetchone()

        # 학생일 경우 수강 중인 과목 정보를 가져옴
        enrolled_classes = []
        if session.get('is_admin') == 0:
            cursor.execute('''
                SELECT c.class_id, c.class_name, c.section 
                FROM enrollment e
                JOIN classes c ON e.class_id = c.class_id
                JOIN users u ON e.student_id = u.studentID
                WHERE u.studentID = ?
            ''', (session['studentID'],))
            enrolled_classes = cursor.fetchall()

        # 교수일 경우 가르치는 과목 리스트를 가져옴
        teaching_classes = []
        if session.get('is_admin') == 1:
            cursor.execute('''
                SELECT c.class_id, c.class_name, c.section
                FROM classes c
                WHERE c.professor_id = ?
            ''', (session['id'],))
            teaching_classes = cursor.fetchall()

        conn.close()

        return render_template(
            'account.html', 
            user_info=user_info, 
            enrolled_classes=enrolled_classes,
            teaching_classes=teaching_classes,
            active_page='account'
        )
    return redirect(url_for('login'))

# 출석 관리 라우트
@app.route('/attendance/<int:class_id>', methods=['GET', 'POST'])
def attendance(class_id):
    if 'loggedin' in session:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        # GET 요청에서 주차 정보를 가져옴
        week = request.args.get('week', type=int, default=1)

        # POST 요청: 출석 상태 업데이트
        if request.method == 'POST':
            if session['is_admin']:  # 교수인지 확인
                student_id = request.form['student_id']
                status = request.form['status']
                current_date = date.today()

                # 주차 정보를 사용하여 출석 상태를 INSERT 또는 UPDATE
                cursor.execute('''
                    INSERT INTO attendance (student_id, class_id, week, status, attendance_date)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(student_id, class_id, week) DO UPDATE SET
                        status = excluded.status,
                        attendance_date = excluded.attendance_date
                ''', (student_id, class_id, week, status, current_date))
                conn.commit()

        # GET 요청: 전체 학생 출석 현황 조회
        cursor.execute('''
            SELECT u.studentID, u.username, 
                   COALESCE(a.status, '미출석') AS status,
                   a.attendance_date
            FROM users u
            INNER JOIN enrollment e ON u.studentID = e.student_id
            LEFT JOIN attendance a ON u.studentID = a.student_id 
                AND a.class_id = ? AND a.week = ?
            WHERE e.class_id = ?
        ''', (class_id, week, class_id))
        students = cursor.fetchall()

        # 각 상태별 학생을 리스트로 나눔
        present_students = [student for student in students if student['status'] == '출석']
        late_students = [student for student in students if student['status'] == '지각']
        absent_students = [student for student in students if student['status'] == '결석']

        # 수업 정보 조회
        cursor.execute('SELECT * FROM classes WHERE class_id = ?', (class_id,))
        class_info = cursor.fetchone()

        conn.close()

        # 선택한 주차 정보를 템플릿에 전달
        return render_template('attendance.html', 
                               present_students=present_students, 
                               late_students=late_students,
                               absent_students=absent_students,
                               class_info=class_info, 
                               class_id=class_id,
                               week=week,
                               active_page='attendance')
    return redirect(url_for('login'))


@app.route('/attendancecheck/<int:class_id>', methods=['GET'])
def attendancecheck(class_id):
    if 'loggedin' in session:
        # 로그인한 학생의 ID 가져오기
        student_id = session['studentID']
        conn = sqlite3.connect('university.db')
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        # 해당 수업의 정보 및 교수 이름 가져오기
        cursor.execute('''
            SELECT c.class_name, u.username AS professor_name
            FROM classes c
            JOIN users u ON c.professor_id = u.id
            WHERE c.class_id = ?
        ''', (class_id,))
        class_info = cursor.fetchone()
        class_name = class_info['class_name'] if class_info else 'Unknown'
        professor_name = class_info['professor_name'] if class_info else 'Unknown'

        # 주차별로 학생의 출석 현황 가져오기
        cursor.execute('''
            SELECT week, status
            FROM attendance
            WHERE class_id = ? AND student_id = ?
            ORDER BY week
        ''', (class_id, student_id))
        attendance_records = cursor.fetchall()

        # 주차 정보를 포함한 출석 상태 초기화 (1-10주차로 설정)
        attendance_by_week = {week: '미정' for week in range(1, 11)}
        
        # 실제 출석 데이터를 주차별로 반영
        for record in attendance_records:
            week = record['week']
            status = record['status']
            attendance_by_week[week] = status

        # 출석 상태 요약
        attendance_count = sum(1 for record in attendance_records if record['status'] == '출석')
        tardy_count = sum(1 for record in attendance_records if record['status'] == '지각')
        absence_count = sum(1 for record in attendance_records if record['status'] == '결석')
        
        # "미정" 상태의 횟수를 attendance_by_week에서 직접 계산
        unknown_count = sum(1 for status in attendance_by_week.values() if status == '미정')

        # Context에 필요한 데이터를 담아 템플릿으로 전달
        context = {
            'class_name': class_name,
            'professor_name': professor_name,
            'attendance_count': attendance_count,
            'tardy_count': tardy_count,
            'absence_count': absence_count,
            'unknown_count': unknown_count,
            'attendance_by_week': attendance_by_week
        }

        conn.close()
        return render_template('attendancecheck.html', **context)
    return redirect(url_for('login'))


# 캘린더 페이지 라우트
@app.route('/calendar')
def calendar():
    if 'loggedin' in session:
        return render_template('calendar.html', active_page='calendar')
    return redirect(url_for('login'))

# 일정 추가 API
@app.route('/add_event', methods=['POST'])
def add_event():
    if 'studentID' not in session:
        return jsonify({'status': 'error', 'message': 'User not logged in'}), 401

    data = request.get_json()
    title = data.get('title')
    start = data.get('start')
    end = data.get('end')
    studentID = session['studentID']  # 현재 로그인한 사용자의 studentID

    # 입력값 유효성 검사
    if not title or not start:
        return jsonify({'status': 'error', 'message': 'Title and start date are required'}), 400

    print(f"Received data - Title: {title}, Start: {start}, End: {end}, StudentID: {studentID}")  # 데이터 확인용

    try:
        conn = sqlite3.connect(db_path)
        print("Database connection established")  # 연결 확인
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO events (title, start_date, end_date, studentID) VALUES (?, ?, ?, ?)
        ''', (title, start, end, studentID))
        conn.commit()
        new_event_id = cursor.lastrowid  # 추가된 이벤트의 ID를 가져옴
        conn.close()

        print("Event added successfully with ID:", new_event_id)  # 이벤트 추가 확인
        return jsonify({'status': 'success', 'id': new_event_id}), 200
    except Exception as e:
        print("Error adding event:", e)
        traceback.print_exc()  # 전체 오류 스택 출력
        return jsonify({'status': 'error', 'message': str(e)}), 500

# 일정 불러오기 API
@app.route('/get_events')
def get_events():
    if 'studentID' not in session:
        return jsonify({'status': 'error', 'message': 'User not logged in'}), 401

    studentID = session['studentID']  # 현재 로그인한 사용자 ID

    try:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute('SELECT rowid as id, title, start_date as start, end_date as end FROM events WHERE studentID = ?', (studentID,))
        events = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return jsonify(events)
    except Exception as e:
        print("Error fetching events:", e)  # 오류 로그 출력
        return jsonify({'status': 'error', 'message': str(e)}), 500

# 일정 삭제 API
@app.route('/delete_event/<int:event_id>', methods=['DELETE'])
def delete_event(event_id):
    if 'studentID' not in session:
        return jsonify({'status': 'error', 'message': 'User not logged in'}), 401

    studentID = session['studentID']  # 현재 로그인한 사용자 ID

    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute('DELETE FROM events WHERE rowid = ? AND studentID = ?', (event_id, studentID))
        conn.commit()
        conn.close()

        print("Event deleted successfully with ID:", event_id)  # 삭제 확인
        return jsonify({'status': 'success'}), 200
    except Exception as e:
        print("Error deleting event:", e)  # 오류 로그 출력
        return jsonify({'status': 'error', 'message': str(e)}), 500

# 일정 업데이트 API
@app.route('/update_event/<int:event_id>', methods=['PUT'])
def update_event(event_id):
    if 'studentID' not in session:
        return jsonify({'status': 'error', 'message': 'User not logged in'}), 401

    data = request.get_json()
    title = data.get('title')
    start = data.get('start')
    end = data.get('end')
    studentID = session['studentID']  # 현재 로그인한 사용자 ID

    print(f"Updating event ID: {event_id} - Title: {title}, Start: {start}, End: {end}, StudentID: {studentID}")  # 데이터 확인용

    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute('''
            UPDATE events
            SET title = ?, start_date = ?, end_date = ?
            WHERE rowid = ? AND studentID = ?
        ''', (title, start, end, event_id, studentID))
        conn.commit()
        conn.close()

        print("Event updated successfully with ID:", event_id)  # 업데이트 확인
        return jsonify({'status': 'success'}), 200
    except Exception as e:
        print("Error updating event:", e)  # 오류 로그 출력
        return jsonify({'status': 'error', 'message': str(e)}), 500


# 일정 목록을 가져오는 API
@app.route('/get_upcoming_events')
def get_upcoming_events():
    if 'studentID' not in session:
        return jsonify({'status': 'error', 'message': 'User not logged in'}), 401

    studentID = session['studentID']  # 현재 로그인한 사용자의 studentID
    current_date = datetime.now().strftime('%Y-%m-%d')
    one_week_from_now = (datetime.now() + timedelta(days=7)).strftime('%Y-%m-%d')

    try:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        # 현재 날짜 이후의 일정을 가져오되, 가까운 순서로 정렬
        cursor.execute('''
            SELECT rowid as id, title, start_date, end_date 
            FROM events 
            WHERE studentID = ? AND start_date >= ?
            ORDER BY start_date ASC
            LIMIT 10
        ''', (studentID, current_date))

        events = []
        for row in cursor.fetchall():
            event = dict(row)
            # 긴급 알림 확인 (일주일 이내인지 확인)
            event['is_urgent'] = event['start_date'] <= one_week_from_now
            events.append(event)

        conn.close()
        return jsonify({'status': 'success', 'events': events}), 200
    except Exception as e:
        print("Error fetching events:", e)
        return jsonify({'status': 'error', 'message': str(e)}), 500


# 학생 목록 조회 라우트
@app.route('/studentlist/<int:class_id>/<int:week>')
def studentlist(class_id, week):
    if 'loggedin' in session:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        # 학생 목록 조회 쿼리
        cursor.execute('''
            SELECT u.studentID, u.username, COALESCE(a.status, '미정') as status, a.attendance_date
            FROM users u
            INNER JOIN enrollment e ON u.studentID = e.student_id
            LEFT JOIN attendance a ON u.studentID = a.student_id AND e.class_id = a.class_id AND a.week = ?
            WHERE e.class_id = ?
        ''', (week, class_id))
        
        students = cursor.fetchall()
        
        # 강의명 가져오기
        cursor.execute('SELECT class_name FROM classes WHERE class_id = ?', (class_id,))
        class_info = cursor.fetchone()
        class_name = class_info['class_name'] if class_info else 'Unknown'
        
        conn.close()
        
        # 템플릿으로 필요한 데이터 전달
        return render_template(
            'studentlist.html',
            students=students,
            class_name=class_name,
            week=week,
            class_id=class_id,
            active_page='studentlist'
        )
    # 로그인되지 않았을 경우 로그인 페이지로 리다이렉트
    return redirect(url_for('login'))


# 교수가 임의로 출석 상태 업데이트 API
@app.route('/update_attendance/<int:class_id>', methods=['POST'])
def update_attendance(class_id):
    # 로그인 여부와 관리자 권한 확인
    if 'loggedin' in session and session.get('is_admin'):
        # 폼 데이터에서 필요한 값 가져오기
        student_id = request.form.get('student_id')
        status = request.form.get('status')
        
        # 주차를 필수 필드로 변환하고, 예외 처리
        try:
            week = int(request.form['week'])
        except (ValueError, KeyError):
            flash("주차를 올바르게 입력해주세요.")
            return redirect(url_for('studentlist', class_id=class_id, week=1))  # 기본 주차를 1주차로 설정

        # 출석 업데이트 시 현재 날짜 사용
        current_date = date.today()

        # 데이터베이스 연결 설정
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # 출석 상태를 삽입 또는 업데이트 쿼리 실행
        cursor.execute('''
            INSERT INTO attendance (student_id, class_id, week, status, attendance_date)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(student_id, class_id, week) DO UPDATE SET
                status = excluded.status,
                attendance_date = excluded.attendance_date
        ''', (student_id, class_id, week, status, current_date))
        
        conn.commit()
        conn.close()
        
        # 업데이트가 성공적으로 완료된 후 메시지 표시
        flash("출석 상태가 업데이트되었습니다.", "success")
        
        # 업데이트 완료 후 studentlist 페이지로 리다이렉트
        return redirect(url_for('studentlist', class_id=class_id, week=week))
    
    # 로그인되지 않았거나 관리자 권한이 없는 경우
    flash("로그인이 필요합니다.", "error")
    return redirect(url_for('login'))


# 로그아웃 라우트
@app.route('/logout')
def logout():
    global video_capture, is_running
    session.clear()  # 로그아웃 시 세션 초기화
    is_running = False  # 스트리밍 중단
    if video_capture:
        video_capture.release()
        video_capture = None  # 카메라 객체 초기화
    flash("로그아웃 되었습니다.", "info")
    return redirect(url_for('login'))


@app.route('/base')
def base():
    return render_template('base.html')  # nav바 페이지 렌더링

if __name__ == '__main__':
    app.run(debug=True, port=5001)  #main.py