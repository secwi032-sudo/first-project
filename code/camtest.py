import cv2

# 비디오 캡처 초기화
video_capture = cv2.VideoCapture(0)

# 해상도 설정
video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# FPS 설정 (여러 값을 시도해 보세요)
fps_test_values = [30, 20, 15]  # 테스트할 FPS 값들

for fps in fps_test_values:
    video_capture.set(cv2.CAP_PROP_FPS, fps)
    actual_fps = video_capture.get(cv2.CAP_PROP_FPS)
    print(f"설정한 FPS: {fps} -> 실제 FPS: {actual_fps}")

video_capture.release()
