import cv2
from stereo_corrector import corrector

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

while True:
    ret, frame = cap.read()
    if not ret: break

    left = frame[:, :640]
    right = frame[:, 640:]
    
    cv2.imshow("Left1", left)
    cv2.imshow("Right1", right)
    # 校正
    left_rect, right_rect = corrector.correct(left, right)

    # 显示
    cv2.imshow("Left2", left_rect)
    cv2.imshow("Right2", right_rect)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()