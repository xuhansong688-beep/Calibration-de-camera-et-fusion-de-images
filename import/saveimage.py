# -*- coding: utf-8 -*-
"""
Created on Tue Jun  9 20:13:38 2026

@author: LENOVO
"""

import cv2
import os
from stereo_corrector import corrector

# ======================【你可以改这里】======================
# 自定义保存文件夹（改成你想要的路径即可）
SAVE_DIR = r"D:\Grenoble\stage\import\image"  # Windows 例子
# SAVE_DIR = "/home/yourname/stereo_photos"  # Linux/Mac 例子
# ===========================================================

# 自动创建文件夹（不存在就新建）
if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)

# 打开摄像头
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("=== 双目相机拍照工具 ===")
print(f"图片将保存到：{SAVE_DIR}")
print("按 s 键：保存图片")
print("按 q 键：退出程序")
print("="*30)

img_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 切分左右图
    left_ori = frame[:, :640]
    right_ori = frame[:, 640:]

    # 校正
    left_rect, right_rect = corrector.correct(left_ori, right_ori)

    # 显示
    cv2.imshow("Left Rect", left_rect)
    cv2.imshow("Right Rect", right_rect)

    # 按键
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        print("退出")
        break

    elif key == ord('s'):
        img_count += 1
        # 保存到指定目录
        cv2.imwrite(os.path.join(SAVE_DIR, f"left_{img_count}.jpg"), left_rect)
        cv2.imwrite(os.path.join(SAVE_DIR, f"right_{img_count}.jpg"), right_rect)
        print(f"已保存：第 {img_count} 张")

cap.release()
cv2.destroyAllWindows()