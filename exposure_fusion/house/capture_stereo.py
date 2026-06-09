"""
双目摄像头同步拍照脚本
每秒同时拍摄左右目一次，持续20秒，分文件夹存储

使用方法：
1. 设置 save_path 为你的保存路径
2. 运行脚本
3. 20秒内移动棋盘格，采集不同角度的图像
"""

import cv2
import os
import time
from datetime import datetime


def capture_stereo_images(
    save_path=r"D:\Grenoble\stage\image",
    duration=20,
    interval=1,
    camera_width=1280,
    camera_height=480
):
    """
    双目摄像头同步拍照
    
    Parameters:
        save_path: 保存路径
        duration: 拍照持续时间（秒）
        interval: 拍照间隔（秒）
        camera_width: 摄像头宽度（双目拼接模式）
        camera_height: 摄像头高度
    """
    
    # 创建保存文件夹
    left_folder = os.path.join(save_path, "left")
    right_folder = os.path.join(save_path, "right")
    
    os.makedirs(left_folder, exist_ok=True)
    os.makedirs(right_folder, exist_ok=True)
    
    print(f"保存路径: {save_path}")
    print(f"左目文件夹: {left_folder}")
    print(f"右目文件夹: {right_folder}")
    print(f"持续时间: {duration} 秒")
    print(f"拍照间隔: {interval} 秒")
    print()
    
    # 打开摄像头
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    
    if not cap.isOpened():
        print("错误：无法打开摄像头！")
        return
    
    # 设置摄像头分辨率（双目拼接模式）
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, camera_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, camera_height)
    
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"摄像头分辨率: {actual_width}x{actual_height}")
    
    # 计算分割位置
    mid_x = actual_width // 2
    left_width = mid_x
    right_width = actual_width - mid_x
    
    print(f"左目区域: 0 ~ {mid_x}")
    print(f"右目区域: {mid_x} ~ {actual_width}")
    print()
    
    # 预热摄像头（读取几帧）
    print("预热摄像头...")
    for _ in range(5):
        ret, frame = cap.read()
        if ret:
            pass
    print("预热完成！")
    print()
    print("开始拍照...")
    print("-" * 50)
    
    # 开始拍照
    start_time = time.time()
    image_count = 0
    
    while True:
        elapsed = time.time() - start_time
        
        if elapsed >= duration:
            break
        
        # 读取一帧
        ret, frame = cap.read()
        
        if not ret:
            print(f"警告：无法读取帧 (时间: {elapsed:.1f}s)")
            continue
        
        # 分割左右目
        left_frame = frame[:, :mid_x]
        right_frame = frame[:, mid_x:]
        
        # 每秒保存一次
        if elapsed >= image_count * interval:
            image_count += 1
            
            # 生成文件名（带时间戳）
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            left_filename = f"left_{timestamp}.jpg"
            right_filename = f"right_{timestamp}.jpg"
            
            # 保存路径
            left_path = os.path.join(left_folder, left_filename)
            right_path = os.path.join(right_folder, right_filename)
            
            # 保存图像
            cv2.imwrite(left_path, left_frame)
            cv2.imwrite(right_path, right_frame)
            
            print(f"[{elapsed:.1f}s] 保存第 {image_count} 张: {left_filename}, {right_filename}")
            
            # 预览当前画面
            preview = cv2.hconcat([left_frame, right_frame])
            cv2.putText(
                preview, 
                f"Time: {elapsed:.1f}s | Count: {image_count}", 
                (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                1, 
                (0, 255, 0), 
                2
            )
            cv2.imshow('Preview (Left | Right)', preview)
            cv2.waitKey(1)
        
        # 显示剩余时间
        remaining = duration - elapsed
        if int(remaining) != int(duration - (elapsed - 1)):
            print(f"剩余时间: {int(remaining)} 秒...")
    
    print("-" * 50)
    print(f"拍照完成！共保存 {image_count} 组图像")
    
    # 释放资源
    cap.release()
    cv2.destroyAllWindows()
    
    # 统计保存的文件
    left_files = [f for f in os.listdir(left_folder) if f.endswith('.jpg')]
    right_files = [f for f in os.listdir(right_folder) if f.endswith('.jpg')]
    
    print()
    print("=" * 50)
    print("拍照统计:")
    print(f"  左目图像: {len(left_files)} 张")
    print(f"  右目图像: {len(right_files)} 张")
    print(f"  保存位置: {save_path}")
    print("=" * 50)
    
    return save_path, len(left_files)


if __name__ == "__main__":
    # ============================================
    # 在这里修改你的保存路径
    # ============================================
    save_path = r"D:\Grenoble\stage\stereo_calibration"
    
    # 或者让用户输入
    # save_path = input("请输入保存路径: ").strip()
    
    # 开始拍照
    capture_stereo_images(
        save_path=save_path,
        duration=20,      # 持续20秒
        interval=1,       # 每秒拍一张
        camera_width=1280, # 双目拼接宽度
        camera_height=480  # 双目拼接高度
    )
