"""
双目摄像头实时畸变矫正 + 双目立体校正
使用MATLAB标定的参数对摄像头进行实时处理

使用方法：
1. 在下方填入从MATLAB获得的标定参数
2. 运行：python stereo_undistort.py
"""

import cv2
import numpy as np


# ============================================
# 从 MATLAB 获得的标定参数（请在这里修改）
# ============================================

# 左目内参矩阵 (3x3)
# MATLAB的cameraMatrix是3x3，格式:
# [ fx,  0,  0 ]
# [  0, fy,  0 ]
# [ cx, cy,  1 ]   <- 注意：MATLAB的格式是这样的
# 需要转成OpenCV格式:
# [ fx,  0, cx ]
# [  0, fy, cy ]
# [  0,  0,  1 ]

# 例如：从 MATLAB cameraParameters.IntrinsicMatrix 复制
# MATLAB 格式（需要注意转置！）
# 假设 MATLAB 返回的是:
# IntrinsicMatrix = 
#   [ 640.5,    0,    0 ]
#   [    0, 640.5,    0 ]
#   [ 320.0, 240.0, 1.0 ]
#
# 在 OpenCV 中使用时，要转置！

# 左目内参矩阵 (OpenCV格式，不需要转置)
mtx_left = np.array([
    [227.462898082030,  0.0, 319.748065483048],
    [  0.0, 227.364122515967, 244.549205354190],
    [  0.0,   0.0,   1.0]
], dtype=np.float64)

# 左目畸变系数 [k1, k2, p1, p2, k3]
# 从 MATLAB cameraParameters.RadialDistortion 和 TangentialDistortion 获取
# MATLAB的径向畸变: [k1, k2] 或 [k1, k2, k3]
# MATLAB的切向畸变: [p1, p2]
# OpenCV需要的格式: [k1, k2, p1, p2, k3]
dist_left = np.array([-0.00219268238695681, 0.0342220767145964, -0.00171881351128178,-0.00476019960597698, 0.0], dtype=np.float64)


# 右目内参矩阵
mtx_right = np.array([
    [228.595251721044,  0.0, 300.488223273537],
    [  0.0, 227.594963003760, 260.110805021162],
    [  0.0,   0.0,   1.0]
], dtype=np.float64)

# 右目畸变系数
dist_right = np.array([0.00631464206948687, 0.0262843864479193, 0.00124710840818019, -0.00271568714827050, 0.0], dtype=np.float64)


# 双目外参（MATLAB的stereoParameters）
# MATLAB的RotationOfCamera2: 右目相对于左目的旋转矩阵
# MATLAB的TranslationOfCamera2: 右目相对于左目的平移向量
#
# 注意：MATLAB的旋转矩阵通常是 R_MATLAB (3x3)
# OpenCV的 R 是从左目坐标系到右目坐标系的旋转
# 如果 MATLAB 给的是 R_ofCamera2, 需要确认其方向
# 一般直接使用即可

# 旋转矩阵 R (3x3): 左目到右目的旋转
R = np.array([
    [0.999894315100035, 0.000172371108869920, 0.0145371564906552],
    [-0.000239380790749388, 1.0, 0.00460793126335191],
    [-0.0145362074651538, -0.00461092419061328, 0.999883712263901]
], dtype=np.float64)

# 平移向量 T (3x1): 左目到右目的平移（单位: 毫米）
T = np.array([[61.9817360360714], [0.440792473594497], [-1.75918702701592]], dtype=np.float64)  # 假设基线120mm


# 摄像头分辨率
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 480

# 左目/右目的实际分辨率（分割后）
SINGLE_WIDTH = CAMERA_WIDTH // 2  # 640
SINGLE_HEIGHT = CAMERA_HEIGHT     # 480

# ============================================
# 处理逻辑
# ============================================

def precompute_maps(mtx, dist, R_rect, P_rect, image_size):
    """
    预计算畸变矫正和立体校正的映射表
    
    Parameters:
        mtx: 内参矩阵
        dist: 畸变系数
        R_rect: rectification旋转矩阵
        P_rect: rectification投影矩阵
        image_size: (width, height)
    
    Returns:
        map1, map2: 映射表
    """
    map1, map2 = cv2.initUndistortRectifyMap(
        mtx, dist, R_rect, P_rect,
        image_size, cv2.CV_32FC1
    )
    return map1, map2


def main():
    """
    主函数：实时处理摄像头图像
    """
    print("=" * 60)
    print("  双目摄像头实时畸变校正 + 立体校正")
    print("=" * 60)
    print()
    
    print("使用的标定参数:")
    print(f"  左目内参矩阵:\n{mtx_left}")
    print(f"\n  左目畸变系数: {dist_left.ravel()}")
    print(f"\n  右目内参矩阵:\n{mtx_right}")
    print(f"\n  右目畸变系数: {dist_right.ravel()}")
    print(f"\n  旋转矩阵 R:\n{R}")
    print(f"\n  平移向量 T: {T.T[0]} (单位: 毫米)")
    print(f"  基线距离: {np.linalg.norm(T):.2f} 毫米")
    print()
    
    # 图像尺寸
    image_size = (SINGLE_WIDTH, SINGLE_HEIGHT)
    
    # 计算双目 rectification 矩阵
    # stereoRectify 需要左目和右目的参数
    # 这里我们假设已经从 MATLAB 得到了 R 和 T
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        mtx_left, dist_left,
        mtx_right, dist_right,
        image_size, R, T,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0  # 0: 去除所有黑色边缘
    )
    
    print("Rectification 矩阵:")
    print(f"  R1 (左目):\n{R1}")
    print(f"\n  R2 (右目):\n{R2}")
    print(f"\n  P1 (左目投影):\n{P1}")
    print(f"\n  P2 (右目投影):\n{P2}")
    print(f"\n  Q (重投影矩阵):\n{Q}")
    print()
    
    # 预计算映射表
    print("正在预计算映射表...")
    map1_left, map2_left = precompute_maps(mtx_left, dist_left, R1, P1, image_size)
    map1_right, map2_right = precompute_maps(mtx_right, dist_right, R2, P2, image_size)
    print("映射表预计算完成！")
    print()
    
    # 打开摄像头
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("错误：无法打开摄像头！")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    mid_x = actual_width // 2
    
    print(f"摄像头分辨率: {actual_width}x{actual_height}")
    print(f"分割位置: {mid_x}")
    print()
    print("开始实时处理...")
    print("按 'q' 键退出")
    print("按 's' 键保存当前帧")
    print("按 'h' 键切换水平/垂直堆叠显示")
    print("=" * 60)
    print()
    
    horizontal_layout = True  # 水平还是垂直显示
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("警告：无法读取帧")
            continue
        
        # 分割左右目
        left_frame = frame[:, :mid_x]
        right_frame = frame[:, mid_x:]
        
        # 畸变矫正 + 立体校正
        left_undistorted = cv2.remap(
            left_frame, map1_left, map2_left,
            cv2.INTER_LINEAR
        )
        right_undistorted = cv2.remap(
            right_frame, map1_right, map2_right,
            cv2.INTER_LINEAR
        )
        
        # 叠加显示：原图 vs 去畸变
        # 左目
        left_compare = np.hstack([left_frame, left_undistorted])
        cv2.putText(left_compare, "Left Original", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(left_compare, "Left Undistorted", (SINGLE_WIDTH + 10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # 右目
        right_compare = np.hstack([right_frame, right_undistorted])
        cv2.putText(right_compare, "Right Original", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(right_compare, "Right Undistorted", (SINGLE_WIDTH + 10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # 立体校正后的左右目拼接（用于显示极线）
        stereo_rectified = np.hstack([left_undistorted, right_undistorted])
        
        # 绘制水平参考线（验证立体校正效果）
        for line_y in range(50, actual_height, 100):
            cv2.line(stereo_rectified, (0, line_y), (2 * SINGLE_WIDTH, line_y), 
                    (0, 255, 255), 1)
        
        cv2.putText(stereo_rectified, "Stereo Rectified (yellow lines = epipolar lines)",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # 显示窗口
        if horizontal_layout:
            # 上下堆叠显示
            top_display = np.hstack([left_compare, right_compare])
            cv2.imshow('Camera: Original vs Undistorted', top_display)
        else:
            # 只显示去畸变后的双目
            combined = np.hstack([left_undistorted, right_undistorted])
            cv2.imshow('Undistorted Stereo', combined)
        
        cv2.imshow('Stereo Rectified (Epipolar Lines)', stereo_rectified)
        
        frame_count += 1
        if frame_count % 30 == 0:
            print(f"  已处理 {frame_count} 帧...")
        
        # 键盘控制
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            print("\n用户退出...")
            break
        elif key == ord('s'):
            # 保存当前帧
            filename = f"stereo_frame_{frame_count:06d}.jpg"
            left_filename = f"left_{frame_count:06d}.jpg"
            right_filename = f"right_{frame_count:06d}.jpg"
            
            cv2.imwrite(left_filename, left_undistorted)
            cv2.imwrite(right_filename, right_undistorted)
            cv2.imwrite(filename, stereo_rectified)
            
            print(f"  保存: {left_filename}, {right_filename}, {filename}")
        elif key == ord('h'):
            horizontal_layout = not horizontal_layout
            print(f"  切换显示模式: {'水平堆叠' if horizontal_layout else '仅去畸变'}")
    
    # 释放资源
    cap.release()
    cv2.destroyAllWindows()
    
    print()
    print("=" * 60)
    print(f"处理完成！共处理 {frame_count} 帧")
    print("=" * 60)


if __name__ == "__main__":
    # ============================================
    # 如果需要从文件读取参数，可以在这里修改
    # ============================================
    
    # 例如：从 .txt 文件读取
    # mtx_left = np.loadtxt('mtx_left.txt')
    # dist_left = np.loadtxt('dist_left.txt')
    # mtx_right = np.loadtxt('mtx_right.txt')
    # dist_right = np.loadtxt('dist_right.txt')
    # R = np.loadtxt('R.txt')
    # T = np.loadtxt('T.txt')
    
    main()
