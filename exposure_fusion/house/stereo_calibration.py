"""
双目摄像头标定脚本
用于标定双目摄像头，得到内参矩阵、畸变系数、外参（旋转矩阵和平移向量）

使用方法：
1. 修改下方的棋盘格参数（CHESSBOARD_SIZE、SQUARE_SIZE）
2. 修改图像路径（IMAGES_PATH）
3. 运行脚本：python stereo_calibration.py
"""

import cv2
import numpy as np
import os
import glob


# ============================================
# 需要修改的参数
# ============================================

# 棋盘格参数
CHESSBOARD_SIZE = (6, 9)    # (每列内角点数, 每行内角点数) - 注意顺序！
SQUARE_SIZE = 25            # 单个格子的大小，单位：毫米

# 图像路径
IMAGES_PATH = r"D:\Grenoble\stage\stereo_calibration"

# 左右目文件夹名
LEFT_FOLDER = "left"
RIGHT_FOLDER = "right"

# 保存结果路径
SAVE_PATH = r"D:\Grenoble\stage\stereo_calibration\calibration_results"

# 图像扩展名（jpg/png/bmp等）
IMAGE_EXT = "jpg"


# ============================================
# 以下为标定逻辑
# ============================================

def find_chessboard_corners(images_path, pattern_size):
    """
    检测棋盘格角点
    
    Returns:
        objpoints: 3D世界坐标点
        imgpoints: 2D图像坐标点
        img_size: 图像尺寸
    """
    # 设置亚像素优化标准
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    
    # 准备对象点：(0,0,0), (1,0,0), (2,0,0) ....,(w-1,h-1,0)
    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
    objp = objp * SQUARE_SIZE
    
    # 存储所有图像的对象点和图像点
    objpoints = []   # 3D世界坐标点
    imgpoints = []   # 2D图像坐标点
    
    # 获取所有图像文件
    images = sorted(glob.glob(os.path.join(images_path, f"*.{IMAGE_EXT}")))
    
    if not images:
        print(f"错误：在 {images_path} 中没有找到 .{IMAGE_EXT} 图像")
        return None, None, None
    
    print(f"找到 {len(images)} 张图像")
    print(f"正在检测角点 (棋盘格大小: {pattern_size})...")
    
    img_size = None
    success_count = 0
    
    for idx, fname in enumerate(images):
        img = cv2.imread(fname)
        if img is None:
            print(f"  [{idx+1}/{len(images)}] 无法读取: {os.path.basename(fname)}")
            continue
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_size = gray.shape[::-1]  # (宽度, 高度)
        
        # 查找棋盘格角点
        ret, corners = cv2.findChessboardCorners(
            gray, pattern_size, 
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        
        if ret:
            success_count += 1
            # 亚像素优化
            corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            
            objpoints.append(objp)
            imgpoints.append(corners_refined)
            
            # 显示检测结果
            img_display = img.copy()
            cv2.drawChessboardCorners(img_display, pattern_size, corners_refined, ret)
            cv2.imshow('Chessboard Detection', img_display)
            cv2.waitKey(100)  # 每张图显示0.1秒
            
            print(f"  [{idx+1}/{len(images)}] ✓ 检测到角点: {os.path.basename(fname)}")
        else:
            print(f"  [{idx+1}/{len(images)}] ✗ 未检测到角点: {os.path.basename(fname)}")
    
    cv2.destroyAllWindows()
    print(f"\n成功检测角点: {success_count}/{len(images)}")
    
    if success_count < 5:
        print("警告：建议至少5张成功检测的图像才能得到好的结果！")
    
    return objpoints, imgpoints, img_size


def calibrate_single_camera(objpoints, imgpoints, img_size, camera_name):
    """
    标定单个摄像头
    
    Returns:
        mtx: 内参矩阵
        dist: 畸变系数
        rvecs: 旋转向量
        tvecs: 平移向量
    """
    print(f"\n--- 正在标定 {camera_name} 摄像头 ---")
    
    # 标定摄像头
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, img_size, None, None
    )
    
    # 计算重投影误差（越小越好）
    mean_error = 0
    for i in range(len(objpoints)):
        imgpoints2, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)
        error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
        mean_error += error
    
    mean_error = mean_error / len(objpoints)
    
    print(f"  内参矩阵 (mtx):")
    print(f"  [{mtx[0,0]:.4f}, {mtx[0,1]:.4f}, {mtx[0,2]:.4f}]")
    print(f"  [{mtx[1,0]:.4f}, {mtx[1,1]:.4f}, {mtx[1,2]:.4f}]")
    print(f"  [{mtx[2,0]:.4f}, {mtx[2,1]:.4f}, {mtx[2,2]:.4f}]")
    print(f"\n  畸变系数 (dist): {dist.ravel()}")
    print(f"\n  平均重投影误差: {mean_error:.6f} 像素")
    
    return mtx, dist, rvecs, tvecs


def calibrate_stereo(
    objpoints, 
    imgpoints_left, 
    imgpoints_right, 
    mtx_left, dist_left, 
    mtx_right, dist_right,
    img_size
):
    """
    双目摄像头标定
    
    Returns:
        R: 左右摄像头之间的旋转矩阵
        T: 左右摄像头之间的平移向量
        E: 本质矩阵
        F: 基础矩阵
        R1, R2: 左右目rectification旋转矩阵
        P1, P2: 左右目投影矩阵
        Q: 重投影矩阵（用于计算深度）
    """
    print("\n--- 正在进行双目标定 ---")
    
    # 双目标定
    ret, mtx_left, dist_left, mtx_right, dist_right, R, T, E, F = cv2.stereoCalibrate(
        objpoints,
        imgpoints_left,
        imgpoints_right,
        mtx_left, dist_left,
        mtx_right, dist_right,
        img_size,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5),
        flags=cv2.CALIB_FIX_INTRINSIC
    )
    
    print(f"  双目标定成功！")
    print(f"  旋转矩阵 R:\n{R}")
    print(f"\n  平移向量 T: {T.T[0]} (单位: 毫米)")
    print(f"  基线距离: {np.linalg.norm(T):.4f} 毫米")
    print(f"  本质矩阵 E:\n{E}")
    print(f"\n  基础矩阵 F:\n{F}")
    
    # 计算 rectification 参数
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        mtx_left, dist_left,
        mtx_right, dist_right,
        img_size, R, T,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0  # 0: 裁剪掉所有黑色边缘, 1: 保留所有像素
    )
    
    print(f"\n  左目rectification矩阵 R1:\n{R1}")
    print(f"\n  右目rectification矩阵 R2:\n{R2}")
    print(f"\n  左目投影矩阵 P1:\n{P1}")
    print(f"\n  右目投影矩阵 P2:\n{P2}")
    print(f"\n  重投影矩阵 Q:\n{Q}")
    
    return R, T, E, F, R1, R2, P1, P2, Q


def save_calibration_results(
    mtx_left, dist_left, 
    mtx_right, dist_right, 
    R, T, R1, R2, P1, P2, Q, 
    img_size
):
    """
    保存标定结果到文件
    """
    os.makedirs(SAVE_PATH, exist_ok=True)
    
    # 保存为 NumPy 格式
    results = {
        'mtx_left': mtx_left,
        'dist_left': dist_left,
        'mtx_right': mtx_right,
        'dist_right': dist_right,
        'R': R,
        'T': T,
        'R1': R1,
        'R2': R2,
        'P1': P1,
        'P2': P2,
        'Q': Q,
        'image_size': img_size
    }
    
    np.savez(os.path.join(SAVE_PATH, 'stereo_calibration.npz'), **results)
    
    # 保存为文本文件格式（方便MATLAB读取）
    np.savetxt(os.path.join(SAVE_PATH, 'mtx_left.txt'), mtx_left)
    np.savetxt(os.path.join(SAVE_PATH, 'dist_left.txt'), dist_left)
    np.savetxt(os.path.join(SAVE_PATH, 'mtx_right.txt'), mtx_right)
    np.savetxt(os.path.join(SAVE_PATH, 'dist_right.txt'), dist_right)
    np.savetxt(os.path.join(SAVE_PATH, 'R.txt'), R)
    np.savetxt(os.path.join(SAVE_PATH, 'T.txt'), T)
    np.savetxt(os.path.join(SAVE_PATH, 'R1.txt'), R1)
    np.savetxt(os.path.join(SAVE_PATH, 'R2.txt'), R2)
    np.savetxt(os.path.join(SAVE_PATH, 'P1.txt'), P1)
    np.savetxt(os.path.join(SAVE_PATH, 'P2.txt'), P2)
    np.savetxt(os.path.join(SAVE_PATH, 'Q.txt'), Q)
    
    # 保存为 YAML 格式
    fs = cv2.FileStorage(os.path.join(SAVE_PATH, 'stereo_calibration.yaml'), cv2.FILE_STORAGE_WRITE)
    fs.write("mtx_left", mtx_left)
    fs.write("dist_left", dist_left)
    fs.write("mtx_right", mtx_right)
    fs.write("dist_right", dist_right)
    fs.write("R", R)
    fs.write("T", T)
    fs.write("R1", R1)
    fs.write("R2", R2)
    fs.write("P1", P1)
    fs.write("P2", P2)
    fs.write("Q", Q)
    fs.write("image_size", img_size)
    fs.release()
    
    print(f"\n标定结果已保存到: {SAVE_PATH}")
    print("文件列表:")
    for f in sorted(os.listdir(SAVE_PATH)):
        print(f"  - {f}")


def test_undistortion(img_path, mtx, dist, camera_name):
    """
    测试畸变校正效果
    """
    img = cv2.imread(img_path)
    if img is None:
        return
    
    h, w = img.shape[:2]
    
    # 获取最佳的新相机矩阵（去畸变）
    newcameramtx, roi = cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), 1, (w, h))
    
    # 去畸变
    undistorted = cv2.undistort(img, mtx, dist, None, newcameramtx)
    
    # 显示对比
    display = np.hstack([img, undistorted])
    cv2.putText(display, "Original", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(display, "Undistorted", (w + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    cv2.imshow(f'{camera_name} - Distortion Test', display)
    cv2.waitKey(2000)
    cv2.destroyAllWindows()


def main():
    """
    主函数：执行双目标定
    """
    print("=" * 60)
    print("  双目摄像头标定程序")
    print("=" * 60)
    print(f"\n参数设置:")
    print(f"  棋盘格尺寸: {CHESSBOARD_SIZE} (列×行)")
    print(f"  格子大小: {SQUARE_SIZE} 毫米")
    print(f"  左目图像: {os.path.join(IMAGES_PATH, LEFT_FOLDER)}")
    print(f"  右目图像: {os.path.join(IMAGES_PATH, RIGHT_FOLDER)}")
    print("\n" + "=" * 60)
    
    # ============================================
    # 步骤1：检测左目角点
    # ============================================
    print("\n[步骤1] 检测左目图像角点...")
    left_path = os.path.join(IMAGES_PATH, LEFT_FOLDER)
    objpoints_left, imgpoints_left, img_size_left = find_chessboard_corners(left_path, CHESSBOARD_SIZE)
    
    if objpoints_left is None:
        print("错误：左目角点检测失败")
        return
    
    # ============================================
    # 步骤2：检测右目角点
    # ============================================
    print("\n[步骤2] 检测右目图像角点...")
    right_path = os.path.join(IMAGES_PATH, RIGHT_FOLDER)
    objpoints_right, imgpoints_right, img_size_right = find_chessboard_corners(right_path, CHESSBOARD_SIZE)
    
    if objpoints_right is None:
        print("错误：右目角点检测失败")
        return
    
    # 确保左右目检测的图像数量一致
    min_count = min(len(imgpoints_left), len(imgpoints_right))
    print(f"\n取较少的 {min_count} 对图像进行标定")
    
    objpoints_left = objpoints_left[:min_count]
    imgpoints_left = imgpoints_left[:min_count]
    objpoints_right = objpoints_right[:min_count]
    imgpoints_right = imgpoints_right[:min_count]
    
    # ============================================
    # 步骤3：分别标定左右目
    # ============================================
    print("\n[步骤3] 标定左目摄像头...")
    mtx_left, dist_left, _, _ = calibrate_single_camera(
        objpoints_left, imgpoints_left, img_size_left, "左目"
    )
    
    print("\n[步骤3] 标定右目摄像头...")
    mtx_right, dist_right, _, _ = calibrate_single_camera(
        objpoints_right, imgpoints_right, img_size_right, "右目"
    )
    
    # ============================================
    # 步骤4：双目联合标定
    # ============================================
    print("\n[步骤4] 双目联合标定...")
    R, T, E, F, R1, R2, P1, P2, Q = calibrate_stereo(
        objpoints_left, imgpoints_left, imgpoints_right,
        mtx_left, dist_left, mtx_right, dist_right, img_size_left
    )
    
    # ============================================
    # 步骤5：保存结果
    # ============================================
    print("\n[步骤5] 保存标定结果...")
    save_calibration_results(
        mtx_left, dist_left,
        mtx_right, dist_right,
        R, T, R1, R2, P1, P2, Q, img_size_left
    )
    
    # ============================================
    # 步骤6：测试畸变校正
    # ============================================
    print("\n[步骤6] 测试畸变校正效果...")
    left_images = sorted(glob.glob(os.path.join(left_path, f"*.{IMAGE_EXT}")))
    right_images = sorted(glob.glob(os.path.join(right_path, f"*.{IMAGE_EXT}")))
    
    if left_images and right_images:
        print("  测试左目畸变校正...")
        test_undistortion(left_images[0], mtx_left, dist_left, "Left Camera")
        
        print("  测试右目畸变校正...")
        test_undistortion(right_images[0], mtx_right, dist_right, "Right Camera")
    
    print("\n" + "=" * 60)
    print("  标定完成！")
    print("=" * 60)
    print("\n关键参数总结:")
    print(f"  左目焦距 (fx, fy): ({mtx_left[0,0]:.2f}, {mtx_left[1,1]:.2f})")
    print(f"  左目主点 (cx, cy): ({mtx_left[0,2]:.2f}, {mtx_left[1,2]:.2f})")
    print(f"  右目焦距 (fx, fy): ({mtx_right[0,0]:.2f}, {mtx_right[1,1]:.2f})")
    print(f"  右目主点 (cx, cy): ({mtx_right[0,2]:.2f}, {mtx_right[1,2]:.2f})")
    print(f"  基线距离: {np.linalg.norm(T):.2f} 毫米")
    print("\n这些参数可以直接用于后续的双目视觉、深度计算等应用。")


if __name__ == "__main__":
    main()
