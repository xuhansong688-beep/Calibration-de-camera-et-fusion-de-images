# -*- coding: utf-8 -*-
"""
Created on Tue Jun  9 20:04:46 2026

@author: LENOVO
"""


import cv2
import numpy as np

class StereoCorrector:
    def __init__(self, 
                 mtx_left, dist_left, 
                 mtx_right, dist_right, 
                 R, T, 
                 width=640, height=480):
        """
        初始化双目校正器
        :param mtx_left: 左相机内参 3x3
        :param dist_left: 左畸变 1x5
        :param mtx_right: 右相机内参 3x3
        :param dist_right: 右畸变 1x5
        :param R: 旋转矩阵 3x3
        :param T: 平移向量 3x1
        :param width: 单目宽度
        :param height: 单目高度
        """
        self.size = (width, height)

        # 计算立体校正矩阵
        R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
            mtx_left, dist_left,
            mtx_right, dist_right,
            self.size, R, T,
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=0
        )

        # 预计算映射表
        self.map1x, self.map1y = cv2.initUndistortRectifyMap(
            mtx_left, dist_left, R1, P1, self.size, cv2.CV_32FC1)
        self.map2x, self.map2y = cv2.initUndistortRectifyMap(
            mtx_right, dist_right, R2, P2, self.size, cv2.CV_32FC1)

    def correct(self, left_img, right_img):
        """
        输入左右原图 → 输出校正后的左右图
        """
        left_rect = cv2.remap(left_img, self.map1x, self.map1y, cv2.INTER_LINEAR)
        right_rect = cv2.remap(right_img, self.map2x, self.map2y, cv2.INTER_LINEAR)
        return left_rect, right_rect


mtx_left = np.array([
    [227.462898082030,  0.0, 319.748065483048],
    [0.0, 227.364122515967, 244.549205354190],
    [0.0, 0.0, 1.0]
], dtype=np.float64)

dist_left = np.array([-0.00219268238695681, 0.0342220767145964, 
                     -0.00171881351128178,-0.00476019960597698, 0.0], dtype=np.float64)

mtx_right = np.array([
    [228.595251721044,  0.0, 300.488223273537],
    [0.0, 227.594963003760, 260.110805021162],
    [0.0, 0.0, 1.0]
], dtype=np.float64)

dist_right = np.array([0.00631464206948687, 0.0262843864479193, 
                       0.00124710840818019, -0.00271568714827050, 0.0], dtype=np.float64)
'''
R = np.array([
    [0.999894315100035, -0.000239380790749388, -0.0145362074651538],
    [0.000172371108869920, 1.0, -0.00461092419061328],
    [0.0145371564906552, 0.00460793126335191, 0.999883712263901]
], dtype=np.float64)

'''

R = np.array([
    [0.999894315100035, 0.000172371108869920, 0.0145371564906552],
    [-0.000239380790749388, 1.0, 0.00460793126335191],
    [-0.0145362074651538, -0.00461092419061328, 0.999883712263901]
], dtype=np.float64)


T = np.array([[61.9817360360714], [0.440792473594497], [-1.75918702701592]], dtype=np.float64)

# 全局校正器（初始化一次）
corrector = StereoCorrector(mtx_left, dist_left, mtx_right, dist_right, R, T)