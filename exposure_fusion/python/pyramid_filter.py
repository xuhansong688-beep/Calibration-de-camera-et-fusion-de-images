"""Pyramid Filter Module"""
import numpy as np

def pyramid_filter():
    """Returns 5-tap low pass filter"""
    return np.array([0.0625, 0.25, 0.375, 0.25, 0.0625])
