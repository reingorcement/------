# -*- coding: utf-8 -*-

import numpy as np
import cv2

src = np.array([[54,1099],[1790,1104],[545,861],[1189,869]])   # left near, right near, left far, right far
dst = np.array([[6.635, 2.355],[6.635, -3.045],[12.960, 1.455],[12.960, -2.145]])

H,mask = cv2.findHomography(src,dst)

print(H)
