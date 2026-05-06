import time
import numpy as np
import cv2


while 1:
    img = cv2.imread('./img_test/1.jpeg')

    # cv2.imshow('img', img)
    # cv2.waitKey(1)
    
    t1 = time.time()
    
    # imgbyte = img
    # img1 = cv2.imread('./img_test/1.jpeg')
    
    imgbyte = cv2.imencode('.jpg', img)[1]
    imgbyte = np.array(imgbyte.reshape(len(imgbyte)))
    imgbyte = list(imgbyte)

    img = cv2.imdecode(np.array(imgbyte).astype(np.uint8), 1)

    t2 = time.time()
    print(t2-t1)
    
    
    cv2.imshow('img', img)
    cv2.waitKey(1)
    
    



