import cv2
import os
import numpy as np
import time
import shutil as sl


### cut image from video ###

'''
paths:

./video/
1_SandySoil, 2_BreakStone, 3_Mud
'''

#fil是指待切割的视频存放地址；dst是指切割所得照片的存放地址
fil = '../video/1706259044776.mp4'   # manually cut  路面1
dst = '../1706259044776v3/'
# fil = './video/2_SS/SS.mp4'   # manually cut  路面1
# dst = './video/image_org/2_SS/'
# fil = './video/3_ST/SST.mp4'   # manually cut  路面1
# dst = './video/image_org/3_ST/'
# fil = './video/ice.mp4'   # manually cut 路面2
# dst = './video/image_org/1_SandySoil/'
# fil = './video/DryAsphalt.avi'   # manually cut 路面3 视频地址
# dst = './video/image_org/2_BreakStone/'  #照片存放地址


cnt2_init = 1   # initial number should equal to the maximum current existing number in dst +1
cnt2 = cnt2_init
cnt = 0

# # manually cut
capture = cv2.VideoCapture(fil) 
while True:
    ret, img = capture.read()
    if img is None:
        print("%s is OK" % fil)
        break

    if cnt % 1 != 0:  # get 1 image in every xx frames 60 90
        cnt += 1
        continue

    #img=np.rot90(img) #本函数用于将所切割图片右转90度
    #img=np.rot90(img)
    # img=np.rot90(img)

    img = cv2.resize(img, (1920, 1200), interpolation=cv2.INTER_AREA)

    cv2.imwrite(dst + "%04d.jpg" % (cnt2), img)
    cnt2 += 1
    cnt += 1

print('Total frame is %d!'%cnt)
print('Total image is %d!'%(cnt2-cnt2_init))

