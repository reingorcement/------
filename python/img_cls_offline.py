# -*- coding: UTF-8 -*-

import threading
import time
import sys
sys.path.insert(0, ".")
sys.path.append('../include')
sys.path.append('./net')
from zerocm import ZCM
from MsgCanInfoSignal import MsgCanInfoSignal
from CompressedImage1 import CompressedImage1
from result_img import result_img
from result_fusion import result_fusion

from torchvision import transforms, utils
import torch, cv2, os, argparse, numpy as np
#from pypylon import pylon
import torch.nn.functional as F
from pdb import set_trace as b
from ProjectiveTransformation import ProjTrans, getcvH, InvProjTrans, Traj1, ImgSecExtract
from PIL import Image
from collections import OrderedDict
import ShuffleNet_2 as ShuffleNet2
import ShuffleNet_3 as ShuffleNet3
import ShuffleNet_5 as ShuffleNet5
import scipy.io
###############flir###############
# import os
# import PySpin
# import sys
# import cv2
# import numpy as np
# import time


####### Mode Selecting #######
MODE = 2    # 1-Default, 2-East Dry Mode, Otherwise-Configure;

####### global variables #######
# threads
ImgLock = threading.Lock()
CANLock = threading.Lock()
ResultLock = threading.Lock()
threads = []

# camera info
W_cam = 1920
H_cam = 1200

xmin, xmax = 6.5, 12.5
ymin, ymax = -2.25, 2.25

H = np.array([[ 2.50940759e-04,  2.18161348e-03, -8.99122280e+00],
              [ 2.96795337e-03, -3.99352574e-04, -2.05688743e+00],
              [ 4.39937733e-05, -1.81446600e-03,  1.00000000e+00]])

H_inv = np.linalg.inv(H)

p = ProjTrans(xmin, xmax, ymin, ymax, H)
p_fl = (p[0][:]).astype(np.int16)
p_fr = (p[1][:]).astype(np.int16)
p_rl = (p[2][:]).astype(np.int16)
p_rr = (p[3][:]).astype(np.int16)

# Bird view image
# w, h = 714, 420
w, h = 360, 480
x_step = (xmax - xmin) / (h-1)
y_step = (ymax - ymin) / (w-1)

# image sections
num_sec = 8

# vehicle parameters
lf = 1.156
lr = 1.149
WheelTrack = 1.356
gear_ratio = 16.68
delta_f_thres = 120.0 / gear_ratio * np.pi / 180

# ShuffleNet
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

if MODE==1:
    dir_Classify = "model/ShuffleNet_0412_32.pkl"
    net_Classify = ShuffleNet5.ShuffleNetG3()
    # class2theta = {0:1.0, 1:0.8, 2:0.9, 3:0.7, 4:0.45}
    n_cls = 5
    cls_trans = {0:0, 1:1, 2:2, 3:3, 4:4}
elif MODE==2:
    dir_Classify = "model/ShuffleNet_0126_East_2cls_1Dry_5Low_Epoch9.pkl"
    net_Classify = ShuffleNet2.ShuffleNetG3()
    # class2theta = {0:1.0, 1:0.45}
    n_cls = 2
    cls_trans = {0:0, 1:4}
else:
    dir_Classify = "model/ShuffleNet_0307_33.pkl"
    net_Classify = ShuffleNet3.ShuffleNetG3()
    # class2theta = {0:1.0, 1:0.15, 2:0.35}
    n_cls = 3
    cls_trans = {0:0, 1:1, 2:2}

net_Classify = torch.load(dir_Classify, map_location='cuda:0')
net_Classify.to(device)
net_Classify.eval()
tf_Classify =transforms.Compose([transforms.Resize(64)
                              ,transforms.CenterCrop(64)
                              ,transforms.ToTensor()
                              ,transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

# calibration parameters
v_bias = 0.0   # km/h; normally 0; can be set to a certain value when testing without driving

# variables that need to be changed in real-time
image_get = np.ones((H_cam, W_cam, 3), dtype=np.uint8)
time_img = 0.0
v = 0.0
SWangle = 0.0
delta_f = 0.0   # front wheel angle
delta_r = 0.0   # rear wheel angle
# classification result
image_result = 0
# weight for emission of image
Xi = np.zeros((128,128), dtype=np.float64)   # interpolation breakpoints
Yi = np.zeros((128,128), dtype=np.float64)
avg1 = np.zeros((128,128), dtype=np.float64)   # interpolation values

savepath = 0

# visualization
GL_image_bv = np.zeros((h, w, 3), dtype=np.uint8)
GL_xs_traj1 = []   # trajectory points
GL_ys_traj1 = []
GL_xs_traj2 = []
GL_ys_traj2 = []
GL_xs_bv_sec1 = []   # idelta_f
GL_ys_bv_sec1 = []
GL_xs_bv_sec2 = []   # idelta_f
GL_ys_bv_sec2 = []
GL_Xs_bv_sec1 = []
GL_Ys_bv_sec1 = []
GL_Xs_bv_sec2 = []
GL_Ys_bv_sec2 = []
GL_predicted = []
GL_predicted_L = []
GL_predicted_R = []
GL_softmax_L = []
GL_softmax_R = []
GL_numL = 0
GL_numR = 0
GL_numLR = 0
GL_numL_fusion = 0
GL_numR_fusion = 0
GL_result_fusion_L =[]
GL_result_fusion_R =[]

# zcm handler
def handler_CAN(channel, msg):
    global v, delta_f, delta_r, SWangle

    CANLock.acquire()
    v = (msg.Vx_INS_SMotion_ms * 3.6 + v_bias) / 3.6
    SWangle = msg.SWangle_deg
    delta_f = msg.SWangle_deg / gear_ratio * np.pi / 180
    delta_r = 0.0
    CANLock.release()

def handler_fusion_result(channel, msg):
    global GL_result_fusion_L, GL_result_fusion_R, GL_numL_fusion, GL_numR_fusion
    ResultLock.acquire()
    GL_result_fusion_L = msg.buf_L
    GL_result_fusion_R = msg.buf_R
    GL_numL_fusion = msg.len_buf_L
    GL_numR_fusion = msg.len_buf_R
    ResultLock.release()

def handler_img(channel, msg):   # newest
    global image_get, time_img
    # print("4. Receiving image in: ", time.time())
    t = msg.timestamp
    buf = msg.buf
    img = cv2.imdecode(np.array(buf).astype(np.uint8), 1)
    
    ImgLock.acquire()
    image_get = img
    time_img = t
    ImgLock.release()
    

class Visualization_fusion(threading.Thread):
    def __init__(self, threadID, name):
        threading.Thread.__init__(self)
        self.threadID = threadID
        self.name = name

    def run(self):
        global GL_image_bv, GL_predicted, image_get
        global GL_xs_traj1, GL_ys_traj1, GL_xs_traj2, GL_ys_traj2, GL_xs_bv_sec1, GL_ys_bv_sec1, GL_xs_bv_sec2, GL_ys_bv_sec2
        global GL_numL, GL_numR, GL_numLR
        global delta_f
        
        global GL_result_fusion_L, GL_result_fusion_R
        global GL_numL_fusion, GL_numR_fusion

        while 1:

            t_start = time.time()

            ResultLock.acquire()
            img_bv_draw = GL_image_bv.astype(np.uint8)
            xs_traj1 = GL_xs_traj1  # trajectory points
            ys_traj1 = GL_ys_traj1
            xs_traj2 = GL_xs_traj2
            ys_traj2 = GL_ys_traj2
            xs_bv_sec1 = GL_xs_bv_sec1  # img_sec points
            ys_bv_sec1 = GL_ys_bv_sec1
            xs_bv_sec2 = GL_xs_bv_sec2
            ys_bv_sec2 = GL_ys_bv_sec2
            predicted = GL_predicted
            predicted_L = GL_result_fusion_L
            predicted_R = GL_result_fusion_R
            num_L = GL_numL_fusion
            num_R = GL_numR_fusion
            num_LR = GL_numL_fusion + GL_numR_fusion

            ResultLock.release()
            
            ImgLock.acquire()
            img_pv = image_get.astype(np.uint8)
            ImgLock.release()

            w_sec = h / num_sec
            
            if len(xs_traj1)<=1:
                pass
            else:
                for i in range(len(xs_traj1) - 1):   # trajectory left
                    try:
                        cv2.line(img_bv_draw, (xs_traj1[i], ys_traj1[i]), (xs_traj1[i + 1], ys_traj1[i + 1]), (0, 0, 255), thickness=2)
                    except:
                        pass
 
            if len(xs_traj2)<=1:
                pass
            else:
                for i in range(len(xs_traj2) - 1):   # trajectory right
                    try:
                        cv2.line(img_bv_draw, (xs_traj2[i], ys_traj2[i]), (xs_traj2[i + 1], ys_traj2[i + 1]), (0, 0, 255), thickness=2)
                    except:
                        pass

            if num_L<1:
                pass
            else:
                for i in range(num_L):   # img sec left
                    try:
                        cv2.rectangle(img_bv_draw, (int(xs_bv_sec1[i] - w_sec / 2), int(ys_bv_sec1[i] - w_sec / 2)),
                                    (int(xs_bv_sec1[i] + w_sec / 2), int(ys_bv_sec1[i] + w_sec / 2)), (0, 255, 0))
                    except:
                        pass
            
            if num_R<1:
                pass
            else:      
                for i in range(num_R):   # img sec right
                    try:
                        cv2.rectangle(img_bv_draw, (int(xs_bv_sec2[i] - w_sec / 2), int(ys_bv_sec2[i] - w_sec / 2)),
                                    (int(xs_bv_sec2[i] + w_sec / 2), int(ys_bv_sec2[i] + w_sec / 2)), (0, 255, 0))
                    except:
                        pass
            
            if num_L<1:
                pass
            else:
                for i in range(num_L):   # result left
                    try:
                        cv2.putText(img_bv_draw, str(int(predicted[i])), (int(xs_bv_sec1[i] - w_sec), int(ys_bv_sec1[i] + 10)),
                                    cv2.FONT_HERSHEY_PLAIN, 1.5, (0, 0, 255), 2)
                    except:
                        pass
            
            if num_LR<1 or num_LR-num_L<1:
                pass
            else:
                for i in range(num_L, num_LR):   # result right
                    try:
                        cv2.putText(img_bv_draw, str(int(predicted[i])), (int(xs_bv_sec2[i - num_L] + w_sec * 0.6), int(ys_bv_sec2[i - num_L] + 10)),
                                    cv2.FONT_HERSHEY_PLAIN, 1.5, (0, 0, 255), 2)
                    except:
                        pass
            img_bv_draw1 = cv2.resize(img_bv_draw,dsize=(w,h))
            cv2.imshow("img_bv", img_bv_draw1)
            cv2.imshow("img_pv",cv2.resize(img_pv,dsize=(640,400)))
            cv2.waitKey(1)
            # print('imgshow success')

            t = time.time()-t_start
            if t<=0.03:
                time.sleep(0.03-t)


class Visualization(threading.Thread):
    def __init__(self, threadID, name):
        threading.Thread.__init__(self)
        self.threadID = threadID
        self.name = name

    def run(self):
        global GL_image_bv, GL_predicted
        global GL_xs_traj1, GL_ys_traj1, GL_xs_traj2, GL_ys_traj2, GL_xs_bv_sec1, GL_ys_bv_sec1, GL_xs_bv_sec2, GL_ys_bv_sec2
        global GL_numL, GL_numR, GL_numLR
        global delta_f

        while 1:

            t_start = time.time()

            ResultLock.acquire()
            img_bv_draw = GL_image_bv.astype(np.uint8)
            xs_traj1 = GL_xs_traj1  # trajectory points
            ys_traj1 = GL_ys_traj1
            xs_traj2 = GL_xs_traj2
            ys_traj2 = GL_ys_traj2
            xs_bv_sec1 = GL_xs_bv_sec1  # img_sec points
            ys_bv_sec1 = GL_ys_bv_sec1
            xs_bv_sec2 = GL_xs_bv_sec2
            ys_bv_sec2 = GL_ys_bv_sec2
            predicted = GL_predicted
            num_L = GL_numL
            num_R = GL_numR
            num_LR = GL_numLR

            ResultLock.release()
            
            ImgLock.acquire()
            img_pv = image_get.astype(np.uint8)
            ImgLock.release()

            w_sec = h / num_sec
            
            if len(xs_traj1)<=1:
                pass
            else:
                for i in range(len(xs_traj1) - 1):   # trajectory left
                    try:
                        cv2.line(img_bv_draw, (xs_traj1[i], ys_traj1[i]), (xs_traj1[i + 1], ys_traj1[i + 1]), (0, 0, 255), thickness=2)
                    except:
                        pass
 
            if len(xs_traj2)<=1:
                pass
            else:
                for i in range(len(xs_traj2) - 1):   # trajectory right
                    try:
                        cv2.line(img_bv_draw, (xs_traj2[i], ys_traj2[i]), (xs_traj2[i + 1], ys_traj2[i + 1]), (0, 0, 255), thickness=2)
                    except:
                        pass

            if num_L<1:
                pass
            else:
                for i in range(num_L):   # img sec left
                    try:
                        cv2.rectangle(img_bv_draw, (int(xs_bv_sec1[i] - w_sec / 2), int(ys_bv_sec1[i] - w_sec / 2)),
                                    (int(xs_bv_sec1[i] + w_sec / 2), int(ys_bv_sec1[i] + w_sec / 2)), (0, 255, 0))
                    except:
                        pass
            
            if num_R<1:
                pass
            else:      
                for i in range(num_R):   # img sec right
                    try:
                        cv2.rectangle(img_bv_draw, (int(xs_bv_sec2[i] - w_sec / 2), int(ys_bv_sec2[i] - w_sec / 2)),
                                    (int(xs_bv_sec2[i] + w_sec / 2), int(ys_bv_sec2[i] + w_sec / 2)), (0, 255, 0))
                    except:
                        pass
            
            if num_L<1:
                pass
            else:
                for i in range(num_L):   # result left
                    try:
                        cv2.putText(img_bv_draw, str(int(predicted[i])), (int(xs_bv_sec1[i] - w_sec), int(ys_bv_sec1[i] + 10)),
                                    cv2.FONT_HERSHEY_PLAIN, 1.5, (0, 0, 255), 2)
                    except:
                        pass
            
            if num_LR<1 or num_LR-num_L<1:
                pass
            else:
                for i in range(num_L, num_LR):   # result right
                    try:
                        cv2.putText(img_bv_draw, str(int(predicted[i])), (int(xs_bv_sec2[i - num_L] + w_sec * 0.6), int(ys_bv_sec2[i - num_L] + 10)),
                                    cv2.FONT_HERSHEY_PLAIN, 1.5, (0, 0, 255), 2)
                    except:
                        pass
            img_bv_draw1 = cv2.resize(img_bv_draw,dsize=(w,h))
            cv2.imshow("img_bv", img_bv_draw1)
            cv2.imshow("img_pv",cv2.resize(img_pv,dsize=(640,400)))
            cv2.waitKey(1)
            # print('imgshow success')

            t = time.time()-t_start
            if t<=0.03:
                time.sleep(0.03-t)


# image classification
class Classify(threading.Thread):
    def __init__(self, threadID, name):
        threading.Thread.__init__(self)
        self.threadID = threadID
        self.name = name
        self.v = 0.0
        self.SWangle = 0.0
        self.delta_f = 0.0
        self.delta_r = 0.0
        self.img = np.zeros((H_cam, W_cam, 3), dtype=np.uint8)
        self.t = 0.0
        self.zcm = ZCM("ipc")
        
        self.bufL = []
        self.bufR = []

    def run(self):
        global v, delta_f, delta_r, image_result, image_get, GL_image_bv, SWangle
        global GL_xs_traj1, GL_ys_traj1, GL_xs_traj2, GL_ys_traj2
        global GL_xs_bv_sec1, GL_ys_bv_sec1, GL_xs_bv_sec2, GL_ys_bv_sec2, GL_Xs_bv_sec1, GL_Ys_bv_sec1, GL_Xs_bv_sec2, GL_Ys_bv_sec2
        global GL_predicted, GL_predicted_L, GL_predicted_R, GL_softmax_L, GL_softmax_R, GL_numL, GL_numR, GL_numLR
        global net_Classify

        while 1:
            
            CANLock.acquire()
            ImgLock.acquire()
            self.v = v
            self.SWangle = SWangle
            self.delta_f = delta_f
            self.delta_r = delta_r
            self.img = image_get.astype(np.uint8)
            self.t = time_img
            CANLock.release()
            ImgLock.release()

            result = image_result
            xs_traj1 = []  # trajectory points
            ys_traj1 = []
            xs_traj2 = []
            ys_traj2 = []
            xs_bv_sec1 = []  # img_sec points
            ys_bv_sec1 = []
            xs_bv_sec2 = []
            ys_bv_sec2 = []
            Xs_bv_sec1 = [] # img_sec points in vehicle coordinate
            Ys_bv_sec1 = []
            Xs_bv_sec2 = []
            Ys_bv_sec2 = []
            predicted = GL_predicted
            predicted_L = GL_predicted_L
            predicted_R = GL_predicted_R
            cls_result_softmax_L = GL_softmax_L
            cls_result_softmax_R = GL_softmax_R
            num_L = 0
            num_R = 0
            num_LR = 0
            
            #################### classification codes ####################
            t_start = time.time()

            M = getcvH(xmin, xmax, ymin, ymax, w, h, H)
            img_bv = InvProjTrans(w, h, M, self.img)

            XY_traj = Traj1(self.delta_f, self.delta_r, self.v, lf, lr, x0=0.0, y0=0.0, phai0=0.0, T=1.0,
                            wheeltrack=WheelTrack)
            Xs_traj1 = np.array(XY_traj[0]) - lf
            Xs_traj2 = np.array(XY_traj[2]) - lf
            Ys_traj1 = np.array(XY_traj[1])
            Ys_traj2 = np.array(XY_traj[3])
            distl = np.array(XY_traj[4])
            distr = np.array(XY_traj[5])

            xs_traj1 = ((ymax - Ys_traj1) / y_step).astype(np.int16)
            xs_traj2 = ((ymax - Ys_traj2) / y_step).astype(np.int16)
            ys_traj1 = ((xmax - Xs_traj1) / x_step).astype(np.int16)
            ys_traj2 = ((xmax - Xs_traj2) / x_step).astype(np.int16)
                        
            try:
                [img_sec1, xs_bv_sec1, ys_bv_sec1, Xs_bv_sec1, Ys_bv_sec1, d_bv_sec1] = ImgSecExtract(img_bv, xmin, xmax, ymin, ymax, w, h, x_step, y_step, Xs_traj1, Ys_traj1, num_sec, distl)
                num_L = img_sec1.shape[3]
            except:
                pass
            
            try:
                [img_sec2, xs_bv_sec2, ys_bv_sec2, Xs_bv_sec2, Ys_bv_sec2, d_bv_sec2] = ImgSecExtract(img_bv, xmin, xmax, ymin, ymax, w, h, x_step, y_step, Xs_traj2, Ys_traj2, num_sec, distr)
                num_R = img_sec2.shape[3]
            except:
                pass
            
            try:
                img_sec = np.concatenate((img_sec1, img_sec2), axis=3).astype(np.uint8)
            except:
                pass
                
            num_LR = num_L + num_R
            
            try:
                xs_bv_sec1 = xs_bv_sec1[0:num_L]
                ys_bv_sec1 = ys_bv_sec1[0:num_L]
                xs_bv_sec2 = xs_bv_sec2[0:num_R]
                ys_bv_sec2 = ys_bv_sec2[0:num_R]
                Xs_bv_sec1 = Xs_bv_sec1[0:num_L]
                Ys_bv_sec1 = Ys_bv_sec1[0:num_L]
                Xs_bv_sec2 = Xs_bv_sec2[0:num_R]
                Ys_bv_sec2 = Ys_bv_sec2[0:num_R]
                d_bv_sec1 = d_bv_sec1[0:num_L]
                d_bv_sec2 = d_bv_sec2[0:num_R]
                
                Imgs = tf_Classify(Image.fromarray(img_sec[:, :, :, 0])).unsqueeze(0)
                for i in range(1, num_LR):
                    imgs = tf_Classify(Image.fromarray(img_sec[:, :, :, i])).unsqueeze(0)
                    Imgs = torch.cat([Imgs, imgs], dim=0)
                Imgs = Imgs.to(device)
                
                
                t1 = time.time()
                cls_result = net_Classify(Imgs)
                t2 = time.time()
                # print('CNN time: ', (t2 - t1) * 1000)  # ms

                _, predicted = torch.max(cls_result, 1)

                sum0 = (predicted == 0).sum().item()
                sum1 = (predicted == 1).sum().item()
                sum2 = (predicted == 2).sum().item()
                sum3 = (predicted == 3).sum().item()
                sum4 = (predicted == 4).sum().item()
                sum5 = (predicted == 5).sum().item()
                sums = [sum0, sum1, sum2, sum3, sum4, sum5]
                result = sums.index(max(sums))
                
                softmax = torch.nn.Softmax(dim=1)
                cls_result_softmax = softmax(cls_result)
                cls_result_softmax = cls_result_softmax.detach().to('cpu').numpy()
                cls_result_softmax_L = cls_result_softmax[0:num_L]
                cls_result_softmax_R = cls_result_softmax[num_L:num_LR]
                
                cls_result_L = np.amax(cls_result_softmax_L, axis=1)
                cls_result_R = np.amax(cls_result_softmax_R, axis=1)
                # print(cls_result_L)
                # print(cls_result_L.shape)
                
                w_e_img = np.zeros((num_LR), dtype=np.float64)
                for i in range(num_LR):
                    img_temp = img_sec[:, :, :, i]
                    img_temp1 = cv2.cvtColor(img_temp, cv2.COLOR_BGR2HSV)
                    h1 = img_temp1[:, :, 0].mean()
                    # s1 = img_temp1[:, :, 1].mean()
                    v1 = img_temp1[:, :, 2].mean()
                    r = int(v1/2)
                    c = int(h1/2)
                    wtemp = float(avg1[r, c])
                    if wtemp<0.1:
                        wtemp = 0.1
                    w_e_img[i] = wtemp
                
                predicted = predicted.detach().to('cpu').numpy()
                predicted_L = predicted[0:num_L]
                predicted_R = predicted[num_L:num_LR]
                # predicted_list = list(np.resize(predicted, (num_LR)))
                # plist_L = predicted_list[0:num_L]
                # plist_R = predicted_list[num_L:num_LR]
                # xlist_L = list(np.resize(Xs_bv_sec1, (num_L)))
                # ylist_L = list(np.resize(Ys_bv_sec1, (num_L)))
                # dlist_L = list(np.resize(d_bv_sec1, (num_L)))
                # xlist_R = list(np.resize(Xs_bv_sec2, (num_R)))
                # ylist_R = list(np.resize(Ys_bv_sec2, (num_R)))
                # dlist_R = list(np.resize(d_bv_sec2, (num_R)))
                # xs_L, ys_L, ds_L = 0.0, 0.0, 0.0
                # xs_R, ys_R, ds_R = 0.0, 0.0, 0.0
                # num_L1, num_R1 = 0, 0
                # slist_L = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                # slist_R = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

                # for i in range(num_L):
                #     if xlist_L[i]<=(xmin+xmax)/2+0.1:
                #         self.bufL.append(plist_L[i])
                #         xs_L += xlist_L[i]
                #         ys_L += ylist_L[i]
                #         ds_L += dlist_L[i]
                #         num_L1 += 1

                # for i in range(num_R):
                #     if xlist_R[i]<=(xmin+xmax)/2+0.1:
                #         self.bufR.append(plist_R[i])
                #         xs_R += xlist_R[i]
                #         ys_R += ylist_R[i]
                #         ds_R += dlist_R[i]
                #         num_R1 += 1

                # while(len(self.bufL)>9):
                #     self.bufL.pop(0)
                # while(len(self.bufR)>9):
                #     self.bufR.pop(0)

                # for i in range(len(self.bufL)):
                #     slist_L[int(self.bufL[i])] += 1.0
                    
                # for i in range(len(self.bufR)):
                #     slist_R[int(self.bufR[i])] += 1.0

                # result_L = slist_L.index(max(slist_L))
                # result_R = slist_R.index(max(slist_R))
                # result_L = class2theta[int(result_L)]
                # result_R = class2theta[int(result_R)]
                # xs_L = xs_L * 1.0 / num_L1
                # ys_L = ys_L * 1.0 / num_L1
                # ds_L = ds_L * 1.0 / num_L1
                # xs_R = xs_R * 1.0 / num_R1
                # ys_Rself = ys_R * 1.0 / num_R1
                # ds_R = ds_R * 1.0 / num_R1
                

                if self.v >= 5/3.6 and abs(self.SWangle)<=140:
                    msg = result_img()
                    msg.timestamp = self.t
                    msg.len_buf = cls_result_softmax.shape[0]*cls_result_softmax.shape[1]
                    msg.buf = list(np.resize(cls_result_softmax, (msg.len_buf)))   # flatten
                    msg.len_w = num_LR
                    msg.buf_w = list(w_e_img)
                    msg.len_L = num_L
                    msg.X1 = list(np.resize(Xs_bv_sec1, (msg.len_L)))
                    msg.Y1 = list(np.resize(Ys_bv_sec1, (msg.len_L)))
                    msg.d1 = list(np.resize(d_bv_sec1, (msg.len_L)))
                    msg.buf_cls_L = list(np.resize(cls_result_L, (msg.len_L)))
                    msg.len_R = num_R
                    msg.X2 = list(np.resize(Xs_bv_sec2, (msg.len_R)))
                    msg.Y2 = list(np.resize(Ys_bv_sec2, (msg.len_R)))
                    msg.d2 = list(np.resize(d_bv_sec2, (msg.len_R)))
                    msg.buf_cls_R = list(np.resize(cls_result_R, (msg.len_R)))
                    
                    self.zcm.publish("result_img", msg)
                    
            except:
                pass


            ResultLock.acquire()
            image_result = result
            GL_image_bv = img_bv
            GL_xs_traj1 = xs_traj1  # trajectory points
            GL_ys_traj1 = ys_traj1
            GL_xs_traj2 = xs_traj2
            GL_ys_traj2 = ys_traj2
            GL_xs_bv_sec1 = xs_bv_sec1  # img_sec points
            GL_ys_bv_sec1 = ys_bv_sec1
            GL_xs_bv_sec2 = xs_bv_sec2
            GL_ys_bv_sec2 = ys_bv_sec2
            GL_Xs_bv_sec1 = Xs_bv_sec1  # img_sec points in vehicle coordinate
            GL_Ys_bv_sec1 = Ys_bv_sec1
            GL_Xs_bv_sec2 = Xs_bv_sec2
            GL_Ys_bv_sec2 = Ys_bv_sec2
            GL_predicted = predicted
            GL_predicted_L = predicted_L
            GL_predicted_R = predicted_R
            GL_softmax_L = cls_result_softmax_L
            GL_softmax_R = cls_result_softmax_R          
            GL_numL = num_L
            GL_numR = num_R
            GL_numLR = num_LR
            ResultLock.release()
        
            t_end = time.time()
            # print('total time: ', (t_end - t_start) * 1000)  # ms

            t = t_end - t_start
            if t<=0.03:
                time.sleep(0.03-t)


# zcm communicating thread
class zcmthread(threading.Thread):
    def __init__(self, threadID, name, zcm_in):
        threading.Thread.__init__(self)
        self.threadID = threadID
        self.name = name
        self.zcm = zcm_in

    def handler(self):
        while 1:
            self.zcm.handle()


def main():
    global savepath
    
    ###################### camera setting ######################
    # parser = argparse.ArgumentParser()
    # parser.add_argument("--device", type=int, default=0)
    # parser.add_argument("--flir", type=bool, default=True)
    # parser.add_argument("--show", type=bool, default=True)
    # parser.add_argument("--ip", type=str, default="192.168.1.1")
    # opts = parser.parse_args()
    
    ###################### initialization ######################
    savepath = int(time.time()*1000)
    os.mkdir('../data/image/' + str(savepath))
    
    global Xi, Yi, avg1
    data = scipy.io.loadmat('w_emission_img.mat')
    Xi = data['X1']
    Yi = data['Y1']
    avg1 = data['avg1']
    Xi = Xi.astype(np.float64)
    Yi = Yi.astype(np.float64)
    avg1 = avg1.astype(np.float64)
    
    ###################### zcm setting ######################
    zcm1 = ZCM("ipc")
    if not zcm1.good():
        print("Unable to initialize zcm")
        exit()

    msg_CAN = MsgCanInfoSignal()
    msg_fusion = result_fusion()
    msg_CompressedImage = CompressedImage1()

    zcm1.start()
    subs1 = zcm1.subscribe("MsgCanInfoSignal1", msg_CAN, handler_CAN)
    subs3 = zcm1.subscribe("result_fusion", msg_fusion, handler_fusion_result)
    subs4 = zcm1.subscribe("CompressedImage", msg_CompressedImage, handler_img)

    ###################### threads setting ######################
    # thread1 = MsgProcessor1(1, "Camera")   # camera
    # thread2 = Visualization_fusion(2, "visualization")   # visualization
    thread2 = Visualization(2, "visualization")   # visualization
    thread3 = Classify(3, "img_classify")   # classification
    thread4 = zcmthread(4, "zcm", zcm1)   # zcm
    # thread5 = img_save(5, "img_save")   # save image

    # thread1.start()
    thread2.start()
    thread3.start()
    thread4.start()
    # thread5.start()

    # thread1.join()
    thread2.join()
    thread3.join()
    thread4.join()
    # thread5.join()

    # zcm1.unsubscribe(subs1)
    # zcm1.stop()


if __name__ == '__main__':
    main()

