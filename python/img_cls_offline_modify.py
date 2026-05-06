
# -*- coding: UTF-8 -*-
# =========================================
# 图像分类与可视化主程序
# 功能：基于实车数据进行图像分割、鸟瞰变换、分类、可视化
# 主要流程：多线程采集图像、CAN信号，进行鸟瞰变换、分割、分类，结果可视化
# =========================================

import threading
import time
import sys
sys.path.insert(0, ".")
sys.path.append('../include')
sys.path.append('./net')
# 导入自定义通信与消息格式
#from zerocm import ZCM
#from MsgCanInfoSignal import MsgCanInfoSignal
#from CompressedImage1 import CompressedImage1
# from result_img import result_img
# from result_fusion import result_fusion

# 图像处理与深度学习相关库
from torchvision import transforms, utils
import torch, cv2, os, argparse, numpy as np
# from pypylon import pylon  # 工业相机采集，可选
import torch.nn.functional as F
from pdb import set_trace as b
from ProjectiveTransformation import ProjTrans, getcvH, InvProjTrans, Traj1, ImgSecExtract
from PIL import Image
from collections import OrderedDict
# 导入不同版本的ShuffleNet网络结构
import ShuffleNet_2 as ShuffleNet2
import ShuffleNet_3 as ShuffleNet3
import ShuffleNet_5 as ShuffleNet5
import ShuffleNet_6 as ShuffleNet6
import ShuffleNet as ShuffleNet

import scipy.io
###############flir###############
# import os
# import PySpin
# import sys
# import cv2
# import numpy as np
# import time


####### 模式选择 #######
# MODE=1: 默认模式，5类；MODE=2: 东侧干燥，2类；其他：自定义
MODE = 6    # 1-默认, 2-东侧干燥, 其他-自定义




####### 全局变量定义 #######
# 线程锁
ImgLock = threading.Lock()      # 图像锁
CANLock = threading.Lock()      # CAN信号锁
ResultLock = threading.Lock()   # 结果锁
threads = []

# 相机参数
W_cam = 1920    # 相机宽度
H_cam = 1200    # 相机高度

# 鸟瞰变换参数
xmin, xmax = 6.5, 12.5      # X方向范围（米）
ymin, ymax = -2.25, 2.25    # Y方向范围（米）

# 单应性矩阵（相机到世界坐标）
H = np.array([[ 2.50940759e-04,  2.18161348e-03, -8.99122280e+00],
              [ 2.96795337e-03, -3.99352574e-04, -2.05688743e+00],
              [ 4.39937733e-05, -1.81446600e-03,  1.00000000e+00]])
H_inv = np.linalg.inv(H)

# 鸟瞰变换四个角点
p = ProjTrans(xmin, xmax, ymin, ymax, H)
p_fl = (p[0][:]).astype(np.int16)  # 前左
p_fr = (p[1][:]).astype(np.int16)  # 前右
p_rl = (p[2][:]).astype(np.int16)  # 后左
p_rr = (p[3][:]).astype(np.int16)  # 后右

# 鸟瞰图像尺寸
# w, h = 714, 420
w, h = 360, 480
x_step = (xmax - xmin) / (h-1)    # X方向步长
y_step = (ymax - ymin) / (w-1)    # Y方向步长

# 图像分块数
num_sec = 8

# 车辆参数
lf = 1.156           # 前悬
lr = 1.149           # 后悬
WheelTrack = 1.356   # 轮距
gear_ratio = 16.68   # 转向齿比
delta_f_thres = 120.0 / gear_ratio * np.pi / 180   # 前轮最大转角阈值

# ShuffleNet相关
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')  # 设备选择


# 根据模式选择模型与类别映射
if MODE==1:
    dir_Classify = "model/ShuffleNet_0222_General_5cls_3_144ch_Epoch29.pkl"   # 5类模型 侯
    net_Classify = ShuffleNet5.ShuffleNetG3()
    n_cls = 5
    cls_trans = {0:0, 1:1, 2:2, 3:3, 4:4}
elif MODE==2:
    dir_Classify = "model/ShuffleNet_0126_East_2cls_1Dry_5Low_Epoch9.pkl"  # 2类模型 侯
    net_Classify = ShuffleNet2.ShuffleNetG3()
    n_cls = 2
    cls_trans = {0:0, 1:4}
elif MODE==3:
    dir_Classify = "model/ShuffleNet_0410_49_mid_6.pkl"   # 6类模型 赵
    net_Classify = ShuffleNet6.ShuffleNetG3()
    n_cls = 6
    cls_trans = {1:1, 2:2, 3:3, 4:4, 5:5}
elif MODE==4:
    dir_Classify = "model/ShuffleNet_0410_49_high_6.pkl"   # 5类模型  赵
    net_Classify = ShuffleNet6.ShuffleNetG3()
    n_cls =6
    cls_trans = {1:1, 2:2, 3:3, 4:4, 5:5}
elif MODE==5:
    dir_Classify = "model/ShuffleNet_0410_49_low_6.pkl"   # 5类模型  赵
    net_Classify = ShuffleNet6.ShuffleNetG3()
    n_cls =6
    cls_trans = {1:1, 2:2, 3:3, 4:4, 5:5}

elif MODE==6:    
    dir_Classify = "model/ShuffleNet_20250924_Epoch24.pkl"   # 5类模型  赵
    net_Classify = ShuffleNet.ShuffleNetG3()
    n_cls =7
    cls_trans = {0:0,1:1, 2:2, 3:3, 4:4, 5:5,6:6}
else: # 3类模型 侯
    dir_Classify = "model/ShuffleNet_0307_33.pkl"
    net_Classify = ShuffleNet3.ShuffleNetG3()
    # class2theta = {0:1.0, 1:0.15, 2:0.35}
    n_cls = 3
    cls_trans = {0:0, 1:1, 2:2}

# 加载训练好的模型参数
net_Classify = torch.load(dir_Classify, map_location='cuda:0')
net_Classify.to(device)
net_Classify.eval()
# 图像预处理流程
tf_Classify =transforms.Compose([
    transforms.Resize(64),
    transforms.CenterCrop(64),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# calibration parameters
v_bias = 0.0   # km/h; normally 0; can be set to a certain value when testing without driving

# variables that need to be changed in real-time
image_get = np.ones((H_cam, W_cam, 3), dtype=np.uint8)
image=[]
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
# def handler_CAN(channel, msg):
#     global v, delta_f, delta_r, SWangle

#     CANLock.acquire()
#     v = (msg.Vx_INS_SMotion_ms * 3.6 + v_bias) / 3.6
#     SWangle = msg.SWangle_deg
#     delta_f = msg.SWangle_deg / gear_ratio * np.pi / 180
#     delta_r = 0.0
#     CANLock.release()

# def handler_fusion_result(channel, msg):
#     global GL_result_fusion_L, GL_result_fusion_R, GL_numL_fusion, GL_numR_fusion
#     ResultLock.acquire()
#     GL_result_fusion_L = msg.buf_L
#     GL_result_fusion_R = msg.buf_R
#     GL_numL_fusion = msg.len_buf_L
#     GL_numR_fusion = msg.len_buf_R
#     ResultLock.release()

# def handler_img(channel, msg):   # newest
#     global image_get, time_img
#     # print("4. Receiving image in: ", time.time())
#     t = msg.timestamp
#     buf = msg.buf
#     img = cv2.imdecode(np.array(buf).astype(np.uint8), 1)
    
#     ImgLock.acquire()
#     image_get = img
#     time_img = t
#     ImgLock.release()
    
class Visualization(threading.Thread):
    def __init__(self, threadID, name):
        threading.Thread.__init__(self)
        self.threadID = threadID
        self.name = name

    def run(self):
        global GL_image_bv, GL_predicted
        global GL_xs_traj1, GL_ys_traj1, GL_xs_traj2, GL_ys_traj2, GL_xs_bv_sec1, GL_ys_bv_sec1, GL_xs_bv_sec2, GL_ys_bv_sec2
        global GL_numL, GL_numR, GL_numLR
        global delta_f, SWangle, v, image_get, delta_r
        global v_INPUT,SWangle_INPUT, image
        global current_idx, num_images
        global data_ready
        while current_idx < num_images:
            print("current_idx in visualization:", current_idx)
            t_start = time.time()
            data_ready.wait()
             # ...可视化显示逻辑...
            # 显示完毕后，允许分类线程继续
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
            CANLock.acquire()
            #img_pv = image_get.astype(np.uint8)
            img_pv = np.array(image_get).astype(np.uint8)

            ImgLock.release()
            CANLock.release()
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
            # cv2.imshow("img_pv",cv2.resize(img_pv,dsize=(640,400)))
            cv2.imshow("img_pv",cv2.resize(img_pv,dsize=(640,470)))
            cv2.waitKey(1)
            # print('imgshow success')

            t = time.time()-t_start
            if t<=0.03:
                time.sleep(0.03-t)
            data_ready.clear()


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
        #self.zcm = ZCM("ipc")
        
        self.bufL = []
        self.bufR = []

    def run(self):
        global v, delta_f, delta_r, image_result, image_get, GL_image_bv, SWangle
        global GL_xs_traj1, GL_ys_traj1, GL_xs_traj2, GL_ys_traj2
        global GL_xs_bv_sec1, GL_ys_bv_sec1, GL_xs_bv_sec2, GL_ys_bv_sec2, GL_Xs_bv_sec1, GL_Ys_bv_sec1, GL_Xs_bv_sec2, GL_Ys_bv_sec2
        global GL_predicted, GL_predicted_L, GL_predicted_R, GL_softmax_L, GL_softmax_R, GL_numL, GL_numR, GL_numLR
        global net_Classify
        global current_idx, num_images
        global data_ready
        global result_list, prob_list,result_L_list, prob_L_list,result_R_list, prob_R_list
        result_list = []
        prob_list = []
        result_L_list = []
        prob_L_list = []
        result_R_list = []
        prob_R_list = []



        while current_idx < num_images:
            K_gain=1#时空同步增益系数，运动学信息与图像信息
            CANLock.acquire()
            ImgLock.acquire()
            image_get=image[current_idx]
            v = (v_INPUT[round(K_gain*current_idx),1] + v_bias) / 3.6
            SWangle = SWangle_INPUT[round(K_gain*current_idx),1]
            delta_f = SWangle_INPUT[round(K_gain*current_idx),1] / gear_ratio * np.pi / 180
            delta_r = 0.0
            self.v = v
            print("current_idx的值是", current_idx)
            # self.SWangle = SWangle
            # self.delta_f = delta_f
            # self.delta_r = delta_r
            self.SWangle = 0
            self.delta_f = 0
            self.delta_r = 0
            # self.img = image_get.astype(np.uint8)
            self.img = np.array(image_get).astype(np.uint8)

            #self.t = time_img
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
            
            # print("self.delta_f的值是", self.delta_f)
            # print("self.delta_r的值是", self.delta_r)
            # print("self.v的值是", self.delta_f)
            # print("self.delta_r的值是", self.delta_r)


            XY_traj = Traj1(self.delta_f, self.delta_r, self.v, lf, lr, x0=0.0, y0=0.0, phai0=0.0, T=1.0,
                            wheeltrack=WheelTrack)
            # print(XY_traj[0])
            # print(XY_traj[1])
            # print(XY_traj[2])
            # print(XY_traj[3])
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
                #print("cls_result的值是", cls_result)
                t2 = time.time()
                # print('CNN time: ', (t2 - t1) * 1000)  # ms

                _, predicted = torch.max(cls_result[0:num_L], 1) 
                sum0 = (predicted == 0).sum().item()
                sum1 = (predicted == 1).sum().item()
                sum2 = (predicted == 2).sum().item()
                sum3 = (predicted == 3).sum().item()
                sum4 = (predicted == 4).sum().item()
                sum5 = (predicted == 5).sum().item()
                sum6 = (predicted == 6).sum().item()
                sums = [sum0, sum1, sum2, sum3, sum4, sum5, sum6]
                result_L = sums.index(max(sums))  #左侧路面识别结果
                print("左侧路面识别结果为",result_L)

                _, predicted = torch.max(cls_result[num_L:num_LR], 1) 
                sum0 = (predicted == 0).sum().item()
                sum1 = (predicted == 1).sum().item()
                sum2 = (predicted == 2).sum().item()
                sum3 = (predicted == 3).sum().item()
                sum4 = (predicted == 4).sum().item()
                sum5 = (predicted == 5).sum().item()
                sum6 = (predicted == 6).sum().item()
                sums = [sum0, sum1, sum2, sum3, sum4, sum5, sum6]
                result_R = sums.index(max(sums))#右侧路面识别结果
                print("左侧路面识别结果为",result_R)
                
                
                _, predicted = torch.max(cls_result, 1)

                sum0 = (predicted == 0).sum().item()
                sum1 = (predicted == 1).sum().item()
                sum2 = (predicted == 2).sum().item()
                sum3 = (predicted == 3).sum().item()
                sum4 = (predicted == 4).sum().item()
                sum5 = (predicted == 5).sum().item()
                sum6 = (predicted == 6).sum().item()
                sums = [sum0, sum1, sum2, sum3, sum4, sum5, sum6]
                result = sums.index(max(sums))

                






                softmax = torch.nn.Softmax(dim=1)
                cls_result_softmax = softmax(cls_result)
                cls_result_softmax = cls_result_softmax.detach().to('cpu').numpy()
                #print("cls_result_softmax的值是", cls_result_softmax)
                cls_result_softmax_L = cls_result_softmax[0:num_L]
                cls_result_softmax_R = cls_result_softmax[num_L:num_LR]
                print("cls_result_softmax_L的值是", cls_result_softmax_L)
                cls_result_L = np.amax(cls_result_softmax_L, axis=1)#左侧识别结果对应的概率  取每行的最大值
                cls_result_R = np.amax(cls_result_softmax_R, axis=1)#右侧识别结果对应的概率
                
                #print(cls_result_R)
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
                print("predicted_L的值是",predicted_L)
                predicted_R = predicted[num_L:num_LR]
                print("predicted_R的值是",predicted_R)
                


                    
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
            print("路面识别结果为",image_result)
            # 例如在分类try块内
            result_list.append(result)  # 路面识别结果
            prob_list.append(cls_result_softmax)  # 分类概率（softmax输出）
            result_L_list.append(result_L)  # 左侧路面识别结果
            prob_L_list.append(cls_result_softmax_L)  # 路面最大分类概率（softmax输出）
            
            result_R_list.append(result_R)  # 右侧路面识别结果
            prob_R_list.append(cls_result_softmax_R)  # 路面最大分类概率（softmax输出）
            
            t_end = time.time()
            # print('total time: ', (t_end - t_start) * 1000)  # ms

            t = t_end - t_start
            if t<=0.03:
                time.sleep(0.03-t)
            data_ready.set()
            # 等待可视化线程显示完毕
            data_ready.clear()
            current_idx += 1

def main():
    global savepath
    
    
    ###################### initialization ######################
      
    #图像数据读取
    folder_path = "../DataSet_Testonline/1706259044776v3/"
    # folder_path = "../DataSet_Testonline/1_DryAsphalt"
    # folder_path = "../DataSet_Testonline/LowAdhesion"
    # folder_path = "../1706345125912"
    K="1706259044776v3_"
    #filename=f"{K}classification_results.mat"
    file_list = os.listdir(folder_path)
    global image_get 
    global image
    global v, delta_f, delta_r, SWangle
    global Xi, Yi, avg1
    global SWangle_INPUT,v_INPUT,current_idx,num_images
    global data_ready
    current_idx=0
    data_ready = None
    img_files = [f for f in file_list if f.endswith((".jpg"))]
    for f in img_files:
        img_path = os.path.join(folder_path, f)
        img = Image.open(img_path).convert("RGB")  # 转为RGB三通道
        image.append(img)
    print(f"成功读取 {len(image)} 张图片")
    num_images = len(image)

    
    data = scipy.io.loadmat('w_emission_img.mat')  
    Xi = data['X1']
    Yi = data['Y1']
    avg1 = data['avg1']
    Xi = Xi.astype(np.float64)
    Yi = Yi.astype(np.float64)
    avg1 = avg1.astype(np.float64)
    #运动学数据读取
    data_SWangle = scipy.io.loadmat('RCD_IN_CAN_SWangle_deg.mat')
    data_Speedfl = scipy.io.loadmat('RCD_IN_CAN_Vmfl_kmh.mat')
    #print(data_SWangle.keys())
    SWangle_INPUT=data_SWangle['RCD_IN_CAN_SWangle_deg']
    v_INPUT=data_Speedfl['RCD_IN_CAN_Vmfl_kmh']
    
    
    SWangle_INPUT=SWangle_INPUT.astype(np.float64)
    v_INPUT=v_INPUT.astype(np.float64)
    print('方向盘转角数据长度：',len(SWangle_INPUT))
    print('车速数据长度：',len(v_INPUT))
    print('图像数据长度：',len(image))
    ###################### 运动学与视觉信号对齐 ######################
    #运动学100hz 图像30hz  直接使用thread.event进行同步


    

    ###################### threads setting ######################
    data_ready = threading.Event()
    thread2 = Visualization(2, "visualization")   # visualization
    thread3 = Classify(3, "img_classify")   # classification
    thread2.start()
    thread3.start()
    thread2.join()
    thread3.join()
    save_dict = {
        'result_list': result_list,
        'prob_list': prob_list
    }
    # scipy.io.savemat('classification_results.mat', save_dict)
    # print('已保存路面识别结果和分类概率到classification_results.mat')
# 假设 prob_L_list 已经填充完毕
    prob_L_array = np.stack(prob_L_list)  # shape: (帧数, 8, 7)
    prob_R_array = np.stack(prob_R_list)  # shape: (帧数, 8, 7)
    save_dict_L = {
        'result_list': result_L_list,
        'prob_list': prob_L_array
                    }
    save_dict_R = {
            'result_list':result_R_list,
            'prob_list': prob_R_array
        }
    # save_dict_L = {
    #         'result_list': result_L_list,
    #         'prob_list': prob_L_list
    #                     }
    # save_dict_R = {
    #         'result_list':result_R_list,
    #         'prob_list': prob_R_list
    #     }
    # scipy.io.savemat('classification_result_L.mat', save_dict_L)
    # scipy.io.savemat('classification_result_R.mat', save_dict_R)



if __name__ == '__main__':
    main()

