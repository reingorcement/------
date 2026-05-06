import torch
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torchvision import datasets
from torchvision import transforms
import torchvision.models as models
import numpy as np
import scipy.io
import time
import os
import cv2
from PIL import Image
import sys
sys.path.insert(0, ".")
sys.path.append('../include')
sys.path.append('../net')
from ProjectiveTransformation import ProjTrans, getcvH, InvProjTrans, Traj1, ImgSecExtract, ImgSecExtract1
# from net.ShuffleNet_5 import ShuffleNetG3
from net.ShuffleNet_6 import ShuffleNetG3
# from MixNet import MixNet
from matplotlib import pyplot as plt
from scipy.io import savemat
from result_img import result_img
from unet.unetmodel import UNet
from collections import OrderedDict
from zerocm import ZCM
import threading


####### global variables #######
# threads
ImgLock = threading.Lock()
CANLock = threading.Lock()
ResultLock = threading.Lock()
threads = []

# camera info
W_cam = 1920
H_cam = 1200

# variables that need to be changed in real-time
image_get = np.ones((H_cam, W_cam, 3), dtype=np.uint8)
time_img = 0.0
# veh_info = MsgCanInfoSignal()
v = 15.0   # velocity
SWangle = 0.0
delta_f = 0.0   # front wheel angle
delta_r = 0.0   # rear wheel angle

# classification result
image_result = 0

# weight for emission of image
bright_low = np.zeros((1,12), dtype=np.float64)   # interpolation breakpoints
bright_up = np.zeros((1,12), dtype=np.float64)
acc = np.zeros((1,12), dtype=np.float64)   # interpolation values

# ROI and H
xmin, xmax = 6.5, 12.5     # E50 Blue
ymin, ymax = -5.0, 4.0
# xmin, xmax = 13.5, 19.5    # LX
# ymin, ymax = -4.5, 4.5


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
# w, h = 360, 480
w, h = 720, 480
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
# class2theta = {0:1.1, 1:0.7, 2:0.1, 3:0.15}
delta_f = SWangle / gear_ratio * np.pi / 180   # 离线调试用

# ShuffleNet
# rd_cls = 5
rd_cls = 6
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
# dir_Classify_high = "./model/high brightness/ShuffleNet_0227_49.pkl" # trained ShuffleNet parameters  cls = 5
# dir_Classify_low = "./model/low brightness/ShuffleNet_0227_49.pkl" # trained ShuffleNet parameters
# dir_Classify_mid = "./model/mid brightness/ShuffleNet_0227_49.pkl" # trained ShuffleNet parameters
dir_Classify_high = "./model/high brightness/ShuffleNet_0410_49.pkl" # trained ShuffleNet parameters  cls = 6
dir_Classify_low = "./model/low brightness/ShuffleNet_0410_49.pkl" # trained ShuffleNet parameters
dir_Classify_mid = "./model/mid brightness/ShuffleNet_0410_49.pkl" # trained ShuffleNet parameters

net_Classify_high = ShuffleNetG3()
net_Classify_low = ShuffleNetG3()
net_Classify_mid = ShuffleNetG3()
# net_Classify = MixNet(batchsize=num_sec*2, device=device)
# net_Classify_high = torch.load(dir_Classify_mid, map_location=device)
# net_Classify_low = torch.load(dir_Classify_mid, map_location=device)
net_Classify_high = torch.load(dir_Classify_high, map_location=device)
net_Classify_low = torch.load(dir_Classify_low, map_location=device)
net_Classify_mid = torch.load(dir_Classify_mid, map_location=device)

# net_Classify = torch.load(dir_Classify)
net_Classify_high.to(device) #cpu()
net_Classify_high.eval()
net_Classify_low.to(device)
net_Classify_low.eval()
net_Classify_mid.to(device)
net_Classify_mid.eval()

# Unet 目前还没用到
dir_Unet = "checkpoints/BDD200.pth"
net_seg = UNet(n_channels=3, n_classes=1) 
state_dict = torch.load(dir_Unet)
new_state_dict = OrderedDict()
for k, v_unet in state_dict.items():
    name = k[7:] # remove `module.`
    new_state_dict[name] = v_unet
net_seg.load_state_dict(new_state_dict)
net_seg.to(device)
net_seg.eval()
tf_Unet = transforms.Compose([transforms.Resize(200),transforms.CenterCrop(200),transforms.ToTensor()])
tf = transforms.Compose([transforms.ToPILImage(),transforms.Resize(200)])
# 应该是路面区域蒙版
img_rd_mask = np.ones((H_cam, W_cam, 3), dtype=np.uint8)*255

tf_Classify =transforms.Compose([#   ,transforms.ToTensor()
                              transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
# calibration parameters
v_bias = 0.0   # km/h; normally 0; can be set to a certain value when testing without driving
# classification result_img
image_result = 0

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
GL_result_fusion_L = []
GL_result_fusion_R = []

# 离线调试记录结果
results_L_list = []
results_R_list = []
softmax_L_list = []
softmax_R_list = []
xs_L_list = []
ys_L_list = []
ds_L_list = []
Res_L_list = []
xs_R_list = []
ys_R_list = []
ds_R_list = []
Res_R_list = []
ts_list = []
t_img = 0.0
rd_name = 'test'   # asphalt1, asphalt3, asphalt8, wetasphalt, blackceramic, whiteceramic, split
# road_cls = ['0-dry asphalt', '1-wet asphalt‘, '2-dry cement', '3-wet cement', '4-low friction']

situation = 11

if situation == 1:   # 低附干沥青对开           
    t_img_st = 1706344685635;    sit = '1_1'  # high brightness    # 用mid shufflenet网络，低附路面分类不行（感觉难以解释）
    t_img_end = 1706344748332
    path = '/home/hyf/桌面/zwr/hxc毕设数据/Blue_uncertainty/test_20231220_vehicle/20240127/data/image/1706344683314/'  
    t_img_st = 1706344846018;    sit = '1_2'  # high brightness 有些为问题但不多   # 用mid shufflenet网络，低附路面分类不行（感觉难以解释）
    t_img_end = 1706344880870
    path = '/home/hyf/桌面/zwr/hxc毕设数据/Blue_uncertainty/test_20231220_vehicle/20240127/data/image/1706344808078/'
    # t_img_st = 1706346068200;    sit = '1_9'  # mid brightness  这个分类结果不行
    # t_img_end = 1706346096229
    # path = '/home/hyf/桌面/zwr/hxc毕设数据/Blue_uncertainty/test_20231220_vehicle/20240127/data/image/1706345964604/'
    # t_img_st = 1706346275426;    sit = '1_10'  # mid brightness  这个分类结果不行
    # t_img_end = 1706346299924
    # path = '/home/hyf/桌面/zwr/hxc毕设数据/Blue_uncertainty/test_20231220_vehicle/20240127/data/image/1706346228845/'
elif situation == 2:   # 干沥青-低附对接
    t_img_st = 1706345171246;    sit = '2_1'  # high brightness    # 用mid shufflenet网络，低附路面分类不行（感觉难以解释），干沥青会跳变湿沥青
    t_img_end = 1706345191076
    path = '/home/hyf/桌面/zwr/hxc毕设数据/Blue_uncertainty/test_20231220_vehicle/20240127/data/image/1706345125912/'
    # t_img_st  = 1706175605737;   sit = '2_2'  # mid brightness
    # t_img_end = 1706175615378
    # path = '/home/hyf/桌面/zwr/hxc毕设数据/Blue_uncertainty/test_20231220_vehicle/20240124/data/image/1706175596134/'
    # t_img_st = 1706175478745;   sit = '2_3'  # mid brightness
    # t_img_end = 1706175495266
    # path = '/home/hyf/桌面/zwr/hxc毕设数据/Blue_uncertainty/test_20231220_vehicle/20240124/data/image/1706175470068/'
    # t_img_st = 1706175821544;   sit = '2_4'  # low brightness   # '2_4_mid'为使用mid shufflenet的分类结果，会把低附路面分类为干沥青
    # t_img_end = 1706175836458
    # path = '/home/hyf/桌面/zwr/hxc毕设数据/Blue_uncertainty/test_20231220_vehicle/20240124/data/image/1706175813332/'
    # t_img_st = 1706175724278;   sit = '2_5'  # low brightness  # 2_5_mid为使用mid shufflenet的分类结果，会把低附路面分类为干沥青
    # t_img_end = 1706175741368
    # path = '/home/hyf/桌面/zwr/hxc毕设数据/Blue_uncertainty/test_20231220_vehicle/20240124/data/image/1706175718153/'
    # t_img_st = 1706258814030;    sit = '2_6'  # high brightness  # mid shufflenet会把低附路面和干沥青分类为湿沥青，匪夷所思
    # t_img_end = 1706258840002
    # path = '/home/hyf/桌面/zwr/hxc毕设数据/Blue_uncertainty/test_20231220_vehicle/20240126/data/image/1706258697395/'
    # t_img_st = 1706258997473;    sit = '2_7'  # high brightness  # mid shufflenet会把低附路面和干沥青分类为湿沥青，匪夷所思
    # t_img_end = 1706259014074
    # path = '/home/hyf/桌面/zwr/hxc毕设数据/Blue_uncertainty/test_20231220_vehicle/20240126/data/image/1706258985220/'
elif situation == 3:   # 干混凝土-干沥青对接
    t_img_st = 1706347056954;    sit = '3_1'   # high-mid brightness   分类结果勉强   mid shufflenet分类效果没有区别
    t_img_end = 1706347100744
    path = '/home/hyf/桌面/zwr/hxc毕设数据/Blue_uncertainty/test_20231220_vehicle/20240127/data/image/1706347047711/'
    t_img_st = 1706347384805;    sit = '3_2'    # mid brightness    干沥青分的不行，会和湿沥青混淆
    t_img_end = 1706347406476 
    path = '/home/hyf/桌面/zwr/hxc毕设数据/Blue_uncertainty/test_20231220_vehicle/20240127/data/image/1706347371982/'
    # t_img_st = 1714987244970;    sit = '3_5'    # mid brightness    分类结果不行
    # t_img_end = 1714987255812
    # path = '/home/hyf/桌面/zwr/hxc毕设数据/Blue_uncertainty/test_20231220_vehicle/20240418/data/image/1714987227914/'
elif situation == 4:     # 干混凝土
    t_img_st = 1706347182944;    sit = '4_1'   # mid brightness    单一干混凝土
    t_img_end = 1706347204084
    path = '/home/hyf/桌面/zwr/hxc毕设数据/Blue_uncertainty/test_20231220_vehicle/20240127/data/image/1706347170027/'
    t_img_st = 1706347266718;    sit = '4_2'    # high&mid brightness    单一干混凝土    mid shufflenet分类效果没有区别
    t_img_end = 1706347285390
    path = '/home/hyf/桌面/zwr/hxc毕设数据/Blue_uncertainty/test_20231220_vehicle/20240127/data/image/1706347244984/'
elif situation == 5:   # 湿沥青
    t_img_st = 1706603460956;    sit = 5      # mid brightness    部分路段分类结果不行
    t_img_end = 1706603534960
    path = '/home/hyf/桌面/zwr/hxc毕设数据/Blue_uncertainty/test_20231220_vehicle/20240127/data/image/1706603378929/'
elif situation == 6:    # 湿沥青-湿混凝土对接
    t_img_st = 1706603946764;    sit = '6_1'    # mid brightness    
    t_img_end = 1706603973291
    path = '/home/hyf/桌面/zwr/hxc毕设数据/Blue_uncertainty/test_20231220_vehicle/20240127/data/image/1706603908385/'
    t_img_st = 1706604038378;    sit = '6_2'     # mid brightness    分类效果不行
    t_img_end = 1706604070328
    path = '/home/hyf/桌面/zwr/hxc毕设数据/Blue_uncertainty/test_20231220_vehicle/20240127/data/image/1706604031308/'
elif situation == 7:     # 湿沥青-低附路面对接
    t_img_st = 1706689969146;    sit = '7_1'     # high&mid brightness    开头结尾分类效果不行  mid shufflenet低附路面分类效果不行
    t_img_end = 1706689996951
    path = '/home/hyf/桌面/zwr/hxc毕设数据/Blue_uncertainty/test_20231220_vehicle/20240131/data/image/1706689859918/'
elif situation == 8:     # mid brightness    分类效果不行
    t_img_st = 1714987058377;    sit = 8
    t_img_end = 1714987079249
    path = '/home/hyf/桌面/zwr/hxc毕设数据/Blue_uncertainty/test_20231220_vehicle/20240418/data/image/1714987029796/'
elif situation == 9:     # 积雪路面
    t_img_st = 0;    sit = '9_1'
    t_img_end = 2159
    path = '/home/hyf/桌面/zwr/路面分类/测试图像/snow/high brightness/1/'
    # t_img_st = 0;    sit = '9_2'
    # t_img_end = 2159
    # path = '/home/hyf/桌面/zwr/路面分类/测试图像/snow/high brightness/2/'
    t_img_st = 0;    sit = '9_3'
    t_img_end = 1881
    path = '/home/hyf/桌面/zwr/路面分类/测试图像/snow/mid brightness/1/'
    t_img_st = 0;    sit = '9_4'
    t_img_end = 1361
    path = '/home/hyf/桌面/zwr/路面分类/测试图像/snow/mid brightness/2/'
    t_img_st = 0;    sit = '9_5'
    t_img_end = 2159
    path = '/home/hyf/桌面/zwr/路面分类/测试图像/snow/mid brightness/3/'
    # t_img_st = 0;    sit = '9_6'
    # t_img_end = 2159
    # path = '/home/hyf/桌面/zwr/路面分类/测试图像/snow/low brightness/1/'
    # t_img_st = 0;    sit = '9_7'
    # t_img_end = 2159
    # path = '/home/hyf/桌面/zwr/路面分类/测试图像/snow/low brightness/2/'
elif situation == 10:                  # 结冰路面
    t_img_st = 0;    sit = '10_1'
    t_img_end = 2159
    path = '/home/hyf/桌面/zwr/路面分类/测试图像/ice/high brightness/1/'
    # t_img_st = 0;    sit = '10_2'
    # t_img_end = 2159
    # path = '/home/hyf/桌面/zwr/路面分类/测试图像/ice/high brightness/2/'
    # t_img_st = 0;    sit = '10_3'
    # t_img_end = 2159
    # path = '/home/hyf/桌面/zwr/路面分类/测试图像/ice/mid brightness/1/'
    # t_img_st = 0;    sit = '10_4'
    # t_img_end = 2165
    # path = '/home/hyf/桌面/zwr/路面分类/测试图像/ice/mid brightness/2/'
    # t_img_st = 0;    sit = '10_5'
    # t_img_end = 2159
    # path = '/home/hyf/桌面/zwr/路面分类/测试图像/ice/low brightness/1/'
    # t_img_st = 0;    sit = '10_6'
    # t_img_end = 2159
    # path = '/home/hyf/桌面/zwr/路面分类/测试图像/ice/low brightness/2/'
else:
    t_img_st = 0;    sit = 'Unet'
    t_img_end = 17149870792490
    path = '/home/hyf/桌面/zwr/路面分类/测试图像/Unet/test/'
    
# print(sit)

cnt = 0

bufL = []
bufR = []

img_L = []
img_R = []

def calculate_average_value(image):
    # 将 BGR 图像转换为 HSV
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # 分离 HSV 通道
    hue, saturation, value = cv2.split(hsv_image)
    # 提取 V (Value) 通道
    value_channel = hsv_image[:, :, 2]    
    # 计算平均明度
    average_value = np.mean(value_channel)
    
    return average_value

def Visualization(GL_image_bv, image_get, GL_xs_bv_sec1, GL_ys_bv_sec1, GL_xs_bv_sec2, GL_ys_bv_sec2, GL_xs_traj1, GL_ys_traj1, 
                  GL_xs_traj2, GL_ys_traj2, GL_numL, GL_numR, GL_numLR, GL_predicted, d_bv_sec1, d_bv_sec2):
    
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
    img_mask = img_rd_mask
    ImgLock.release()

    w_sec = h / num_sec

    # 作出车辆预测轨迹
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
    
    # 作出划分的路面图象块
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

    # 将分类结果打印在路面图像块中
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

    # # 将d_bv_sec1打印出来
    # if num_L<1:
    #     pass
    # else:
    #     for i in range(num_L):   # result left
    #         try:
    #             cv2.putText(img_bv_draw, str(int(d_bv_sec1[i])), (int(xs_bv_sec1[i] - w_sec), int(ys_bv_sec1[i] + 10)),
    #                         cv2.FONT_HERSHEY_PLAIN, 1.5, (0, 0, 255), 2)
    #         except:
    #             pass
    
    # if num_LR<1 or num_LR-num_L<1:
    #     pass
    # else:
    #     for i in range(num_LR-num_L):   # result right
    #         try:
    #             cv2.putText(img_bv_draw, str(int(d_bv_sec1[i])), (int(xs_bv_sec2[i - num_L] + w_sec * 0.6), int(ys_bv_sec2[i - num_L] + 10)),
    #                         cv2.FONT_HERSHEY_PLAIN, 1.5, (0, 0, 255), 2)
    #         except:
    #             pass
            
    img_bv_draw1 = cv2.resize(img_bv_draw,dsize=(w,h))
    cv2.imshow("img_bv", img_bv_draw1)    # 鸟瞰图
    cv2.imshow("img_pv",cv2.resize(img_pv,dsize=(640,400)))    # 前视图？
    # cv2.imshow("img_mask",cv2.resize(img_mask,dsize=(640,400)))
    cv2.waitKey(1)

def Save_result(self, predicted, num_L, num_R, num_LR, Xs_bv_sec1, Ys_bv_sec1, Xs_bv_sec2, Ys_bv_sec2, d_bv_sec1, d_bv_sec2, w_e_img, cls_result_softmax_L, cls_result_softmax_R, t_img, time_img):
        
    predicted_list = list(np.resize(predicted, (num_LR)))
    plist_L = predicted_list[0:num_L]
    plist_R = predicted_list[num_L:num_LR]
    xlist_L = list(np.resize(Xs_bv_sec1, (num_L)))
    ylist_L = list(np.resize(Ys_bv_sec1, (num_L)))
    dlist_L = list(np.resize(d_bv_sec1, (num_L)))
    xlist_R = list(np.resize(Xs_bv_sec2, (num_R)))
    ylist_R = list(np.resize(Ys_bv_sec2, (num_R)))
    dlist_R = list(np.resize(d_bv_sec2, (num_R)))
    xs_L, ys_L, ds_L = 0.0, 0.0, 0.0
    xs_R, ys_R, ds_R = 0.0, 0.0, 0.0
    num_L1, num_R1 = 0, 0
    slist_L = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    slist_R = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    Re_L = w_e_img[0:num_L]
    Re_R = w_e_img[num_L:num_LR]
    Res_L, Res_R = 0.0, 0.0
    softmaxs_L = [0.0, 0.0, 0.0, 0.0, 0.0]
    softmaxs_R = [0.0, 0.0, 0.0, 0.0, 0.0]
    # softmaxs_L = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    # softmaxs_R = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    softmaxs_n_L, softmaxs_n_R = 0.0, 0.0

    # print('dlist_L: ', dlist_L)

    for i in range(num_L):
        if xlist_L[i]<=(xmin+xmax)/2+0.1:
            self.bufL.append(plist_L[i])
            self.buf_softmax_L.append(cls_result_softmax_L[i])
            xs_L += xlist_L[i]
            ys_L += ylist_L[i]
            ds_L += dlist_L[i]
            Res_L += Re_L[i]
            num_L1 += 1

    for i in range(num_R):
        if xlist_R[i]<=(xmin+xmax)/2+0.1:
            self.bufR.append(plist_R[i])
            self.buf_softmax_R.append(cls_result_softmax_R[i])
            xs_R += xlist_R[i]
            ys_R += ylist_R[i]
            ds_R += dlist_R[i]
            Res_R += Re_R[i]
            num_R1 += 1

    # while(len(self.bufL)>9):
    #     self.bufL.pop(0)
    # while(len(self.buf_softmax_L)>9):
    #     self.buf_softmax_L.pop(0)
    # while(len(self.bufR)>9):
    #     self.bufR.pop(0)
    # while(len(self.buf_softmax_R)>9):
    #     self.buf_softmax_R.pop(0)

    # for i in range(len(self.bufL)):
    #     slist_L[int(self.bufL[i])] += 1.0
        
    # for i in range(len(self.bufR)):
    #     slist_R[int(self.bufR[i])] += 1.0

    result_L = plist_L[0]
    result_R = plist_R[0]
    # result_L = int(slist_L.index(max(slist_L)))
    # result_R = int(slist_R.index(max(slist_R)))
    # result_L = class2theta[int(result_L)]
    # result_R = class2theta[int(result_R)]
    
    # for i in range(len(self.bufL)):
    #     if self.bufL[i]==result_L:
    #         softmaxs_L += self.buf_softmax_L[i]
    #         softmaxs_n_L += 1
    # for i in range(len(self.bufR)):
    #     if self.bufR[i]==result_R:
    #         softmaxs_R += self.buf_softmax_R[i]
    #         softmaxs_n_R += 1
    # softmaxs_L /= softmaxs_n_L
    # softmaxs_R /= softmaxs_n_R
    
    # print(softmaxs_L)
    # print(softmaxs_R)
    
    # print('ds_L: ', ds_L)

    # xs_L = xs_L * 1.0 / num_L1
    # ys_L = ys_L * 1.0 / num_L1
    # ds_L = ds_L * 1.0 / num_L1
    # Res_L = Res_L * 1.0 / num_L1
    # xs_R = xs_R * 1.0 / num_R1
    # ys_R = ys_R * 1.0 / num_R1
    # ds_R = ds_R * 1.0 / num_R1
    # Res_R = Res_R * 1.0 / num_R1

    # print('ds_L: ', ds_L)
    
    results_L_list.append(result_L)
    results_R_list.append(result_R)
    # softmax_L_list.append(softmaxs_L.tolist())
    # softmax_R_list.append(softmaxs_R.tolist())
    # xs_L_list.append(xs_L)
    # ys_L_list.append(ys_L)
    # ds_L_list.append(ds_L)
    # Res_L_list.append(Res_L)
    # xs_R_list.append(xs_R)
    # ys_R_list.append(ys_R)
    # ds_R_list.append(ds_R)
    # Res_R_list.append(Res_R)
    ts_list.append(time_img)

    # print('ds_L_list: ', ds_L_list)
    
    # print(np.array(softmax_L_list).shape)
    # print(np.array(softmax_R_list).shape)
    print(result_L, '   ', result_R)
    
    # except:
    #     pass

    t_end = time.time()
    # print('total time: ', (t_end - t_start) * 1000)  # ms

    # t = t_end - t_start
    # if t<=0.03:
    #     time.sleep(0.03-t)
    
    # t_img += 0.0333333

    # 这里保存的是一张图片所有数据（距离，分类结果，分类概率等）的平均值
    if time_img>=float(t_img_end)-1:           
        scipy.io.savemat('../result_mat/result_img_'+str(sit)+'.mat',   # 需要根据实际情况修改一下
                        {'img_L': results_L_list, 'img_R': results_R_list,
                        # 'img_x_L': xs_L_list, 'img_x_R': xs_R_list,
                        # 'img_y_L': ys_L_list, 'img_y_R': ys_R_list,
                        # 'img_d_L': ds_L_list, 'img_d_R': ds_R_list,
                        # 'img_Re_L': Res_L_list, 'img_Re_R': Res_R_list,
                        # 'img_softmax_L': softmax_L_list, 'img_softmax_R': softmax_R_list,
                        'img_t': ts_list})  # 写入mat文件
        # scipy.io.savemat('./img_result/result_img_'+str(sit)+'.mat',   # 需要根据实际情况修改一下
        #                 {'img_L': results_L_list, 'img_R': results_R_list,
        #                 'img_x_L': xs_L_list, 'img_x_R': xs_R_list,
        #                 'img_y_L': ys_L_list, 'img_y_R': ys_R_list,
        #                 'img_d_L': ds_L_list, 'img_d_R': ds_R_list,
        #                 'img_Re_L': Res_L_list, 'img_Re_R': Res_R_list,
        #                 'img_softmax_L': self.buf_softmax_L, 'img_softmax_R': self.buf_softmax_R,
        #                 'img_t': ts_list})  # 写入mat文件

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
        self.buf_softmax_L = []
        self.buf_softmax_R = []

    def run(self):
        global v, delta_f, delta_r, image_result, image_get, GL_image_bv, SWangle
        global GL_xs_traj1, GL_ys_traj1, GL_xs_traj2, GL_ys_traj2
        global GL_xs_bv_sec1, GL_ys_bv_sec1, GL_xs_bv_sec2, GL_ys_bv_sec2, GL_Xs_bv_sec1, GL_Ys_bv_sec1, GL_Xs_bv_sec2, GL_Ys_bv_sec2
        global GL_predicted, GL_predicted_L, GL_predicted_R, GL_softmax_L, GL_softmax_R, GL_numL, GL_numR, GL_numLR
        global net_Classify
        global img_rd_mask

        files = os.listdir(path)
        files.sort(key=lambda x: int(x[0:-4]))

        print('time_img_start: ', t_img_st, '; time_img_end: ', t_img_end)

        for file in files:

            time_img = float(file[0:-4])
            # print('time_img_start: ', t_img_st, '; time_img_end: ', t_img_end)
            print('time_img_temp: ', time_img)
            if time_img<float(t_img_st) or time_img>float(t_img_end):
                continue

            t_start = time.time()
            img = cv2.imread(path+file)
            # img = cv2.imread(path + file)
            image_get = cv2.resize(img, dsize=(1920, 1200))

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

            average_value = calculate_average_value(img)
                # print("average_value: ", average_value)        
            if average_value>125:
                net_Classify = net_Classify_high
                print('high brightness')
            elif average_value<70:
                net_Classify = net_Classify_low
                print('low brightness')
            else:
                net_Classify = net_Classify_mid
                print('mid brightness')

            M = getcvH(xmin, xmax, ymin, ymax, w, h, H)
            img_bv = InvProjTrans(w, h, M, self.img)
            # 作出左右车轮的预测轨迹
            print('v = ',self.v)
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
            
            # 在左右车轮的预测轨迹上切割图象块            
            try:
                ## old
                # [img_sec1, xs_bv_sec1, ys_bv_sec1, Xs_bv_sec1, Ys_bv_sec1, d_bv_sec1] = ImgSecExtract(img_bv, xmin, xmax, ymin, ymax, w, h, x_step, y_step, Xs_traj1, Ys_traj1, num_sec, distl)
                # num_L = img_sec1.shape[3]
                ## new
                [img_sec1, xs_bv_sec1, ys_bv_sec1, Xs_bv_sec1, Ys_bv_sec1, d_bv_sec1] = ImgSecExtract1(img_bv, xmin, xmax, ymin, ymax, w, h, x_step, y_step, Xs_traj1, Ys_traj1, num_sec, distl)
                num_L = img_sec1.shape[0]
                # print('left img sec success')
            except:
                pass
            
            try:
                ## old
                # [img_sec2, xs_bv_sec2, ys_bv_sec2, Xs_bv_sec2, Ys_bv_sec2, d_bv_sec2] = ImgSecExtract(img_bv, xmin, xmax, ymin, ymax, w, h, x_step, y_step, Xs_traj2, Ys_traj2, num_sec, distr)
                # num_R = img_sec2.shape[3]
                ## new
                [img_sec2, xs_bv_sec2, ys_bv_sec2, Xs_bv_sec2, Ys_bv_sec2, d_bv_sec2] = ImgSecExtract1(img_bv, xmin, xmax, ymin, ymax, w, h, x_step, y_step, Xs_traj2, Ys_traj2, num_sec, distr)
                num_R = img_sec2.shape[0]
                # print('right img sec success')
            except:
                pass
            
            # ##################### unet selection ---> #####################
            try:
                # img_org = self.img.copy()
                img1 = self.img.copy()
                img1 = cv2.resize(img1, (200,200), interpolation=cv2.INTER_AREA)
                img1 = Image.fromarray(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB))
                img1 = tf_Unet(img1).unsqueeze(0)
                img1 = img1.to(device)
                img1 = net_seg(img1)   # UNet
                img1 = img1.squeeze(0)
                img1 = img1.to('cpu')
                img1 = tf(img1)
                img1 = cv2.cvtColor(np.asarray(img1), cv2.COLOR_RGB2BGR)
                img_mask = cv2.resize(img1,(W_cam,H_cam))   # get the segmentation result

                cv2.imshow("img_mask", cv2.resize(img_mask,dsize=(640,400)))    # 路面区域蒙版
                cv2.waitKey(1)
                mask_save_path = '/home/hyf/桌面/zwr/路面分类/测试图像/Unet/result/' + str(time_img) + 'mask.jpg'
                img_mask1 = cv2.convertScaleAbs(img_mask)
                cv2.imwrite(mask_save_path, img_mask1)

                # print(img_mask.shape)
                # img_mask = img_mask * 0 + 255
                # img_mask = np.random.uniform(low=0.0, high=255.0, size=(1200,1920,3)).astype(np.uint8)
                # print(np.mean(img_mask))
                # img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
                
                ImgLock.acquire()
                img_rd_mask = img_mask
                ImgLock.release()
                
                img_mask_bv = InvProjTrans(w, h, M, img_mask)
                img_mask_bv1 = cv2.cvtColor(img_mask_bv, cv2.COLOR_BGR2GRAY)
                _, img_mask_bv1 = cv2.threshold(img_mask_bv1, 127, 255, cv2.THRESH_BINARY)
                cv2.imshow("img_mask_bv", img_mask_bv1)    # 路面区域蒙版
                cv2.waitKey(1)
                mask_bv_save_path = '/home/hyf/桌面/zwr/路面分类/测试图像/Unet/result/' + str(time_img) + 'mask_bv.jpg'
                cv2.imwrite(mask_bv_save_path, img_mask_bv1)
                
                w_sec = int(h/num_sec)
                pixel_th = 765
                
                ind1_slt = []
                ind2_slt = []
                # xs_traj1_slt = []
                # ys_traj1_slt = []
                # xs_traj2_slt = []
                # ys_traj2_slt = []
                # xs_bv_sec1_slt = []
                # ys_bv_sec1_slt = []
                # xs_bv_sec2_slt = []
                # ys_bv_sec2_slt = []
                # Xs_bv_sec1_slt = []
                # Ys_bv_sec1_slt = []
                # Xs_bv_sec2_slt = []
                # Ys_bv_sec2_slt = []
                # img_sec1_slt = []
                # img_sec2_slt = []
                # d_bv_sec1_slt = []
                # d_bv_sec2_slt = []
                
                
                for ii in range(num_L):
                    flg_temp = 1
                    try:
                        if (int(img_mask_bv1[int(ys_bv_sec1[ii]-w_sec/2)+1, int(xs_bv_sec1[ii]-w_sec/2)+1]) 
                        + int(img_mask_bv1[int(ys_bv_sec1[ii]-w_sec/2)+1, int(xs_bv_sec1[ii]-w_sec/2)+int(w_sec)-1]) 
                        + int(img_mask_bv1[int(ys_bv_sec1[ii]-w_sec/2)+int(w_sec)-1, int(xs_bv_sec1[ii]-w_sec/2)+1]) 
                        + int(img_mask_bv1[int(ys_bv_sec1[ii]-w_sec/2)+int(w_sec)-1, int(xs_bv_sec1[ii]-w_sec/2)+int(w_sec)-1])<pixel_th):
                            flg_temp = 0
                    except:
                        pass
                    
                    if flg_temp==1:
                        ind1_slt.append(ii)
                        # xs_traj1_slt.append(xs_traj1[ii])
                        # ys_traj1_slt.append(ys_traj1[ii])
                        # xs_bv_sec1_slt.append(xs_bv_sec1[ii])
                        # ys_bv_sec1_slt.append(ys_bv_sec1[ii])
                        # Xs_bv_sec1_slt.append(Xs_bv_sec1[ii])
                        # Ys_bv_sec1_slt.append(Ys_bv_sec1[ii])
                        # img_sec1_slt.append(img_sec1[ii])
                        # d_bv_sec1_slt.append(d_bv_sec1[ii])
                
                for ii in range(num_R):
                    flg_temp = 1
                    try:
                        if (int(img_mask_bv1[int(ys_bv_sec2[ii]-w_sec/2)+1, int(xs_bv_sec2[ii]-w_sec/2)+1]) 
                        + int(img_mask_bv1[int(ys_bv_sec2[ii]-w_sec/2)+1, int(xs_bv_sec2[ii]-w_sec/2)+int(w_sec)-1]) 
                        + int(img_mask_bv1[int(ys_bv_sec2[ii]-w_sec/2)+int(w_sec)-1, int(xs_bv_sec2[ii]-w_sec/2)+1]) 
                        + int(img_mask_bv1[int(ys_bv_sec2[ii]-w_sec/2)+int(w_sec)-1, int(xs_bv_sec2[ii]-w_sec/2)+int(w_sec)-1])<pixel_th):
                            flg_temp = 0
                    except:
                        pass
                    
                    if flg_temp==1:
                        ind2_slt.append(ii)
                        # xs_traj2_slt.append(xs_traj2[ii])
                        # ys_traj2_slt.append(ys_traj2[ii])
                        # xs_bv_sec2_slt.append(xs_bv_sec2[ii])
                        # ys_bv_sec2_slt.append(ys_bv_sec2[ii])
                        # Xs_bv_sec2_slt.append(Xs_bv_sec2[ii])
                        # Ys_bv_sec2_slt.append(Ys_bv_sec2[ii])
                        # img_sec2_slt.append(img_sec2[ii])
                        # d_bv_sec2_slt.append(d_bv_sec2[ii])
                try:
                    num_L_temp = len(ind1_slt)
                    # xs_traj1_slt = np.zeros(num_L_temp)
                    # ys_traj1_slt = np.zeros(num_L_temp)
                    xs_bv_sec1_slt = np.zeros(num_L_temp)
                    ys_bv_sec1_slt = np.zeros(num_L_temp)
                    Xs_bv_sec1_slt = np.zeros(num_L_temp)
                    Ys_bv_sec1_slt = np.zeros(num_L_temp)
                    img_sec1_slt = np.zeros((num_L_temp, 64, 64, 3))
                    d_bv_sec1_slt = np.zeros(num_L_temp)
                    
                    for ii in range(num_L_temp):
                        # xs_traj1_slt[ii] = xs_traj1[ind1_slt[ii]]
                        # ys_traj1_slt[ii] = ys_traj1[ind1_slt[ii]]
                        xs_bv_sec1_slt[ii] = xs_bv_sec1[ind1_slt[ii]]
                        ys_bv_sec1_slt[ii] = ys_bv_sec1[ind1_slt[ii]]
                        Xs_bv_sec1_slt[ii] = Xs_bv_sec1[ind1_slt[ii]]
                        Ys_bv_sec1_slt[ii] = Ys_bv_sec1[ind1_slt[ii]]
                        img_sec1_slt[ii] = img_sec1[ind1_slt[ii]]
                        d_bv_sec1_slt[ii] = d_bv_sec1[ind1_slt[ii]]
                    
                    
                    img_sec1 = img_sec1_slt
                    d_bv_sec1 = d_bv_sec1_slt
                    # xs_traj1 = xs_traj1_slt.astype(np.int16)
                    # ys_traj1 = ys_traj1_slt.astype(np.int16)
                    xs_bv_sec1 = xs_bv_sec1_slt.astype(np.int16)
                    ys_bv_sec1 = ys_bv_sec1_slt.astype(np.int16)
                    Xs_bv_sec1 = Xs_bv_sec1_slt
                    Ys_bv_sec1 = Ys_bv_sec1_slt
                    
                except:
                    pass
                
                try:
                    num_R_temp = len(ind2_slt)
                    # xs_traj2_slt = np.zeros(num_R_temp)
                    # ys_traj2_slt = np.zeros(num_R_temp)
                    xs_bv_sec2_slt = np.zeros(num_R_temp)
                    ys_bv_sec2_slt = np.zeros(num_R_temp)
                    Xs_bv_sec2_slt = np.zeros(num_R_temp)
                    Ys_bv_sec2_slt = np.zeros(num_R_temp)
                    img_sec2_slt = np.zeros((num_R_temp, 64, 64, 3))
                    d_bv_sec2_slt = np.zeros(num_R_temp)
                    
                    for ii in range(num_R_temp):
                        # xs_traj2_slt[ii] = xs_traj2[ind2_slt[ii]]
                        # ys_traj2_slt[ii] = ys_traj2[ind2_slt[ii]]
                        xs_bv_sec2_slt[ii] = xs_bv_sec2[ind2_slt[ii]]
                        ys_bv_sec2_slt[ii] = ys_bv_sec2[ind2_slt[ii]]
                        Xs_bv_sec2_slt[ii] = Xs_bv_sec2[ind2_slt[ii]]
                        Ys_bv_sec2_slt[ii] = Ys_bv_sec2[ind2_slt[ii]]
                        img_sec2_slt[ii] = img_sec2[ind2_slt[ii]]
                        d_bv_sec2_slt[ii] = d_bv_sec2[ind2_slt[ii]]
                    
                    img_sec2 = img_sec2_slt
                    d_bv_sec2 = d_bv_sec2_slt
                    # xs_traj2 = xs_traj2_slt.astype(np.int16)
                    # ys_traj2 = ys_traj2_slt.astype(np.int16)
                    xs_bv_sec2 = xs_bv_sec2_slt.astype(np.int16)
                    ys_bv_sec2 = ys_bv_sec2_slt.astype(np.int16)
                    Xs_bv_sec2 = Xs_bv_sec2_slt
                    Ys_bv_sec2 = Ys_bv_sec2_slt
                    
                except:
                    pass
                
                num_L = img_sec1.shape[0]
                num_R = img_sec2.shape[0]
                # print(num_L, "   ", num_R)
                
            except:
                pass
            # ##################### <--- unet selection #####################
            
            # 图象块的预处理，转为tensor张量，并且归一化   
            try:
                ## old
                # img_sec = np.concatenate((img_sec1, img_sec2), axis=3).astype(np.uint8)
                
                ## new
                img_sec = np.concatenate((img_sec1, img_sec2), axis=0).astype(np.uint8)
                img_sec = img_sec.transpose((0, 3, 1, 2))
                img_sec_np = np.copy(img_sec)
                img_sec = torch.from_numpy(img_sec)
                img_sec = img_sec / 255.0
                # print('img sec shape: ', img_sec.shape)   # (16, 3, 64, 64)
                
            except:
                pass
            
            
            num_LR = num_L + num_R
            
            try:
                # xs_bv_sec1 = xs_bv_sec1[0:num_L]
                # ys_bv_sec1 = ys_bv_sec1[0:num_L]
                # xs_bv_sec2 = xs_bv_sec2[0:num_R]
                # ys_bv_sec2 = ys_bv_sec2[0:num_R]
                # Xs_bv_sec1 = Xs_bv_sec1[0:num_L]
                # Ys_bv_sec1 = Ys_bv_sec1[0:num_L]
                # Xs_bv_sec2 = Xs_bv_sec2[0:num_R]
                # Ys_bv_sec2 = Ys_bv_sec2[0:num_R]
                # d_bv_sec1 = d_bv_sec1[0:num_L]
                # d_bv_sec2 = d_bv_sec2[0:num_R]
                
                ## old
                # Imgs = tf_Classify(Image.fromarray(img_sec[:, :, :, 0])).unsqueeze(0)
                # for i in range(1, num_LR):
                #     imgs = tf_Classify(Image.fromarray(img_sec[:, :, :, i])).unsqueeze(0)
                #     Imgs = torch.cat([Imgs, imgs], dim=0)
                
                # 对图像进行分类
                ## new
                Imgs = tf_Classify(img_sec)  # 对图像的预处理操作，归一化
                
                Imgs = Imgs.to(device)
                # print(Imgs)
                
                t1 = time.time()
                cls_result = net_Classify(Imgs)  # 对图像进行分类
                t2 = time.time()
                print('CNN time: ', (t2 - t1) * 1000)  # ms

                _, predicted = torch.max(cls_result, 1)

                sum0 = (predicted == 0).sum().item()
                sum1 = (predicted == 1).sum().item()
                sum2 = (predicted == 2).sum().item()
                sum3 = (predicted == 3).sum().item()
                sum4 = (predicted == 4).sum().item()
                sum5 = (predicted == 5).sum().item()
                sums = [sum0, sum1, sum2, sum3, sum4, sum5]
                result = sums.index(max(sums))
                
                # 输出分类结果的概率，感觉这个地方得把代码跑一下，看看具体的输出结果
                # 这段代码的主要作用是将原始的分类结果通过 Softmax 转换为概率分布，然后根据类别映射表进行类别索引的转换，最后将分类结果分割为左右两部分，并分别获取每部分的最终分类结果。
                softmax = torch.nn.Softmax(dim=1)
                cls_result_softmax = softmax(cls_result)
                cls_result_softmax = cls_result_softmax.detach().to('cpu').numpy()
                # print(cls_result_softmax.shape)

                # 路面种类重新排序，不需要
                # cls_result_softmax1 = np.zeros((num_LR, N_cls_all))
                # for i in range(n_cls):
                #     cls_result_softmax1[:, cls_trans[i]] = cls_result_softmax[:, i]
                # cls_result_softmax = cls_result_softmax1
                # print(cls_result_softmax)
                # print('--------------')
                
                cls_result_softmax_L = cls_result_softmax[0:num_L]
                cls_result_softmax_R = cls_result_softmax[num_L:num_LR]
                # print(cls_result_softmax_L)
                # print(cls_result_softmax_L.shape)
                
                cls_result_L = np.argmax(cls_result_softmax_L, axis=1)   # 取概率最大的类别作为分类结果
                cls_result_R = np.argmax(cls_result_softmax_R, axis=1)
                # print(cls_result_L)
                # print(cls_result_L.shape)
                

                # 图像处理：将每张图像从 BGR 转换为 HSV 颜色空间，并计算其 H 和 V 通道的均值。
                # 权重计算：根据 H 和 V 的值从 avg1 矩阵中获取权重值，并将其存储到 w_e_img 数组中。
                # 预测结果处理：将预测结果从 PyTorch 张量转换为 NumPy 数组，并通过 cls_trans 映射表进行类别索引的转换。
                # 分割预测结果：将预测结果分割为左右两部分，分别存储在 predicted_L 和 predicted_R 中。
                w_e_img = np.zeros((num_LR), dtype=np.float64)
                for i in range(num_LR):
                    ## old
                    # img_temp = img_sec[:, :, :, i]
                    # img_temp1 = cv2.cvtColor(img_temp, cv2.COLOR_BGR2HSV)
                    # h1 = img_temp1[:, :, 0].mean()
                    # # s1 = img_temp1[:, :, 1].mean()
                    # v1 = img_temp1[:, :, 2].mean()
                    
                    ## new
                    img_temp = img_sec_np[i, :, :, :]
                    img_temp = img_temp.transpose((1, 2, 0))
                    img_temp1 = cv2.cvtColor(img_temp, cv2.COLOR_BGR2HSV)
                    # h1 = img_temp1[0, :, :].mean()
                    # s1 = img_temp1[1, :, :].mean()
                    v1 = img_temp1[2, :, :].mean()
                    # print("v1:", v1)
                    for j in range(len(bright_low)):
                        # print("[bright_low, bright_up], ", bright_low[j], bright_up[j])
                        if bright_low[j]<=v1<=bright_up[j]:
                            wtemp = float(acc[j])

                    if wtemp<0.1:
                        wtemp = 0.1
                    w_e_img[i] = wtemp
                    # print("wtemp:", wtemp)
                
                predicted = predicted.detach().to('cpu').numpy()
                # print('predicted: ', predicted)
                # for i in range(num_LR):
                #     predicted[i] = cls_trans[predicted[i]]
                predicted_L = predicted[0:num_L]
                predicted_R = predicted[num_L:num_LR]
                
                if self.v >= 5/3.6 and abs(self.SWangle)<=140:
                    # 输出的softmax有问题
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
                    # print("msg.buf: ", len(msg.buf))  # 都是一维数组
                    # print("cls_result_softmax:", cls_result_softmax.shape)
                    # print("msg.buf_w: ", msg.buf_w.shape)
                    # print("msg.X1: ", msg.X1.shape)
                    # print("msg.buf_cls_L: ", msg.buf_cls_L.shape)
                    print("zcm publish")
                        
                    self.zcm.publish("result_img", msg)  
            except:
                pass

            # print('d1: ', d_bv_sec1)
            # print('d2: ', d_bv_sec2)
            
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
            print('total time: ', (t_end - t_start) * 1000)  # ms

            t = t_end - t_start
            if t<=0.03:
                time.sleep(0.03-t)
            
            # print('GL_predicted: ', GL_predicted)

            Visualization(GL_image_bv, image_get, GL_xs_bv_sec1, GL_ys_bv_sec1, GL_xs_bv_sec2, GL_ys_bv_sec2, GL_xs_traj1, GL_ys_traj1, 
                        GL_xs_traj2, GL_ys_traj2, GL_numL, GL_numR, GL_numLR, GL_predicted, d_bv_sec1, d_bv_sec2)

            # Save_result(self, GL_predicted, GL_numL, GL_numR, GL_numLR, GL_Xs_bv_sec1, GL_Ys_bv_sec1, GL_Xs_bv_sec2, GL_Ys_bv_sec2, 
            #             d_bv_sec1, d_bv_sec2, w_e_img, GL_softmax_L, GL_softmax_R, t_img, time_img)
        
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

#################### get trajectory and extract image sections ####################
def main():
    global bright_low, bright_up, acc
    data = scipy.io.loadmat('acc_brightness.mat')
    bright_low = data['lower_bounds']
    bright_up = data['upper_bounds']
    acc = data['accuracy']
    bright_low = bright_low[0].astype(np.float64)
    bright_up = bright_up[0].astype(np.float64)
    acc = acc[0].astype(np.float64)
    print("bright_low: ", bright_low)
    print("bright_up: ", bright_up)
    print("accuracy: ", acc)

    # ###################### zcm setting ######################
    zcm1 = ZCM("ipc")
    if not zcm1.good():
        print("Unable to initialize zcm")
        exit()

    # msg_CAN = MsgCanInfoSignal()
    # msg_fusion = result_fusion() 

    # zcm1.start()
    # subs1 = zcm1.subscribe("MsgCanInfoSignal1", msg_CAN, handler_CAN)
    # subs3 = zcm1.subscribe("result_fusion", msg_fusion, handler_fusion_result)

    thread3 = Classify(3, "img_classify")   # classification
    thread4 = zcmthread(4, "zcm", zcm1)   # zcm
    thread4.start()
    thread3.start()
    thread3.join()
    thread4.join()
    # Classify()

if __name__ == '__main__':
    main()
       
        



