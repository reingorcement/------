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

import torch
import cv2
import numpy as np
from torchvision import transforms
from ProjectiveTransformation import ProjTrans, getcvH, InvProjTrans, Traj1, ImgSecExtract
from PIL import Image

# 硬件配置
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# 全局锁
ImgLock = threading.Lock()
CANLock = threading.Lock()
ResultLock = threading.Lock()

class AutonomousSystem:
    def __init__(self):
        # 传感器数据
        self.image_get = np.ones((1200, 1920, 3), dtype=np.uint8)
        self.v = 0.0  # 车速 (m/s)
        self.SWangle = 0.0  # 方向盘转角
        
        # 坐标系参数
        self.xmin, self.xmax = 6.5, 12.5
        self.ymin, self.ymax = -2.25, 2.25
        self.H = np.array([[2.50940759e-04, 2.18161348e-03, -8.99122280e+00],
                         [2.96795337e-03, -3.99352574e-04, -2.05688743e+00],
                         [4.39937733e-05, -1.81446600e-03, 1.00000000e+00]])
        
        # 鸟瞰图参数
        self.bv_width, self.bv_height = 360, 480
        self.x_step = (self.xmax - self.xmin) / (self.bv_height-1)
        self.y_step = (self.ymax - self.ymin) / (self.bv_width-1)

        # 初始化ZCM
        self.zcm = ZCM("ipc")
        self._init_zcm_handlers()

        # 初始化模型
        self.model = self.load_model(mode=2)

    def _init_zcm_handlers(self):
        """初始化ZCM消息处理器"""
        self.zcm.subscribe("MsgCanInfoSignal1", self._can_handler)
        self.zcm.subscribe("CompressedImage", self._image_handler)
        self.zcm.subscribe("result_fusion", self._fusion_handler)

    def _can_handler(self, channel, msg):
        """CAN总线数据处理"""
        with CANLock:
            self.v = msg.Vx_INS_SMotion_ms
            self.SWangle = msg.SWangle_deg

    def _image_handler(self, channel, msg):
        """图像数据处理"""
        with ImgLock:
            self.image_get = cv2.imdecode(np.array(msg.buf).astype(np.uint8), 1)

    def _fusion_handler(self, channel, msg):
        """融合结果处理"""
        with ResultLock:
            self.fusion_results = (msg.buf_L, msg.buf_R)

    def load_model(self, mode=2):
        """加载预训练模型"""
        model_map = {
            1: ("model/ShuffleNet_0412_32.pkl", ShuffleNet5.ShuffleNetG3, 5),
            2: ("model/ShuffleNet_0126_East_2cls_1Dry_5Low_Epoch9.pkl", ShuffleNet2.ShuffleNetG3, 2),
            3: ("model/ShuffleNet_0307_33.pkl", ShuffleNet3.ShuffleNetG3, 3)
        }
        
        model_path, model_class, _ = model_map.get(mode, model_map  :reference[]{#2})
        model = model_class()
        model.load_state_dict(torch.load(model_path))
        return model.to(device).eval()

   def run_system(self):
        """启动系统线程"""
        threads = [
            threading.Thread(target=self.visualization_thread),
            threading.Thread(target=self.processing_thread),
            threading.Thread(target=self.zcm.handle)
        ]
        
        for t in threads:
            t.daemon = True
            t.start()
        
        try:
            while True: time.sleep(1)
        except KeyboardInterrupt:
            self.zcm.stop()

    def processing_thread(self):
        """核心处理线程"""
        transform = transforms.Compose([
            transforms.Resize(64),
            transforms.CenterCrop(64),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        while True:
            start_time = time.time()
            
            # 获取最新数据
            with ImgLock:
                img = self.image_get.copy()
            
            # 生成鸟瞰图
            M = getcvH(self.xmin, self.xmax, self.ymin, self.ymax, 
                      self.bv_width, self.bv_height, self.H)
            bv_img = InvProjTrans(self.bv_width, self.bv_height, M, img)

            # 轨迹预测
            trajectory = Traj1(self.SWangle, 0, self.v, 1.156, 1.149)
            
            # 图像分块处理
            img_sec = self.extract_image_sections(bv_img, trajectory)
            
            # 模型推理
            if img_sec is not None:
                inputs = torch.stack([transform(Image.fromarray(sec)) for sec in img_sec])
                with torch.no_grad():
                    outputs = self.model(inputs.to(device))
                
                self.publish_results(outputs.cpu().numpy())

            # 维持处理频率
            elapsed = time.time() - start_time
            if elapsed < 0.03:
                time.sleep(0.03 - elapsed)

    def extract_image_sections(self, bv_img, trajectory):
        """从鸟瞰图中提取关注区域"""
        # 实现具体的图像分块逻辑
        # 返回分割后的图像块列表
        return []

    def publish_results(self, predictions):
        """发布处理结果"""
        msg = result_img()
        msg.timestamp = time.time()
        msg.buf = predictions.flatten().tolist()
        self.zcm.publish("result_img", msg)

    def visualization_thread(self):
        """可视化线程"""
        while True:
            # 获取最新数据
            with ResultLock:
                display_img = self.image_get.copy()
            
            # 实现可视化逻辑
            cv2.imshow("Camera View", cv2.resize(display_img, (640, 400)))
            cv2.waitKey(1)

if __name__ == "__main__":
    system = AutonomousSystem()
    system.run_system()