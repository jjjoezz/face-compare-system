"""
人脸特征提取模块
功能：封装 FaceNet(InceptionResnetV1, VGGFace2预训练) 模型，
     将 160x160 对齐人脸映射为 512 维 L2 归一化特征向量，
     实现任务书要求的"高维特征映射"。
"""

import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1

import config


class FaceEmbedder:
    """FaceNet 特征提取器"""

    def __init__(self, device="cpu"):
        """
        加载预训练模型并切换到推理模式
        :param device: "cpu" 或 "cuda"；首次运行会自动下载权重(约100MB)
        """
        self.device = device
        self.model = InceptionResnetV1(pretrained="vggface2", device=device)
        self.model.eval()   # 推理模式，关闭 BN 等训练行为

    def extract(self, face_img):
        """
        提取单张对齐人脸的特征向量
        :param face_img: (FACE_SIZE, FACE_SIZE, 3) uint8 RGB 对齐人脸
        :return: (EMBED_DIM,) float32 L2归一化特征向量
        """
        tensor = torch.from_numpy(face_img.astype(np.float32))
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)      # HWC -> (1, C, H, W)
        tensor = (tensor - 127.5) / 128.0                  # FaceNet 标准归一化
        with torch.no_grad():                              # 关闭梯度计算，提速省内存
            embedding = self.model(tensor.to(self.device))
        embedding = embedding.squeeze(0).cpu().numpy()
        norm = float(np.linalg.norm(embedding))
        if norm > 0:
            embedding = embedding / norm                   # L2归一化，便于用余弦相似度
        return embedding.astype(np.float32)
