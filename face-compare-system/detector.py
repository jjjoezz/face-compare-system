"""
人脸检测与对齐模块
功能：封装 MTCNN 完成人脸定位(边界框、置信度、5个关键点)，
     并基于关键点做相似变换对齐，输出统一 160x160 的RGB人脸图像。
对齐说明：采用标准112x112五点模板(双眼/鼻尖/两侧嘴角)等比放大作为对齐目标，
         消除拍摄角度与轻微姿态偏转带来的误差。
"""

import cv2
import numpy as np
from facenet_pytorch import MTCNN

import config

# 112x112 标准人脸五点关键点模板(ArcFace 通用模板)
_LANDMARK_TEMPLATE_112 = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)


class FaceDetector:
    """MTCNN 人脸检测器：提供检测、关键点对齐、检测+对齐一体化接口"""

    def __init__(self, device="cpu"):
        """
        初始化 MTCNN 检测器
        :param device: 运算设备，"cpu" 或 "cuda"
        """
        self.device = device
        self.mtcnn = MTCNN(
            image_size=config.FACE_SIZE,
            margin=0,
            min_face_size=config.MIN_FACE_SIZE,
            thresholds=[0.6, 0.7, 0.7],
            factor=0.709,
            post_process=False,     # 不做白化，归一化由特征提取模块负责
            select_largest=False,
            keep_all=True,          # 返回所有检出的人脸
            device=device,
        )
        # 对齐目标：模板关键点等比放大到 FACE_SIZE 尺寸
        self._reference = _LANDMARK_TEMPLATE_112 * (config.FACE_SIZE / 112.0)

    def detect(self, image):
        """
        检测图像中的所有人脸
        :param image: RGB格式 ndarray，形状(H, W, 3)，uint8
        :return: 人脸信息列表，每项含 box(x1,y1,x2,y2) / prob(置信度) /
                 landmarks(5x2 关键点)；未检出时为空列表
        """
        boxes, probs, landmarks = self.mtcnn.detect(image, landmarks=True)
        faces = []
        if boxes is None:
            return faces
        # facenet-pytorch 2.6.0 内部用 dtype=object 包装返回值，在新版 numpy 下
        # 拿到的是 object 数组而非浮点数组，必须先转 float 才能做 isnan 等运算
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        probs = np.asarray(probs, dtype=np.float32).reshape(-1)
        landmarks = np.asarray(landmarks, dtype=np.float32).reshape(-1, 5, 2)
        for box, prob, lm in zip(boxes, probs, landmarks):
            if np.isnan(prob) or prob < config.DET_PROB_THRESHOLD:
                continue                    # 过滤低置信度误检
            if lm is None or np.isnan(lm).any():
                continue                    # 关键点缺失的框无法对齐，同样丢弃
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            faces.append({
                "box": (x1, y1, x2, y2),
                "prob": float(prob),
                "landmarks": np.asarray(lm, dtype=np.float32),
            })
        return faces

    def align(self, image, face):
        """
        将单个人脸按其5关键点做相似变换对齐到标准尺寸
        :param image: 原始RGB图像
        :param face: detect() 输出的单个人脸信息
        :return: (FACE_SIZE, FACE_SIZE, 3) uint8 RGB 对齐人脸
        """
        src = face["landmarks"].astype(np.float32)
        matrix, _ = cv2.estimateAffinePartial2D(src, self._reference)
        if matrix is not None:
            return cv2.warpAffine(image, matrix, (config.FACE_SIZE, config.FACE_SIZE))
        return self._crop_by_box(image, face["box"])   # 变换退化时退回边框裁剪

    def detect_and_align(self, image):
        """
        一次完成检测+对齐
        :param image: RGB格式 ndarray
        :return: detect() 结果，每项额外含 face 字段(对齐后的人脸图像)
        """
        faces = self.detect(image)
        for face in faces:
            face["face"] = self.align(image, face)
        return faces

    @staticmethod
    def _crop_by_box(image, box, margin_ratio=0.25):
        """
        按边界框裁剪人脸(带边距)并缩放到标准尺寸，作为对齐失败时的降级方案
        :param image: 原始RGB图像
        :param box: (x1, y1, x2, y2)
        :param margin_ratio: 边距比例(相对人脸尺寸)
        :return: (FACE_SIZE, FACE_SIZE, 3) uint8 图像
        """
        x1, y1, x2, y2 = box
        side = int(max(x2 - x1, y2 - y1) * (1 + margin_ratio))
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        xa = max(0, cx - side // 2)
        ya = max(0, cy - side // 2)
        xb = min(image.shape[1], xa + side)
        yb = min(image.shape[0], ya + side)
        crop = image[ya:yb, xa:xb]
        if crop.size == 0:
            return np.zeros((config.FACE_SIZE, config.FACE_SIZE, 3), dtype=np.uint8)
        return cv2.resize(crop, (config.FACE_SIZE, config.FACE_SIZE))
