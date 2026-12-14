"""
全局配置模块
功能：集中管理系统的路径、摄像头、算法与匹配等全部可调参数，
     其他模块只从本文件读取配置，修改后无需改动任何代码。
"""

import os
import sys

# ============ 路径配置 ============
# 打包(PyInstaller)后以exe所在目录为根，data目录与exe同级；源码运行时以本文件目录为根
if getattr(sys, "frozen", False):
    BASE_DIR = os.path.dirname(sys.executable)
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")                 # 数据目录
FACE_DB_SQLITE = os.path.join(DATA_DIR, "face_db.db")     # 人脸特征库(SQLite)
FACE_DB_PATH = os.path.join(DATA_DIR, "face_db.npz")      # 旧版npz库(仅作首次迁移来源)
CAPTURE_DIR = os.path.join(DATA_DIR, "captures")          # 审计抓拍图像保存目录
MATCH_LOG_PATH = os.path.join(DATA_DIR, "match_log.csv")  # 比对审计日志(CSV)

# ============ 摄像头配置 ============
CAMERA_INDEX = 1        # 外置USB摄像头索引，0 通常为内置摄像头；打不开时可尝试 0 / 2
FRAME_WIDTH = 640       # 采集分辨率(宽)
FRAME_HEIGHT = 480      # 采集分辨率(高)

# ============ 人脸检测配置(MTCNN) ============
FACE_SIZE = 160             # 对齐后统一人脸尺寸，FaceNet 标准输入
MIN_FACE_SIZE = 30          # 可检测的最小人脸(像素)，越小越灵敏但越慢
DET_PROB_THRESHOLD = 0.9    # 检测置信度阈值，低于该值的框会被过滤

# ============ 特征提取配置(FaceNet) ============
EMBED_DIM = 512             # 特征向量维度

# ============ 比对判定配置 ============
COSINE_THRESHOLD = 0.5      # 余弦相似度阈值：sim >= 阈值 判为同一人(可在UI中实时调节)
                            # 经验值0.4~0.6，需用自己采集的数据多次实验标定
MATCH_INTERVAL = 0.5        # 自动比对周期(秒)，兼顾实时性与CPU占用

# ============ 人员注册配置 ============
REGISTER_SAMPLES = 5        # 注册时尝试采集的样本帧数
REGISTER_MIN_SAMPLES = 3    # 注册成功的最少有效样本数
REGISTER_INTERVAL = 0.3     # 相邻样本的采集间隔(秒)

# ============ 审计日志配置 ============
ENABLE_MATCH_LOG = True     # 比对/注册/删除事件追加写入CSV并保存抓拍图(审计回溯)
LOG_ON_CHANGE_ONLY = True   # 仅当判定结果变化时记录比对行，避免每0.5秒重复一行
