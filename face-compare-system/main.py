"""
程序入口模块
功能：装配各算法模块与线程，初始化UI主窗口并启动应用程序。
运行条件：已安装 requirements.txt 中的依赖；
         首次运行需联网自动下载 FaceNet 预训练权重(约100MB)，之后可离线运行。
"""

import os
import sys

# 打包版：FaceNet权重预置于exe旁的torch-cache目录，免首次联网下载
if getattr(sys, "frozen", False):
    os.environ.setdefault(
        "TORCH_HOME", os.path.join(os.path.dirname(sys.executable), "torch-cache"))

import torch
from PySide6.QtWidgets import QApplication

import config
from camera import CameraThread
from detector import FaceDetector
from embedder import FaceEmbedder
from face_db import FaceDatabase
from matcher import FaceMatcher
from ui.main_window import MainWindow
from worker import AnalyzeWorker


def main():
    """组装并启动系统"""
    # 1. 初始化算法模块(自动选择CPU/GPU)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[main] 运行设备: {device}")
    print("[main] 正在加载 MTCNN 与 FaceNet 模型(首次运行会自动下载权重)...")
    detector = FaceDetector(device=device)
    embedder = FaceEmbedder(device=device)

    # 2. 初始化人脸库(SQLite)与比对器
    face_db = FaceDatabase(config.FACE_DB_SQLITE)
    matcher = FaceMatcher(face_db, threshold=config.COSINE_THRESHOLD)
    print(f"[main] 人脸库: 已录入 {face_db.person_count()} 人, "
          f"共 {face_db.total_samples()} 条样本 (路径: {config.FACE_DB_SQLITE})")

    # 3. 启动线程与界面
    app = QApplication(sys.argv)
    camera = CameraThread()
    worker = AnalyzeWorker(detector, embedder, face_db, matcher, camera)
    window = MainWindow(detector, embedder, face_db, matcher, camera, worker)

    camera.start()
    worker.start()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
