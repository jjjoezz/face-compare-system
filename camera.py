"""
摄像头采集模块
功能：以独立线程驱动外置USB摄像头(Windows下走DirectShow后端，打开更快)，
     持续采集视频帧；缓存最新帧供比对线程取用，并通过Qt信号把帧推送给UI显示。
"""

import sys
import threading

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

import config


class CameraThread(QThread):
    """摄像头采集线程：run() 中循环读帧，stop() 后安全退出"""

    frame_ready = Signal(np.ndarray)   # 每采集到一帧发射一次(RGB格式)
    camera_opened = Signal(int)        # 摄像头打开成功，携带实际设备索引
    camera_error = Signal(str)         # 摄像头打开失败，携带错误信息

    def __init__(self, camera_index=None, parent=None):
        """
        :param camera_index: 摄像头设备索引，默认取 config.CAMERA_INDEX
        """
        super().__init__(parent)
        self.camera_index = config.CAMERA_INDEX if camera_index is None else camera_index
        self._stopped = False
        self._lock = threading.Lock()
        self._latest_frame = None      # 最新一帧(RGB)，供比对线程随时取用

    def run(self):
        """线程主循环：打开摄像头 -> 循环读帧 -> 更新缓存并发送信号"""
        cap, real_index = self._open_camera()
        if cap is None:
            self.camera_error.emit(
                f"无法打开摄像头(已尝试索引 {self.camera_index} 和 0)，请检查USB连接")
            return
        self.camera_opened.emit(real_index)

        while not self._stopped:
            ret, frame = cap.read()
            if not ret:                # 偶发读取失败：短暂等待后重试
                self.msleep(30)
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)   # OpenCV默认BGR，统一转RGB
            with self._lock:
                self._latest_frame = rgb
            self.frame_ready.emit(rgb)

        cap.release()

    def _open_camera(self):
        """
        依次尝试配置索引与0号索引打开摄像头
        :return: (VideoCapture实例, 实际打开的索引)；全部失败时返回(None, -1)
        """
        for idx in [self.camera_index, 0]:
            if sys.platform == "win32":
                cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)  # DSHOW后端在Windows上启动快
            else:
                cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
                return cap, idx
            cap.release()
        return None, -1

    def get_latest_frame(self):
        """
        获取最新一帧的拷贝(拷贝是为了与采集线程解耦，避免绘制时数据被改写)
        :return: RGB ndarray；尚未采集到帧时返回 None
        """
        with self._lock:
            if self._latest_frame is None:
                return None
            return self._latest_frame.copy()

    def stop(self):
        """请求线程停止并等待退出(最多2秒)"""
        self._stopped = True
        self.wait(2000)
