"""
分析工作线程模块
功能：在独立线程中串行执行"检测->对齐->特征提取->匹配"全流程，避免深度模型
     计算阻塞UI；同时以命令队列方式处理注册/删除等数据库写操作，保证人脸库线程安全。
     比对/注册/删除事件按需追加写入CSV审计日志并保存抓拍图，支持事后回溯。
"""

import os
import queue
import re
import time
from datetime import datetime

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

import config

_CSV_HEADER = ["时间", "事件", "结果", "姓名", "相似度", "欧氏距离", "人脸数", "抓拍文件"]


class AnalyzeWorker(QThread):
    """后台分析线程：按固定周期自动比对 + 响应UI下发的注册/删除命令"""

    result_ready = Signal(dict)           # 单次自动比对结果
    register_progress = Signal(int, int)  # 注册采样进度(当前步, 总步数)
    register_done = Signal(str)           # 注册结束消息(成功或失败原因)
    db_changed = Signal()                 # 人脸库发生变化(增删后)，通知UI刷新列表

    def __init__(self, detector, embedder, face_db, matcher, camera, parent=None):
        """
        :param detector: FaceDetector 实例
        :param embedder: FaceEmbedder 实例
        :param face_db: FaceDatabase 实例
        :param matcher: FaceMatcher 实例
        :param camera: CameraThread 实例(用于取最新帧)
        """
        super().__init__(parent)
        self.detector = detector
        self.embedder = embedder
        self.face_db = face_db
        self.matcher = matcher
        self.camera = camera
        self._commands = queue.Queue()   # UI线程投递，本线程消费
        self._stopped = False
        self._last_audit_key = None      # 上一次记录的比对状态，用于变化触发记录

    # ---------- UI线程调用接口(仅入队，不直接改数据) ----------

    def request_register(self, name):
        """请求注册指定姓名的人员"""
        self._commands.put(("register", name))

    def request_remove(self, name):
        """请求删除指定姓名的人员"""
        self._commands.put(("remove", name))

    def request_remove_sample(self, sample_id):
        """请求删除单条特征样本(样本管理界面使用)"""
        self._commands.put(("remove_sample", sample_id))

    def stop(self):
        """请求线程停止并等待退出(注册流程最长约3秒，留足等待时间)"""
        self._stopped = True
        self.wait(8000)

    # ---------- 线程主逻辑 ----------

    def run(self):
        """主循环：处理命令队列 + 按固定周期执行自动比对"""
        last_match_time = 0.0
        while not self._stopped:
            self._handle_commands()

            now = time.monotonic()
            if now - last_match_time >= config.MATCH_INTERVAL:
                frame = self.camera.get_latest_frame()
                if frame is not None:
                    self._match_once(frame)
                    last_match_time = now
            self.msleep(30)

    def _handle_commands(self):
        """取出并执行当前所有待处理命令"""
        while True:
            try:
                kind, payload = self._commands.get_nowait()
            except queue.Empty:
                return
            if kind == "register":
                self._do_register(payload)
            elif kind == "remove":
                if self.face_db.remove_person(payload):
                    self.face_db.save()
                    self._log_event("删除人员", "成功", payload)
                else:
                    self._log_event("删除人员", "失败(不存在)", payload)
                self.db_changed.emit()
            elif kind == "remove_sample":
                if self.face_db.remove_sample(payload):
                    self.face_db.save()
                    self._log_event("删除样本", "成功", f"样本#{payload}")
                self.db_changed.emit()

    def _match_once(self, frame):
        """对单帧执行完整比对流程并发送结果信号"""
        try:
            faces = self.detector.detect_and_align(frame)
            # 按人脸面积从大到小排序，只对最大的人脸做身份判定
            faces.sort(key=lambda f: (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]),
                       reverse=True)
            result = {
                "num_faces": len(faces),
                "boxes": [f["box"] for f in faces],
                "matched": False,
                "name": "",
                "similarity": 0.0,
                "distance": 2.0,
            }
            if faces:
                embedding = self.embedder.extract(faces[0]["face"])
                result.update(self.matcher.match(embedding))
            self.result_ready.emit(result)
            if config.ENABLE_MATCH_LOG:
                self._audit_match(frame, result)
        except Exception as exc:   # 捕获偶发异常，防止拖垮整个线程
            print(f"[worker] 单帧比对异常: {exc}")

    # ---------- 审计日志与抓拍 ----------

    def _audit_match(self, frame, result):
        """比对事件审计：结果变化时写CSV一行并保存叠加人脸框的抓拍图"""
        key = (result["num_faces"] > 0, result["matched"], result["name"])
        if config.LOG_ON_CHANGE_ONLY and key == self._last_audit_key:
            return
        self._last_audit_key = key
        if result["num_faces"] == 0:
            outcome, name, sim, dist = "未检测到人脸", "-", "-", "-"
        elif result["matched"]:
            outcome, name = "通过", result["name"]
            sim, dist = f"{result['similarity']:.4f}", f"{result['distance']:.4f}"
        else:
            outcome, name = "不通过(未知人员)", "-"
            sim, dist = f"{result['similarity']:.4f}", f"{result['distance']:.4f}"
        capture = self._save_capture(frame, result, name if result["matched"] else "未知人员")
        self._append_csv(["比对", outcome, name, sim, dist,
                          str(result["num_faces"]), capture])

    def _save_capture(self, frame, result, name):
        """保存叠加人脸框的抓拍图到 captures 目录，返回文件名(失败返回空串)"""
        try:
            os.makedirs(config.CAPTURE_DIR, exist_ok=True)
            ts = datetime.now()
            safe = re.sub(r'[\\/:*?"<>|]', "_", name) or "未知"
            filename = f"{ts:%Y%m%d_%H%M%S}_{safe}.jpg"
            display = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)   # worker内帧为RGB
            color = (60, 220, 60) if result.get("matched") else (50, 120, 255)
            for x1, y1, x2, y2 in result.get("boxes", []):
                cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
            ok, buf = cv2.imencode(".jpg", display)   # imencode+tofile 兼容中文路径
            if ok:
                buf.tofile(os.path.join(config.CAPTURE_DIR, filename))
                return filename
        except Exception as exc:
            print(f"[worker] 抓拍保存失败: {exc}")
        return ""

    def _log_event(self, event, outcome, name, sim="-", dist="-", faces="-", capture=""):
        """注册/删除等管理事件写CSV一行"""
        self._append_csv([event, outcome, name, sim, dist, faces, capture])

    def _append_csv(self, fields):
        """向CSV审计日志追加一行(UTF-8带BOM，Excel可直接打开；不存在时写表头)"""
        try:
            os.makedirs(os.path.dirname(config.MATCH_LOG_PATH), exist_ok=True)
            need_header = not os.path.exists(config.MATCH_LOG_PATH)
            with open(config.MATCH_LOG_PATH, "a", newline="", encoding="utf-8-sig") as f:
                if need_header:
                    f.write(",".join(_CSV_HEADER) + "\n")
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                cells = [str(c).replace(",", " ") for c in fields]   # 防逗号破坏列结构
                f.write(f"{ts}," + ",".join(cells) + "\n")
        except Exception as exc:
            print(f"[worker] 审计日志写入失败: {exc}")

    def _do_register(self, name):
        """注册流程：采集多帧样本 -> 提特征取均值 -> 入库并持久化"""
        samples = []
        for step in range(1, config.REGISTER_SAMPLES + 1):
            self.register_progress.emit(step, config.REGISTER_SAMPLES)
            frame = self.camera.get_latest_frame()
            if frame is not None:
                faces = self.detector.detect_and_align(frame)
                if faces:
                    # 每帧取最大的人脸作为样本
                    main = max(faces, key=lambda f: (f["box"][2] - f["box"][0])
                               * (f["box"][3] - f["box"][1]))
                    samples.append(self.embedder.extract(main["face"]))
            time.sleep(config.REGISTER_INTERVAL)

        if len(samples) >= config.REGISTER_MIN_SAMPLES:
            mean_embedding = np.mean(samples, axis=0)
            mean_embedding = mean_embedding / np.linalg.norm(mean_embedding)  # 均值后重新归一化
            self.face_db.add_sample(name, mean_embedding)   # 同名注册=追加新样本
            self.face_db.save()
            if config.ENABLE_MATCH_LOG:
                self._log_event("注册", "成功", name,
                                faces=f"{len(samples)}个有效样本")
            self.register_done.emit(
                f"注册成功：{name}(有效样本{len(samples)}个，该人员累计"
                f"{len(self.face_db.samples_of(name))}条，库内共{self.face_db.person_count()}人)")
        else:
            if config.ENABLE_MATCH_LOG:
                self._log_event("注册", "失败(有效样本不足)", name,
                                faces=f"{len(samples)}个")
            self.register_done.emit(
                f"注册失败：{name}(有效样本仅{len(samples)}个)，请正对摄像头并保证光线充足后重试")
        self.db_changed.emit()
