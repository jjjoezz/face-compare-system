"""
UI主窗口模块
功能：基于PySide6构建人机交互界面——实时显示摄像头画面与人脸框，
     展示比对结果(通过/不通过、姓名、相似度)，提供人员注册(动态扩容)、
     人脸库管理、相似度阈值调节等操作入口。
界面风格：浅灰底+白色圆角卡片分组，主操作彩色按钮，比对结果以状态色块呈现。
"""

import cv2
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QDoubleSpinBox, QFrame, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMainWindow, QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

import config

# 检测框配色(RGB)：匹配通过为绿色，未通过为橙红色
_COLOR_MATCHED = (60, 220, 60)
_COLOR_UNKNOWN = (255, 120, 40)

# ============ 全局界面主题(QSS) ============
_STATUS_BG_NEUTRAL = "#E8EDF4"
_STATUS_BG_MATCH = "#1F9D55"
_STATUS_BG_FAIL = "#D64545"
_STATUS_BG_NOFACE = "#B7791F"

_APP_QSS = """
* { font-family: 'Microsoft YaHei UI', 'Microsoft YaHei'; }

QMainWindow, QWidget#rootPanel { background: #F5F7FA; }

QGroupBox {
    background: white;
    border: 1px solid #E3E8EF;
    border-radius: 10px;
    margin-top: 16px;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 14px;
    padding: 0 6px;
    color: #33445C;
    font-size: 13px;
}

QPushButton {
    min-height: 32px;
    border: none;
    border-radius: 8px;
    padding: 0 14px;
    background: #E7ECF4;
    color: #1F2D3D;
    font-size: 13px;
    font-weight: 600;
}
QPushButton:hover { background: #D9E1EF; }
QPushButton:pressed { background: #C9D4E6; }
QPushButton:disabled { background: #EEF1F6; color: #9AA7B8; }

QPushButton#btnOpen    { background: #2E6FD8; color: white; }
QPushButton#btnOpen:hover    { background: #265FC0; }
QPushButton#btnOpen:pressed  { background: #1F51A6; }
QPushButton#btnOpen:disabled { background: #A9C2EA; }

QPushButton#btnClose   { background: #FBE9E7; color: #C0392B; }
QPushButton#btnClose:hover   { background: #F5D9D5; }
QPushButton#btnClose:pressed { background: #EEC8C2; }
QPushButton#btnClose:disabled { background: #F5F1EF; color: #D3B7B1; }

QPushButton#btnRegister { background: #1F9D55; color: white; }
QPushButton#btnRegister:hover   { background: #188A4A; }
QPushButton#btnRegister:pressed { background: #12703B; }
QPushButton#btnRegister:disabled { background: #B7DFC9; }

QPushButton#btnDelete   { background: #FBE9E7; color: #C0392B; }
QPushButton#btnDelete:hover   { background: #F5D9D5; }
QPushButton#btnDelete:pressed { background: #EEC8C2; }

QPushButton#btnAppend   { background: #EAF1FC; color: #2E6FD8; border: 1px solid #B9D0F0; }
QPushButton#btnAppend:hover   { background: #DCE8FA; }
QPushButton#btnAppend:pressed { background: #CBDCF6; }
QPushButton#btnAppend:disabled { background: #EEF1F6; color: #9AA7B8; border: 1px solid #E3E8EF; }

QPushButton#btnDelSample   { background: #F2F4F8; color: #55657A; border: 1px solid #DDE3EC; }
QPushButton#btnDelSample:hover   { background: #E7EBF2; }
QPushButton#btnDelSample:pressed { background: #DCE2EC; }

QLineEdit, QDoubleSpinBox {
    min-height: 30px;
    border: 1px solid #D7DEE8;
    border-radius: 8px;
    padding: 0 10px;
    background: #FBFCFE;
    color: #1F2D3D;
    font-size: 13px;
    selection-background-color: #2E6FD8;
}
QLineEdit:focus, QDoubleSpinBox:focus { border: 1px solid #2E6FD8; }
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {
    width: 20px; border: none; background: transparent;
}
QDoubleSpinBox::up-arrow {
    width: 0; height: 0; border-left: 4px solid transparent;
    border-right: 4px solid transparent; border-bottom: 5px solid #7C8AA0;
}
QDoubleSpinBox::down-arrow {
    width: 0; height: 0; border-left: 4px solid transparent;
    border-right: 4px solid transparent; border-top: 5px solid #7C8AA0;
}

QListWidget {
    border: 1px solid #D7DEE8;
    border-radius: 8px;
    background: #FBFCFE;
    font-size: 13px;
    outline: none;
}
QListWidget::item { padding: 6px 10px; border-radius: 6px; }
QListWidget::item:hover { background: #EDF2FA; }
QListWidget::item:selected { background: #DCE8FA; color: #1F4E9C; }

QStatusBar { background: white; color: #55657A; }

QScrollBar:vertical { background: transparent; width: 8px; margin: 2px; }
QScrollBar::handle:vertical { background: #C9D4E2; border-radius: 4px; min-height: 30px; }
QScrollBar::handle:vertical:hover { background: #B3C2D6; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
"""


class MainWindow(QMainWindow):
    """系统主窗口：左侧视频显示区 + 右侧控制面板"""

    def __init__(self, detector, embedder, face_db, matcher, camera, worker):
        """
        :param detector/embedder/face_db/matcher: 算法模块实例(由main.py装配)
        :param camera: 摄像头采集线程
        :param worker: 后台分析线程
        """
        super().__init__()
        self.detector = detector
        self.embedder = embedder
        self.face_db = face_db
        self.matcher = matcher
        self.camera = camera
        self.worker = worker
        self._last_result = None   # 最近一次比对结果缓存，供画面叠加人脸框

        self.setWindowTitle("基于外置摄像头的人脸比对系统")
        self.setMinimumSize(1060, 720)
        self.setStyleSheet(_APP_QSS)
        self._build_ui()
        self._connect_signals()
        self._refresh_person_list()

    # ---------- 界面构建 ----------

    def _build_ui(self):
        """搭建整体布局：左侧视频画面 + 右侧控制面板"""
        central = QWidget()
        central.setObjectName("rootPanel")
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(14, 14, 14, 14)
        root_layout.setSpacing(14)

        # 左侧：视频显示区
        self.video_label = QLabel("摄像头未开启\n请点击右侧\u201c打开摄像头\u201d")
        self.video_label.setObjectName("videoLabel")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setStyleSheet(
            "background-color:#0E1116; color:#7C8AA0; font-size:15px;"
            "border-radius:10px; border:1px solid #2A313B;")
        root_layout.addWidget(self.video_label, stretch=1)

        # 右侧：控制面板(固定宽度)
        panel = QWidget()
        panel.setFixedWidth(320)
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(0, 4, 0, 4)
        panel_layout.setSpacing(4)
        root_layout.addWidget(panel)

        # --- 摄像头控制 ---
        camera_group = QGroupBox("摄像头")
        cam_layout = QVBoxLayout(camera_group)
        cam_layout.setContentsMargins(12, 22, 12, 12)
        cam_layout.setSpacing(8)
        self.btn_open = QPushButton("打开摄像头")
        self.btn_open.setObjectName("btnOpen")
        self.btn_close = QPushButton("关闭摄像头")
        self.btn_close.setObjectName("btnClose")
        self.btn_close.setEnabled(False)
        cam_layout.addWidget(self.btn_open)
        cam_layout.addWidget(self.btn_close)
        panel_layout.addWidget(camera_group)

        # --- 实时比对结果(状态色块) ---
        result_group = QGroupBox("比对结果")
        result_layout = QVBoxLayout(result_group)
        result_layout.setContentsMargins(12, 22, 12, 12)
        result_layout.setSpacing(8)

        self.status_card = QFrame()
        self.status_card.setObjectName("statusCard")
        self.status_card.setMinimumHeight(64)
        self.status_card.setStyleSheet(
            "background-color:%s; border-radius:10px;" % _STATUS_BG_NEUTRAL)
        card_layout = QVBoxLayout(self.status_card)
        card_layout.setContentsMargins(10, 8, 10, 8)
        self.lbl_result = QLabel("待比对")
        self.lbl_result.setAlignment(Qt.AlignCenter)
        self.lbl_result.setStyleSheet(
            "font-size:19px; font-weight:700; color:#33445C; border:none;")
        card_layout.addWidget(self.lbl_result)
        result_layout.addWidget(self.status_card)

        self.lbl_similarity = QLabel("相似度: --")
        self.lbl_similarity.setAlignment(Qt.AlignCenter)
        self.lbl_similarity.setStyleSheet("color:#33445C; font-size:13px; border:none;")
        self.lbl_distance = QLabel("欧氏距离: --")
        self.lbl_distance.setAlignment(Qt.AlignCenter)
        self.lbl_distance.setStyleSheet("color:#55657A; font-size:12px; border:none;")
        result_layout.addWidget(self.lbl_similarity)
        result_layout.addWidget(self.lbl_distance)

        threshold_row = QHBoxLayout()
        lbl_th = QLabel("相似度阈值:")
        lbl_th.setStyleSheet("color:#33445C; font-size:13px; border:none;")
        threshold_row.addWidget(lbl_th)
        self.spin_threshold = QDoubleSpinBox()
        self.spin_threshold.setRange(0.30, 0.80)
        self.spin_threshold.setSingleStep(0.01)
        self.spin_threshold.setValue(config.COSINE_THRESHOLD)
        self.spin_threshold.setToolTip("余弦相似度判定阈值：调高更严格，调低更宽松")
        threshold_row.addWidget(self.spin_threshold)
        result_layout.addLayout(threshold_row)
        panel_layout.addWidget(result_group)

        # --- 人员注册(动态扩容入口) ---
        register_group = QGroupBox("人员注册 (扩容人脸库)")
        reg_layout = QVBoxLayout(register_group)
        reg_layout.setContentsMargins(12, 22, 12, 12)
        reg_layout.setSpacing(8)
        self.edit_name = QLineEdit()
        self.edit_name.setPlaceholderText("输入要注册的姓名")
        self.btn_register = QPushButton("注册该人员")
        self.btn_register.setObjectName("btnRegister")
        self.lbl_register_tip = QLabel("提示：注册时请正对摄像头，保持光线充足")
        self.lbl_register_tip.setWordWrap(True)
        self.lbl_register_tip.setStyleSheet(
            "color:#8A97A8; font-size:12px; border:none;")
        reg_layout.addWidget(self.edit_name)
        reg_layout.addWidget(self.btn_register)
        reg_layout.addWidget(self.lbl_register_tip)
        panel_layout.addWidget(register_group)

        # --- 人脸库管理(人员+样本两级) ---
        db_group = QGroupBox("人脸标准库")
        db_layout = QVBoxLayout(db_group)
        db_layout.setContentsMargins(12, 22, 12, 12)
        db_layout.setSpacing(8)
        self.list_persons = QListWidget()
        self.list_persons.setMinimumHeight(96)
        row_db_btns = QHBoxLayout()
        self.btn_append = QPushButton("补录样本")
        self.btn_append.setObjectName("btnAppend")
        self.btn_delete = QPushButton("删除人员")
        self.btn_delete.setObjectName("btnDelete")
        row_db_btns.addWidget(self.btn_append)
        row_db_btns.addWidget(self.btn_delete)
        self.lbl_samples_title = QLabel("该人员样本：")
        self.lbl_samples_title.setStyleSheet(
            "color:#33445C; font-size:12px; border:none;")
        self.list_samples = QListWidget()
        self.list_samples.setMinimumHeight(72)
        self.btn_del_sample = QPushButton("删除选中样本")
        self.btn_del_sample.setObjectName("btnDelSample")
        self.lbl_db_stat = QLabel("已录入 0 人")
        self.lbl_db_stat.setStyleSheet(
            "color:#55657A; font-size:12px; border:none;")
        db_layout.addWidget(self.list_persons)
        db_layout.addLayout(row_db_btns)
        db_layout.addWidget(self.lbl_samples_title)
        db_layout.addWidget(self.list_samples)
        db_layout.addWidget(self.btn_del_sample)
        db_layout.addWidget(self.lbl_db_stat)
        panel_layout.addWidget(db_group)

        panel_layout.addStretch(1)

    def _connect_signals(self):
        """连接摄像头/工作线程信号与各按钮事件"""
        self.camera.frame_ready.connect(self._on_frame)
        self.camera.camera_opened.connect(self._on_camera_opened)
        self.camera.camera_error.connect(self._on_camera_error)
        self.worker.result_ready.connect(self._on_result)
        self.worker.register_progress.connect(self._on_register_progress)
        self.worker.register_done.connect(self._on_register_done)
        self.worker.db_changed.connect(self._refresh_person_list)

        self.btn_open.clicked.connect(self._on_open_camera)
        self.btn_close.clicked.connect(self._on_close_camera)
        self.btn_register.clicked.connect(self._on_register)
        self.btn_delete.clicked.connect(self._on_delete_person)
        self.btn_append.clicked.connect(self._on_append_sample)
        self.btn_del_sample.clicked.connect(self._on_delete_sample)
        self.list_persons.itemSelectionChanged.connect(self._refresh_sample_list)
        self.spin_threshold.valueChanged.connect(self._on_threshold_changed)

    # ---------- 摄像头相关槽函数 ----------

    def _on_open_camera(self):
        """启动摄像头采集线程"""
        if not self.camera.isRunning():
            self.camera.start()   # 按钮状态等 camera_opened/error 信号到达后再更新

    def _on_close_camera(self):
        """停止采集并复位画面"""
        self.camera.stop()
        self.btn_open.setEnabled(True)
        self.btn_close.setEnabled(False)
        self._last_result = None
        self.video_label.setPixmap(QPixmap())   # 清空画面
        self.video_label.setText("摄像头已关闭")
        self._set_status("摄像头已关闭", _STATUS_BG_NEUTRAL, "#33445C")

    def _on_camera_opened(self, index):
        """摄像头打开成功：更新按钮可用性并在状态栏提示"""
        self.btn_open.setEnabled(False)
        self.btn_close.setEnabled(True)
        self.statusBar().showMessage(
            f"摄像头已打开(索引 {index}) | 运行设备: {self.detector.device.upper()}", 10000)

    def _on_camera_error(self, message):
        """摄像头打开失败：恢复按钮并弹窗提示"""
        self.btn_open.setEnabled(True)
        self.btn_close.setEnabled(False)
        QMessageBox.warning(self, "摄像头错误", message)

    def _on_frame(self, frame):
        """每收到一帧：叠加人脸框后刷新到画面"""
        display = frame.copy()           # 在副本上绘制，避免改写采集缓存
        self._draw_overlays(display)
        height, width, channels = display.shape
        image = QImage(display.data, width, height, channels * width, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(image)
        self.video_label.setPixmap(pixmap.scaled(
            self.video_label.size(), Qt.KeepAspectRatio, Qt.FastTransformation))

    def _draw_overlays(self, display):
        """在显示帧上绘制检测框与相似度标注(姓名由右侧结果面板展示，框上仅标数值)"""
        result = self._last_result
        if not result:
            return
        color = _COLOR_MATCHED if result.get("matched") else _COLOR_UNKNOWN
        for i, (x1, y1, x2, y2) in enumerate(result.get("boxes", [])):
            cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
            if i == 0:
                text = f"{result['similarity'] * 100:.1f}%" if result.get("matched") else "UNKNOWN"
                cv2.rectangle(display, (x1, y1 - 24), (x1 + 78, y1), color, -1)
                cv2.putText(display, text, (x1 + 3, y1 - 7),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # ---------- 比对结果相关槽函数 ----------

    def _set_status(self, text, bg, fg):
        """更新比对结果状态色块"""
        self.status_card.setStyleSheet(
            "background-color:%s; border-radius:10px;" % bg)
        self.lbl_result.setText(text)
        self.lbl_result.setStyleSheet(
            "font-size:19px; font-weight:700; color:%s; border:none;" % fg)

    def _on_result(self, result):
        """缓存最近比对结果并刷新结果面板"""
        self._last_result = result
        if result["num_faces"] == 0:
            self._set_status("未检测到人脸", _STATUS_BG_NOFACE, "white")
            self.lbl_similarity.setText("相似度: --")
            self.lbl_distance.setText("欧氏距离: --")
        elif result["matched"]:
            self._set_status(f"通过：{result['name']}", _STATUS_BG_MATCH, "white")
            self.lbl_similarity.setText(f"相似度: {result['similarity'] * 100:.2f}%")
            self.lbl_distance.setText(f"欧氏距离: {result['distance']:.3f}")
        else:
            self._set_status("不通过：未知人员", _STATUS_BG_FAIL, "white")
            self.lbl_similarity.setText(f"最高相似度: {result['similarity'] * 100:.2f}%")
            self.lbl_distance.setText(f"欧氏距离: {result['distance']:.3f}")

    # ---------- 注册 / 人脸库管理槽函数 ----------

    def _on_register(self):
        """校验输入后向工作线程投递注册命令"""
        name = self.edit_name.text().strip()
        if not name:
            QMessageBox.warning(self, "输入为空", "请先输入要注册的姓名")
            return
        if self.camera.get_latest_frame() is None:
            QMessageBox.warning(self, "摄像头未就绪", "请先打开摄像头再注册人员")
            return
        self.btn_register.setEnabled(False)
        self.lbl_register_tip.setText("注册中，请保持正对摄像头...")
        self.worker.request_register(name)

    def _on_register_progress(self, step, total):
        """刷新注册采样进度"""
        self.lbl_register_tip.setText(f"注册中，采集样本 {step}/{total} ...")

    def _on_register_done(self, message):
        """注册/补录结束：恢复按钮并展示结果"""
        self.btn_register.setEnabled(True)
        self.btn_append.setEnabled(True)
        self.lbl_register_tip.setText(message)
        if "成功" in message:
            self.edit_name.clear()
            QMessageBox.information(self, "注册完成", message)

    def _on_delete_person(self):
        """删除选中的人员(经工作线程执行，避免并发修改人脸库)"""
        item = self.list_persons.currentItem()
        if item is None:
            QMessageBox.information(self, "未选择", "请先在列表中选中要删除的人员")
            return
        name = item.data(Qt.UserRole)
        answer = QMessageBox.question(
            self, "确认删除", f"确定要删除人员\u201c{name}\u201d的全部人脸样本吗?")
        if answer == QMessageBox.Yes:
            self.worker.request_remove(name)

    def _on_append_sample(self):
        """为选中人员补录样本(复用注册流程，同名注册=追加样本)"""
        item = self.list_persons.currentItem()
        if item is None:
            QMessageBox.information(self, "未选择", "请先在人员列表中选中要补录的人员")
            return
        if self.camera.get_latest_frame() is None:
            QMessageBox.warning(self, "摄像头未就绪", "请先打开摄像头再补录样本")
            return
        name = item.data(Qt.UserRole)
        self.btn_register.setEnabled(False)
        self.btn_append.setEnabled(False)
        self.lbl_register_tip.setText(f"补录中，请 {name} 保持正对摄像头...")
        self.worker.request_register(name)

    def _on_delete_sample(self):
        """删除选中的单条特征样本(经工作线程执行)"""
        item = self.list_samples.currentItem()
        if item is None:
            QMessageBox.information(self, "未选择", "请先在样本列表中选中要删除的样本")
            return
        sample_id = item.data(Qt.UserRole)
        answer = QMessageBox.question(
            self, "确认删除", f"确定要删除样本 #{sample_id} 吗?")
        if answer == QMessageBox.Yes:
            self.worker.request_remove_sample(sample_id)

    def _refresh_person_list(self):
        """按当前人脸库刷新人员列表(带样本数)与统计，并联动样本列表"""
        selected = None
        item = self.list_persons.currentItem()
        if item is not None:
            selected = item.data(Qt.UserRole)
        self.list_persons.blockSignals(True)   # 重建期间不触发样本列表联动
        self.list_persons.clear()
        for name, count, _last_time in self.face_db.person_stats():
            row = QListWidgetItem(f"{name}  ({count}个样本)")
            row.setData(Qt.UserRole, name)
            self.list_persons.addItem(row)
            if name == selected:
                self.list_persons.setCurrentItem(row)
        self.list_persons.blockSignals(False)
        self.lbl_db_stat.setText(
            f"已录入 {self.face_db.person_count()} 人 / 共 {self.face_db.total_samples()} 条样本")
        self._refresh_sample_list()

    def _refresh_sample_list(self):
        """刷新选中人员的样本列表(样本编号+采集时间)"""
        self.list_samples.clear()
        item = self.list_persons.currentItem()
        if item is None:
            self.lbl_samples_title.setText("该人员样本：")
            return
        name = item.data(Qt.UserRole)
        samples = self.face_db.samples_of(name)
        self.lbl_samples_title.setText(f"该人员样本（{name}，共 {len(samples)} 条）：")
        for sample_id, created_at in samples:
            row = QListWidgetItem(f"样本 #{sample_id}   {created_at}")
            row.setData(Qt.UserRole, sample_id)
            self.list_samples.addItem(row)

    def _on_threshold_changed(self, value):
        """UI阈值变动 -> 实时作用于比对器，便于验收时演示阈值对判定的影响"""
        self.matcher.threshold = float(value)

    # ---------- 关闭处理 ----------

    def closeEvent(self, event):
        """窗口关闭时先停后台线程，再停摄像头，保证干净退出"""
        self.worker.stop()
        self.camera.stop()
        event.accept()
