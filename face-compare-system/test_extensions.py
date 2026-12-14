"""新功能自测脚本：SQLite 人脸库 + 审计日志/抓拍。运行: venv python test_extensions.py"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from face_db import FaceDatabase
import worker as worker_mod

rng = np.random.default_rng(0)


def unit_vec(seed):
    v = rng.normal(size=512).astype(np.float32)
    return v / np.linalg.norm(v)


def test_sqlite_db(tmp):
    db_path = os.path.join(tmp, "face_db.db")
    db = FaceDatabase(db_path=db_path)
    assert db.is_empty() and db.person_count() == 0

    # 同名注册两次 = 追加两条样本
    db.add_sample("张三", unit_vec(1))
    db.add_sample("张三", unit_vec(2))
    db.add_sample("李四", unit_vec(3))
    assert db.person_count() == 2 and db.total_samples() == 3

    names, matrix = db.data()
    assert names == ["张三", "张三", "李四"] and matrix.shape == (3, 512)
    assert abs(np.linalg.norm(matrix, axis=1) - 1).max() < 1e-5   # 特征完整还原

    stats = dict((n, c) for n, c, _ in db.person_stats())
    assert stats == {"张三": 2, "李四": 1}

    samples = db.samples_of("张三")
    assert len(samples) == 2 and all(sid > 0 for sid, _ in samples)

    # 删除单条样本；张三剩 1 条
    ok = db.remove_sample(samples[0][0])
    assert ok and db.total_samples() == 2
    assert dict((n, c) for n, c, _ in db.person_stats()) == {"张三": 1, "李四": 1}

    # 删光张三剩余样本后，空人员被自动清理
    sid = db.samples_of("张三")[0][0]
    db.remove_sample(sid)
    assert db.names_list() == ["李四"] and db.total_samples() == 1

    # 删除人员
    assert db.remove_person("李四") and db.is_empty()
    assert not db.remove_person("不存在")

    # 重新打开验证持久化
    db2 = FaceDatabase(db_path=db_path)
    assert db2.is_empty()
    db.close()
    db2.close()
    print("[1] SQLite 人脸库: 增删/多样本/持久化 OK")


def test_npz_migration(tmp):
    # 构造旧版 npz 库(2人3样本)
    npz_path = os.path.join(tmp, "face_db.npz")
    embs = np.stack([unit_vec(i) for i in range(3)]).astype(np.float32)
    np.savez(npz_path, names=np.array(["甲", "乙", "甲"]), embeddings=embs)
    old_path = config.FACE_DB_PATH
    config.FACE_DB_PATH = npz_path
    try:
        db = FaceDatabase(db_path=os.path.join(tmp, "migrated.db"))
        assert db.person_count() == 2 and db.total_samples() == 3
        names, matrix = db.data()
        assert names == ["甲", "乙", "甲"] and matrix.shape == (3, 512)
        assert np.allclose(matrix, embs, atol=1e-6)               # 数据无损迁移
        db.close()
        print("[2] npz 旧库自动迁移 OK")
    finally:
        config.FACE_DB_PATH = old_path


def test_audit_log(tmp):
    # 绕过 Qt 初始化，只测日志与抓拍方法本身
    w = worker_mod.AnalyzeWorker.__new__(worker_mod.AnalyzeWorker)
    w._last_audit_key = None
    config.MATCH_LOG_PATH = os.path.join(tmp, "match_log.csv")
    config.CAPTURE_DIR = os.path.join(tmp, "captures")

    frame = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)   # RGB帧
    result_pass = {"num_faces": 1, "matched": True, "name": "张三",
                   "similarity": 0.8123, "distance": 0.6123,
                   "boxes": [(100, 80, 300, 320)]}
    result_unknown = {"num_faces": 1, "matched": False, "name": "",
                      "similarity": 0.2100, "distance": 1.2564,
                      "boxes": [(100, 80, 300, 320)]}

    w._audit_match(frame, result_pass)          # 变化 -> 记录 + 抓拍
    w._audit_match(frame, result_pass)          # 未变化 -> 跳过
    w._audit_match(frame, result_unknown)       # 变化 -> 记录 + 抓拍
    w._log_event("注册", "成功", "张三", faces="5个有效样本")

    with open(config.MATCH_LOG_PATH, encoding="utf-8-sig") as f:
        lines = f.read().strip().split("\n")
    assert lines[0].startswith("时间") and len(lines) == 4, lines
    assert "张三" in lines[1] and "0.8123" in lines[1] and ".jpg" in lines[1]
    assert "未知人员" in lines[2] and "0.2100" in lines[2]
    assert "注册" in lines[3] and "张三" in lines[3]
    caps = os.listdir(config.CAPTURE_DIR)
    assert len(caps) == 2, caps                                  # 两次变化两次抓拍
    assert caps[0].endswith(".jpg")

    # 关闭"仅变化记录"后每次都记
    config.LOG_ON_CHANGE_ONLY = False
    w._audit_match(frame, result_unknown)
    with open(config.MATCH_LOG_PATH, encoding="utf-8-sig") as f:
        assert len(f.read().strip().split("\n")) == 5
    config.LOG_ON_CHANGE_ONLY = True
    print("[3] CSV 审计日志 + 抓拍图 OK")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        test_sqlite_db(tmp)
        test_npz_migration(tmp)
        test_audit_log(tmp)
    print("全部通过 ✓")
