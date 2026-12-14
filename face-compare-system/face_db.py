"""
人脸库管理模块(SQLite版)
功能：以轻量数据库 SQLite 维护"人员-512维特征样本"数据库，支持动态扩容
     (注册/补录/删除人员)、单人多样本管理与磁盘持久化，是比对模块的数据基准源。
存储结构：data/face_db.db
     persons 表  id/name/created_at          人员(姓名唯一)
     samples 表  id/person_id/embedding/created_at   每行一条 L2 归一化特征样本(BLOB)
兼容性：首次运行时若存在旧版 npz 人脸库，自动一次性迁移入 SQLite；
     对外接口与旧版保持兼容(data/names_list/add_person/remove_person 等)。
线程说明：界面线程与后台线程均会访问本类，内部以锁保证串行化。
"""

import os
import sqlite3
import threading
from datetime import datetime

import numpy as np

import config


class FaceDatabase:
    """人脸特征库：SQLite 持久化，支持一人多条样本，写入即时落盘"""

    def __init__(self, db_path=None):
        """
        初始化数据库(必要时建表)，并自动迁移旧版 npz 人脸库
        :param db_path: 数据库文件路径，默认 config.FACE_DB_SQLITE
        """
        self.db_path = db_path or config.FACE_DB_SQLITE
        self._lock = threading.RLock()
        self._cache_names = []      # data() 的缓存：每行样本对应的姓名
        self._cache_matrix = np.zeros((0, config.EMBED_DIM), np.float32)
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._create_tables()
        self._migrate_npz()
        self._rebuild_cache()

    # ---------- 内部工具 ----------

    def _create_tables(self):
        with self._lock:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS persons("
                "  id INTEGER PRIMARY KEY AUTOINCREMENT,"
                "  name TEXT UNIQUE NOT NULL,"
                "  created_at TEXT NOT NULL)")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS samples("
                "  id INTEGER PRIMARY KEY AUTOINCREMENT,"
                "  person_id INTEGER NOT NULL REFERENCES persons(id) ON DELETE CASCADE,"
                "  embedding BLOB NOT NULL,"
                "  created_at TEXT NOT NULL)")
            self._conn.commit()

    def _migrate_npz(self):
        """旧版 npz 人脸库存在且数据库为空时，一次性迁移全部样本"""
        if not os.path.exists(config.FACE_DB_PATH):
            return
        with self._lock:
            if self._conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0] > 0:
                return   # 已有数据，npz 不再迁移(也不会删除，留作备份)
            data = np.load(config.FACE_DB_PATH)
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            for name, emb in zip(data["names"].tolist(),
                                 np.asarray(data["embeddings"], dtype=np.float32)):
                name = str(name)
                self._conn.execute(
                    "INSERT OR IGNORE INTO persons(name, created_at) VALUES(?,?)",
                    (name, now))
                pid = self._conn.execute(
                    "SELECT id FROM persons WHERE name=?", (name,)).fetchone()[0]
                self._conn.execute(
                    "INSERT INTO samples(person_id, embedding, created_at) VALUES(?,?,?)",
                    (pid, emb.astype(np.float32).tobytes(), now))
            self._conn.commit()

    def _rebuild_cache(self):
        """重建 data() 用的内存缓存(库规模很小，重建开销可忽略)"""
        with self._lock:
            rows = self._conn.execute(
                "SELECT p.name, s.embedding FROM samples s "
                "JOIN persons p ON p.id = s.person_id").fetchall()
            self._cache_names = [r[0] for r in rows]
            if rows:
                self._cache_matrix = np.frombuffer(
                    b"".join(r[1] for r in rows), dtype=np.float32).reshape(
                        len(rows), config.EMBED_DIM).copy()
            else:
                self._cache_matrix = np.zeros((0, config.EMBED_DIM), np.float32)

    def _person_id(self, name, create=True):
        row = self._conn.execute(
            "SELECT id FROM persons WHERE name=?", (name,)).fetchone()
        if row:
            return row[0]
        if not create:
            return None
        cur = self._conn.execute(
            "INSERT INTO persons(name, created_at) VALUES(?,?)",
            (name, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
        return cur.lastrowid

    # ---------- 动态扩容接口 ----------

    def add_sample(self, name, embedding):
        """
        为人员追加一条特征样本(人员不存在时自动创建)
        :param name: 人员姓名(唯一标识)
        :param embedding: 512维 L2 归一化特征向量
        """
        with self._lock:
            pid = self._person_id(name)
            emb = np.asarray(embedding, dtype=np.float32).reshape(-1)
            self._conn.execute(
                "INSERT INTO samples(person_id, embedding, created_at) VALUES(?,?,?)",
                (pid, emb.tobytes(), datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
            self._conn.commit()
            self._rebuild_cache()

    def add_person(self, name, embedding):
        """兼容旧接口：等价于 add_sample(注册同名视为补录样本而非覆盖)"""
        self.add_sample(name, embedding)

    def remove_person(self, name):
        """
        删除一个人员及其全部样本
        :param name: 人员姓名
        :return: 是否发生了删除
        """
        with self._lock:
            pid = self._person_id(name, create=False)
            if pid is None:
                return False
            self._conn.execute("DELETE FROM persons WHERE id=?", (pid,))
            self._conn.commit()
            self._rebuild_cache()
            return True

    def remove_sample(self, sample_id):
        """
        删除单条样本(人员样本全删时连带删除该人员)
        :param sample_id: samples 表主键
        :return: 是否发生了删除
        """
        with self._lock:
            cur = self._conn.execute("DELETE FROM samples WHERE id=?", (sample_id,))
            self._conn.commit()
            removed = cur.rowcount > 0
            if removed:
                self._conn.execute(          # 清理已无样本的空人员
                    "DELETE FROM persons WHERE id NOT IN "
                    "(SELECT DISTINCT person_id FROM samples)")
                self._conn.commit()
                self._rebuild_cache()
            return removed

    # ---------- 查询接口 ----------

    def data(self):
        """返回(每行样本对应的姓名列表, N×512特征矩阵)，供比对模块向量化计算"""
        return list(self._cache_names), self._cache_matrix

    def names_list(self):
        """返回去重排序后的人员姓名列表"""
        with self._lock:
            rows = self._conn.execute(
                "SELECT name FROM persons ORDER BY name").fetchall()
            return [r[0] for r in rows]

    def person_stats(self):
        """返回[(姓名, 样本数, 最近样本时间)]，供界面人员列表展示"""
        with self._lock:
            rows = self._conn.execute(
                "SELECT p.name, COUNT(s.id), MAX(s.created_at) FROM persons p "
                "LEFT JOIN samples s ON s.person_id = p.id "
                "GROUP BY p.name ORDER BY p.name").fetchall()
            return [(r[0], int(r[1]), r[2] or "-") for r in rows]

    def samples_of(self, name):
        """返回指定人员的样本列表[(sample_id, created_at)]"""
        with self._lock:
            pid = self._person_id(name, create=False)
            if pid is None:
                return []
            rows = self._conn.execute(
                "SELECT id, created_at FROM samples WHERE person_id=? "
                "ORDER BY id", (pid,)).fetchall()
            return [(int(r[0]), r[1]) for r in rows]

    def person_count(self):
        """返回已录入的不同人员数量(任务书要求不少于3人)"""
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM persons").fetchone()[0])

    def total_samples(self):
        """返回库内特征样本总条数"""
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0])

    def is_empty(self):
        """库是否为空"""
        return self.total_samples() == 0

    # ---------- 持久化兼容 ----------

    def load(self):
        """SQLite 写入即落盘，此接口保留以兼容旧调用(重建缓存)"""
        with self._lock:
            self._rebuild_cache()

    def save(self):
        """SQLite 写入即落盘，此接口保留以兼容旧调用"""
        with self._lock:
            self._conn.commit()

    def close(self):
        """关闭数据库连接(进程退出前可显式调用；不调用也可，随进程释放)"""
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass
