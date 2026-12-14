"""
特征比对与判定模块
功能：计算待测特征向量与人脸库中全部特征的余弦相似度(并换算等价欧氏距离)，
     按预设阈值完成"比对通过/不通过"判定并给出最匹配人员姓名。
说明：全库相似度用矩阵乘法一次算完(向量化)，避免逐条 for 循环，缩短比对时间。
"""

import numpy as np

import config


class FaceMatcher:
    """基于余弦相似度的人脸比对器"""

    def __init__(self, face_db, threshold=config.COSINE_THRESHOLD):
        """
        :param face_db: FaceDatabase 实例(比对的数据源)
        :param threshold: 余弦相似度阈值，可在UI中实时调节
        """
        self.face_db = face_db
        self.threshold = threshold

    def match(self, embedding):
        """
        将待测特征与人脸库比对并判定身份
        :param embedding: 512维 L2 归一化特征向量
        :return: 判定结果字典，含:
                 matched    是否匹配通过(bool)
                 name       匹配到的姓名，未通过时为"未知人员"
                 similarity 库中最高余弦相似度，范围[0,1]
                 distance   等价欧氏距离，越小越相似
        """
        names, embeddings = self.face_db.data()
        if len(names) == 0:
            return {"matched": False, "name": "未知人员",
                    "similarity": 0.0, "distance": 2.0}

        similarities = embeddings @ embedding          # 向量化批量余弦相似度
        best_index = int(np.argmax(similarities))
        best_similarity = float(similarities[best_index])
        # 欧氏距离与余弦相似度的换算关系: d = sqrt(2 - 2*cos)
        best_distance = float(np.sqrt(max(0.0, 2.0 - 2.0 * best_similarity)))

        passed = best_similarity >= self.threshold
        return {
            "matched": passed,
            "name": names[best_index] if passed else "未知人员",
            "similarity": best_similarity,
            "distance": best_distance,
        }
