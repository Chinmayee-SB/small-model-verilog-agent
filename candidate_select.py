from pathlib import Path

import json
import numpy as np
import os
from openai import OpenAI
from utils import askLLM, extract_code
import re

class RTLDatabase:
    def __init__(self):
        # 三个主要数据结构
        self.embeddings = None  # np.ndarray, shape = (N, D)
        self.descriptions = []  # 每条记录的描述文本
        self.verilog = []       # 每条记录的 RTL code
        # 额外保存 id，便于返回“RTL code id”
        self.ids = []

    def load_json(self, json_path: str):
        """
        从 rtl_vector_database.json 加载向量库，
        填充 self.embeddings / self.descriptions / self.verilog / self.ids。
        """
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        records = data.get("records", [])

        self.embeddings = []
        self.descriptions = []
        self.verilog = []
        self.ids = []

        for rec in records:
            self.ids.append(rec.get("id", ""))
            self.descriptions.append(rec.get("description_text", ""))
            self.verilog.append(rec.get("verilog_code", ""))
            self.embeddings.append(rec.get("embedding", []))

        if self.embeddings:
            self.embeddings = np.array(self.embeddings, dtype=float)
        else:
            self.embeddings = np.empty((0, 0), dtype=float)

    def cosine_similarity(self, a, b):
        a_norm = a / (np.linalg.norm(a) + 1e-10)
        b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-10)
        return np.dot(b_norm, a_norm)

    def query(self, q_embedding, top_k=1):
        """
        输入查询向量 q_embedding，返回相似度最高的 top_k 个 RTL code。
        返回字符串 results，其格式为：
        RTL code id + RTL code + \"\\n\\n\" 的连接。
        """
        if self.embeddings is None or self.embeddings.size == 0:
            return ""

        q_embedding = np.array(q_embedding) # 3072
        sims = self.cosine_similarity(q_embedding, self.embeddings) #1，384
        top_idx = np.argsort(-sims)[:top_k]

        res = []
        for idx in top_idx:
            code_id = self.ids[idx] if idx < len(self.ids) else str(idx)
            rtl_code = self.verilog[idx] if idx < len(self.verilog) else ""
            res.append({"code_id": code_id, "rtl_code":rtl_code})

        return res


def embedding(myText):
    client = OpenAI(
        api_key=os.environ["OPENAI_API_KEY"]
    )
    response = client.embeddings.create(input=myText, model="text-embedding-3-large")

    # print(response.data[0].embedding)
    return response.data[0].embedding


def getCandidates(query_text, spec, queryID,mymodel):
    database = RTLDatabase()
    database.load_json("rtl_vector_database.json")
    second_query = f"""
Verilog design task:
{query_text}
Verilog description: 
{spec}
Please write a prompt to search for this verilog design in a RAG system and only output the verilog description prompt text directly without any additional explanation.
Sample output: 
This module implements a 4-bit counter that increments on each positive clock edge and resets to zero when it reaches a count of 9 or receives an external reset signal.
"""
    answer = askLLM(second_query, mymodel)
    from rtl_harness.core.embeddings import VectorStore

    index_path = Path(os.environ.get("RTL_DESIGN_INDEX", "data/indexes/rtl_designs"))
    if VectorStore.exists(index_path):
        # Local index built by scripts/build_rtl_index.py with the configured
        # embedding model (no OpenAI call).
        hits = VectorStore.load(index_path).query(answer, top_k=1)
        if not hits:
            return "", ""
        record = hits[0][1]
        return record["id"], record["verilog_code"]
    query_embedding = embedding(answer)
    results = database.query(query_embedding)
    totalcandidate, totalcode = results[0]["code_id"],results[0]["rtl_code"]

#     mynewcandidate = ""
#     mynewcandidate += str(results)
#     # TODO：prompt可以继续精进
#     third_query = f"""
# I have the verilog design description as follows:
# {spec}
# I also have some candidate verilog codes that may meet the verilog design description as follows:
# {mynewcandidate}
# Please help me to select the best candidate verilog code that meets the verilog design description.
# First compare each candidate with the verilog design description and eliminate those that do not match the verilog design and finally output the candidate's verilog code id directly sorted based on the possibility that they meet the verilog design description.
# Example:
# ```python
# mycandidate = ['_4BitCounter_1','abs_1'] # '_4BitCounter_1' is the best candidate, 'abs_1' is the second best candidate, etc. Give the best 5 candidates.
# ```
# Please do not modify the variable name "mycandidate" and put it in a python code block.
# """
#     print("Third query:")
#     print(third_query)
#     answer = askLLM(third_query, mymodel)
#     print("Final candidate selection result:")
#     print(answer)
#
#     candidates = extract_code(answer)
#     totalcandidate = candidates[0] # 目前就是candidate design name，应该改为对应的RTL_code


    # for item in results:
    #     if item["code_id"] == totalcandidate:
    #         totalcode = item["rtl_code"]
    return totalcandidate, totalcode
