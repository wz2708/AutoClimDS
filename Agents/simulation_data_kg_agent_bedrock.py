#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SimulationDataKGAgent - Unified Knowledge Graph Agent for Simulation Datasets

This agent handles simulation/virtual climate datasets:
- CMIP6: Climate model simulations (multi-model ensemble)
- ERA5: Reanalysis data (observation-model fusion)

Architecture:
- AWS Bedrock for LLM (Claude Sonnet)
- LangChain for agent framework
- Unified storage for all simulation datasets
- Smart routing to CMIP6Connector or ERA5Connector
- Vector search support for semantic queries
"""

import json
import os
import sys
import traceback
import requests
import boto3
import sqlite3
from typing import Dict, List, Any, Optional, Union, Tuple
from datetime import datetime
import logging
from pathlib import Path

# LangChain imports
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import BaseTool
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import PromptTemplate
from langchain.llms.base import LLM
from langchain.callbacks.manager import CallbackManagerForLLMRun
from langchain_core.callbacks import CallbackManagerForToolRun

# Sentence transformers for embeddings
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from dotenv import load_dotenv

# Load .env if present
load_dotenv()

# --- Configuration Constants ---
BEDROCK_REGION = os.getenv("BEDROCK_REGION", "us-east-2")
BEDROCK_MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "us.anthropic.claude-sonnet-4-20250514-v1:0")
EMBEDDING_MODEL_NAME = 'all-MiniLM-L6-v2'

# Paths
BASE_DIR = Path(__file__).parent.parent
CMIP6_META_DIR = BASE_DIR / "CMIP6Data" / "CMIP6Meta"
ERA5_META_DIR = BASE_DIR / "ERA5Data" / "ERA5Meta"

# CMIP6 DRS Fields
DRS_FIELDS = [
    "mip_era",        # usually "CMIP6"
    "activity_id",
    "institution_id",
    "source_id",
    "experiment_id",
    "variant_label",  # (= member_id)
    "table_id",
    "variable_id",
    "grid_label",
    "version",
]

# --- AWS Bedrock LLM (Same as original) ---
class BedrockClaudeLLM(LLM):
    """LangChain wrapper for AWS Bedrock using the Claude Sonnet model"""
    bedrock: Any = None
    model_id: str = BEDROCK_MODEL_ID

    def __init__(self):
        super().__init__()
        try:
            self.bedrock = boto3.client("bedrock-runtime", region_name=BEDROCK_REGION)
            print("✅ Bedrock Claude LLM initialized successfully")
        except Exception as e:
            print(f"⚠️ Bedrock client failed to initialize: {e}. LLM calls will use a fallback.")
            self.bedrock = None

    @property
    def _llm_type(self) -> str:
        return "bedrock_claude_sonnet"

    def _call(self, prompt: str, stop: Optional[List[str]] = None, 
              run_manager: Optional[CallbackManagerForLLMRun] = None, **kwargs) -> str:
        if not self.bedrock:
            return f"DUMMY LLM RESPONSE: Bedrock is not configured. The prompt was: {prompt}"
        
        stop_sequences = stop or ["\nObservation:"]

        try:
            body = json.dumps({
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 4096,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "top_p": 0.9,
                "stop_sequences": stop_sequences
            })
            response = self.bedrock.invoke_model(modelId=self.model_id, body=body)
            response_body = json.loads(response["body"].read())
            return response_body["content"][0]["text"].strip()
        except Exception as e:
            raise e

# --- CMIP6 Connector (Phase 1) ---
class CMIP6Connector:
    """CMIP6数据连接器 - 处理CMIP6元数据和ESGF查询"""
    
    def __init__(self):
        self.meta_dir = CMIP6_META_DIR
        self.esgf_nodes = [
            "https://esgf-node.llnl.gov",
            "https://esgf-data.dkrz.de",
            "https://esgf-node.ipsl.upmc.fr",
        ]
        self.esgf_api = "/esg-search/search"
        self.http_timeout = 30
        
        # 元数据字典
        self.metadata_dicts = {}
        self.main_metadata_file = None
        
        # 加载元数据
        self._load_metadata_dicts()
        self._load_main_metadata()
        
        print(f"✅ CMIP6Connector initialized - Loaded {len(self.metadata_dicts)} metadata dictionaries")
    
    def _is_git_lfs_pointer(self, file_path: Path) -> bool:
        """检查文件是否是Git LFS指针文件"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                first_line = f.readline().strip()
                return first_line == "version https://git-lfs.github.com/spec/v1"
        except:
            return False
    
    def _load_metadata_dicts(self):
        """加载所有元数据字典文件"""
        dict_files = {
            "activity_id": "CMIP6_activity_id.json",
            "experiment_id": "CMIP6_experiment_id.json",
            "variable_id": "CMIP6_variable_id.json",
            "source_id": "CMIP6_source_id.json",
            "institution_id": "CMIP6_institution_id.json",
            "table_id": "CMIP6_table_id.json",
            "grid_label": "CMIP6_grid_label.json",
            "frequency": "CMIP6_frequency.json",
            "realm": "CMIP6_realm.json",
            "nominal_resolution": "CMIP6_nominal_resolution.json",
        }
        
        for key, filename in dict_files.items():
            file_path = self.meta_dir / filename
            if file_path.exists():
                # 检查是否是Git LFS指针文件
                if self._is_git_lfs_pointer(file_path):
                    logger.warning(f"  {filename} is a Git LFS pointer file. Please run 'git lfs pull' to download the actual file.")
                    self.metadata_dicts[key] = {}
                    continue
                
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read().strip()
                        if not content:
                            logger.warning(f"  {filename} is empty")
                            self.metadata_dicts[key] = {}
                            continue
                        
                        data = json.loads(content)
                        # 处理不同的JSON结构
                        if isinstance(data, dict) and key in data:
                            self.metadata_dicts[key] = data[key]
                        elif isinstance(data, dict):
                            self.metadata_dicts[key] = data
                        else:
                            self.metadata_dicts[key] = data
                    logger.info(f"  Loaded {key} dictionary: {len(self.metadata_dicts[key])} entries")
                except json.JSONDecodeError as e:
                    logger.warning(f"  Failed to load {filename}: Invalid JSON - {e}")
                    self.metadata_dicts[key] = {}
                except Exception as e:
                    logger.warning(f"  Failed to load {filename}: {e}")
                    self.metadata_dicts[key] = {}
            else:
                logger.warning(f"  Metadata file not found: {filename}")
                self.metadata_dicts[key] = {}
    
    def _load_main_metadata(self):
        """加载主元数据文件（包含所有记录）"""
        # 查找主元数据文件（通常是最大的JSON文件）
        json_files = list(self.meta_dir.glob("*.json"))
        if not json_files:
            logger.warning("  No main metadata file found")
            return
        
        # 排除字典文件，找最大的文件
        dict_filenames = {f"CMIP6_{k}.json" for k in self.metadata_dicts.keys()}
        main_files = [f for f in json_files if f.name not in dict_filenames and f.name != "summary.json"]
        
        if main_files:
            # 选择最大的文件（通常是主元数据文件）
            self.main_metadata_file = max(main_files, key=lambda f: f.stat().st_size)
            logger.info(f"  Main metadata file: {self.main_metadata_file.name}")
        else:
            logger.warning("  No main metadata file found")
    
    def _sniff_json_structure(self, path: Path, sample_bytes: int = 4096) -> str:
        """检测JSON文件结构：array, object, 或 jsonl"""
        try:
            with open(path, "rb") as f:
                head = f.read(sample_bytes)
            s = head.lstrip()
            if not s:
                return "jsonl"
            c0 = chr(s[0])
            if c0 == "[":
                return "array"
            if c0 == "{":
                return "object"
            return "jsonl"
        except:
            return "jsonl"
    
    def _iter_records(self, path: Path):
        """迭代读取记录（支持array, object, jsonl格式）"""
        mode = self._sniff_json_structure(path)
        
        if mode == "array":
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                for rec in data:
                    if isinstance(rec, dict):
                        yield rec
        elif mode == "object":
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                for k, rec in data.items():
                    if isinstance(rec, dict):
                        rec = dict(rec)  # shallow copy
                        rec.setdefault("_top_key", k)
                        yield rec
        else:  # jsonl
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        if isinstance(rec, dict):
                            yield rec
                    except:
                        continue
    
    def rec_to_instance_id(self, rec: Dict[str, Any]) -> str:
        """生成CMIP6 instance_id（点分隔格式）"""
        vals = [
            rec.get("mip_era", "CMIP6"),
            rec.get("activity_id", ""),
            rec.get("institution_id", ""),
            rec.get("source_id", ""),
            rec.get("experiment_id", ""),
            rec.get("variant_label", ""),
            rec.get("table_id", ""),
            rec.get("variable_id", ""),
            rec.get("grid_label", ""),
            rec.get("version", ""),
        ]
        return ".".join(v for v in map(str, vals) if v)
    
    def rec_to_esgf_query(self, rec: Dict[str, Any], target: str = "File", 
                          latest: bool = True, minimal: bool = True) -> Dict[str, str]:
        """构建ESGF查询参数"""
        q = {
            "project": "CMIP6",
            "type": target,
            "distrib": "true",
            "latest": "true" if latest else "false",
        }
        
        if minimal:
            keys = ["activity_id", "institution_id", "source_id", "experiment_id",
                   "variant_label", "table_id", "variable_id", "grid_label", "version"]
        else:
            keys = DRS_FIELDS
        
        for k in keys:
            v = rec.get(k)
            if v not in (None, "", [], {}):
                q[k] = str(v)
        return q
    
    def _esgf_search(self, params: Dict[str, str]) -> Tuple[Optional[str], List[Dict[str, Any]]]:
        """在ESGF节点中搜索（带重试）"""
        for node in self.esgf_nodes:
            url = node + self.esgf_api
            for attempt in range(2):  # 每个节点重试2次
                try:
                    r = requests.get(url, params=params, timeout=self.http_timeout)
                    if r.status_code == 200:
                        js = r.json()
                        docs = js.get("response", {}).get("docs", [])
                        if docs:
                            return node, docs
                except requests.RequestException:
                    pass
                if attempt < 1:
                    import time
                    time.sleep(1.5 * (attempt + 1))
        return None, []
    
    def search_by_drs_fields(self, filters: Dict[str, str], limit: int = 20) -> List[Dict[str, Any]]:
        """根据DRS字段搜索CMIP6数据集"""
        if not self.main_metadata_file:
            return []
        
        results = []
        count = 0
        
        for rec in self._iter_records(self.main_metadata_file):
            # 检查是否匹配所有过滤器
            matches = True
            for key, value in filters.items():
                if key not in rec or str(rec[key]) != str(value):
                    matches = False
                    break
            
            if matches:
                # 构建完整信息
                instance_id = self.rec_to_instance_id(rec)
                
                # 查询Dataset获取元数据
                dataset_query = self.rec_to_esgf_query(rec, target="Dataset", minimal=True)
                dataset_node, dataset_docs = self._esgf_search(dataset_query)
                
                # 查询File获取下载链接（重要！）
                file_query = self.rec_to_esgf_query(rec, target="File", minimal=True)
                file_node, file_docs = self._esgf_search(file_query)
                
                # 提取下载URL和Dataset信息
                download_urls = []
                dataset_ids = []
                if file_docs:
                    for doc in file_docs[:5]:  # 取前5个文件
                        # 提取Dataset ID（用于ESGF门户查询）
                        dataset_id = doc.get("dataset_id") or doc.get("id")
                        if dataset_id and dataset_id not in dataset_ids:
                            dataset_ids.append(dataset_id)
                        
                        # 提取URL（注意：这些URL可能需要ESGF认证）
                        urls = doc.get("url", [])
                        if isinstance(urls, list):
                            for url in urls:
                                if isinstance(url, str):
                                    parts = url.split("|")
                                    if len(parts) >= 3 and parts[-1].lower() in ("httpserver", "thredds"):
                                        download_urls.append({
                                            "url": parts[0],
                                            "protocol": parts[1] if len(parts) > 1 else "",
                                            "type": parts[-1],
                                            "full_url_string": url,  # 保留完整URL字符串
                                            "note": "ESGF download requires authentication. Use ESGF wget script or access via ESGF portal."
                                        })
                        elif isinstance(urls, str):
                            parts = urls.split("|")
                            if len(parts) >= 3 and parts[-1].lower() in ("httpserver", "thredds"):
                                download_urls.append({
                                    "url": parts[0],
                                    "protocol": parts[1] if len(parts) > 1 else "",
                                    "type": parts[-1],
                                    "full_url_string": urls,
                                    "note": "ESGF download requires authentication. Use ESGF wget script or access via ESGF portal."
                                })
                
                # 从Dataset文档中提取Dataset ID（如果没有从File文档中提取到）
                if not dataset_ids and dataset_docs:
                    for doc in dataset_docs[:1]:
                        dataset_id = doc.get("id") or doc.get("dataset_id")
                        if dataset_id and dataset_id not in dataset_ids:
                            dataset_ids.append(dataset_id)
                
                result = {
                    "dataset_type": "CMIP6",
                    "instance_id": instance_id,
                    "drs_fields": rec,
                    "esgf_query": dataset_query,
                    "esgf_node": dataset_node or file_node,  # 优先使用dataset_node
                    "esgf_dataset_ids": dataset_ids,  # ESGF Dataset ID列表（用于门户查询）
                    "esgf_docs": dataset_docs[:1] if dataset_docs else [],  # Dataset文档
                    "esgf_file_docs": file_docs[:10] if file_docs else [],  # File文档
                    "download_urls": download_urls,  # 下载URL列表（注意：需要ESGF认证）
                    "esgf_portal_url": f"{dataset_node or file_node or 'https://esgf-node.llnl.gov'}/search/cmip6/" if (dataset_node or file_node) else None,  # ESGF门户链接
                }
                
                # 添加描述信息（从字典中获取）
                if "variable_id" in rec and rec["variable_id"] in self.metadata_dicts.get("variable_id", {}):
                    var_info = self.metadata_dicts["variable_id"][rec["variable_id"]]
                    if isinstance(var_info, str):
                        result["variable_description"] = var_info
                
                results.append(result)
                count += 1
                
                if count >= limit:
                    break
        
        return results
    
    def search_by_variable(self, variable_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        """按变量ID搜索"""
        return self.search_by_drs_fields({"variable_id": variable_id}, limit=limit)
    
    def search_by_experiment(self, experiment_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        """按实验ID搜索"""
        return self.search_by_drs_fields({"experiment_id": experiment_id}, limit=limit)
    
    def search_by_model(self, source_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        """按模式ID搜索"""
        return self.search_by_drs_fields({"source_id": source_id}, limit=limit)
    
    def get_dataset_info(self, instance_id: str) -> Optional[Dict[str, Any]]:
        """根据instance_id获取完整数据集信息（包括下载链接）"""
        # 解析instance_id（处理缺少version的情况）
        parts = instance_id.split(".")
        
        # CMIP6 instance_id应该有10个部分，但如果只有9个，最后一个可能是grid_label而不是version
        if len(parts) < 9:
            logger.warning(f"Invalid instance_id format: {instance_id} (expected at least 9 parts)")
            return None
        
        # 如果只有9个部分，假设最后一个是grid_label，version为空
        if len(parts) == 9:
            drs_fields = {
                "mip_era": parts[0] if len(parts) > 0 else "CMIP6",
                "activity_id": parts[1] if len(parts) > 1 else "",
                "institution_id": parts[2] if len(parts) > 2 else "",
                "source_id": parts[3] if len(parts) > 3 else "",
                "experiment_id": parts[4] if len(parts) > 4 else "",
                "variant_label": parts[5] if len(parts) > 5 else "",
                "table_id": parts[6] if len(parts) > 6 else "",
                "variable_id": parts[7] if len(parts) > 7 else "",
                "grid_label": parts[8] if len(parts) > 8 else "",
                "version": "",  # 缺少version，设为空
            }
        else:
            # 标准10个部分
            drs_fields = {
                "mip_era": parts[0] if len(parts) > 0 else "CMIP6",
                "activity_id": parts[1] if len(parts) > 1 else "",
                "institution_id": parts[2] if len(parts) > 2 else "",
                "source_id": parts[3] if len(parts) > 3 else "",
                "experiment_id": parts[4] if len(parts) > 4 else "",
                "variant_label": parts[5] if len(parts) > 5 else "",
                "table_id": parts[6] if len(parts) > 6 else "",
                "variable_id": parts[7] if len(parts) > 7 else "",
                "grid_label": parts[8] if len(parts) > 8 else "",
                "version": parts[9] if len(parts) > 9 else "",
            }
        
        # 先尝试在本地元数据中搜索（不要求version完全匹配）
        results = self.search_by_drs_fields({k: v for k, v in drs_fields.items() if k != "version" and v}, limit=1)
        if results:
            return results[0]
        
        # 如果本地没有找到，直接查询ESGF（不包含version，因为可能没有）
        query_fields = {k: v for k, v in drs_fields.items() if k != "version" and v}
        dataset_query = self.rec_to_esgf_query(query_fields, target="Dataset", minimal=True)
        file_query = self.rec_to_esgf_query(query_fields, target="File", minimal=True)
        
        dataset_node, dataset_docs = self._esgf_search(dataset_query)
        file_node, file_docs = self._esgf_search(file_query)
        
        # 提取下载URL
        download_urls = []
        if file_docs:
            for doc in file_docs[:5]:
                urls = doc.get("url", [])
                if isinstance(urls, list):
                    for url in urls:
                        if isinstance(url, str):
                            parts = url.split("|")
                            if len(parts) >= 3 and parts[-1].lower() in ("httpserver", "thredds"):
                                download_urls.append({
                                    "url": parts[0],
                                    "protocol": parts[1] if len(parts) > 1 else "",
                                    "type": parts[-1]
                                })
        
        # 提取Dataset ID
        dataset_ids = []
        if dataset_docs:
            for doc in dataset_docs[:1]:
                dataset_id = doc.get("id") or doc.get("dataset_id")
                if dataset_id:
                    dataset_ids.append(dataset_id)
        if not dataset_ids and file_docs:
            for doc in file_docs[:1]:
                dataset_id = doc.get("dataset_id") or doc.get("id")
                if dataset_id:
                    dataset_ids.append(dataset_id)
        
        if dataset_docs or file_docs:
            return {
                "dataset_type": "CMIP6",
                "instance_id": instance_id,
                "drs_fields": drs_fields,
                "esgf_query": dataset_query,
                "esgf_node": dataset_node or file_node,
                "esgf_dataset_ids": dataset_ids,
                "esgf_docs": dataset_docs[:1] if dataset_docs else [],
                "esgf_file_docs": file_docs[:10] if file_docs else [],
                "download_urls": download_urls,
                "esgf_portal_url": f"{dataset_node or file_node or 'https://esgf-node.llnl.gov'}/search/cmip6/" if (dataset_node or file_node) else None,
            }
        
        return None

# --- Initialize Embedding Model ---
if SENTENCE_TRANSFORMERS_AVAILABLE:
    print(f"Loading embedding model: {EMBEDDING_MODEL_NAME}...")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    print("✅ Embedding model loaded.")
else:
    print("⚠️ Sentence transformers not available - vector search will be disabled")
    embedding_model = None

# --- ERA5 Connector (Phase 2) ---
class ERA5Connector:
    """ERA5数据连接器 - 处理ERA5元数据和CDS查询"""
    
    def __init__(self):
        self.meta_dir = ERA5_META_DIR
        self.cds_base = "https://cds.climate.copernicus.eu"
        self.cds_api_base = f"{self.cds_base}/api/catalogue/v1"
        self.http_timeout = 30
        
        # 数据集元数据缓存
        self.datasets = {}
        
        # 加载所有数据集元数据
        self._load_datasets()
        
        print(f"✅ ERA5Connector initialized - Loaded {len(self.datasets)} datasets")
    
    def _is_git_lfs_pointer(self, file_path: Path) -> bool:
        """检查文件是否是Git LFS指针文件"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                first_line = f.readline().strip()
                return first_line == "version https://git-lfs.github.com/spec/v1"
        except:
            return False
    
    def _load_datasets(self):
        """加载所有ERA5数据集元数据"""
        if not self.meta_dir.exists():
            logger.warning(f"ERA5 metadata directory not found: {self.meta_dir}")
            return
        
        # 查找所有dataset_*.json文件
        dataset_files = list(self.meta_dir.glob("dataset_*.json"))
        
        lfs_count = 0
        for file_path in dataset_files:
            # 检查是否是Git LFS指针文件
            if self._is_git_lfs_pointer(file_path):
                lfs_count += 1
                logger.warning(f"{file_path.name} is a Git LFS pointer file. Skipping...")
                continue
            
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                    if not content:
                        logger.warning(f"{file_path.name} is empty. Skipping...")
                        continue
                    
                    data = json.loads(content)
                    
                    # 提取slug（从文件名）
                    slug = file_path.stem.replace("dataset_", "")
                    
                    # 提取所有重要信息
                    links = data.get("links", [])
                    
                    # 从links中提取关键端点
                    retrieve_endpoint = None
                    constraints_endpoint = None
                    costing_endpoint = None
                    form_endpoint = None
                    layout_endpoint = None
                    license_link = None
                    
                    for link in links:
                        rel = link.get("rel", "").lower()
                        href = link.get("href", "")
                        if rel == "retrieve":
                            retrieve_endpoint = href
                        elif rel == "constraints":
                            constraints_endpoint = href
                        elif rel == "costing_api":
                            costing_endpoint = href
                        elif rel == "form":
                            form_endpoint = href
                        elif rel == "layout":
                            layout_endpoint = href
                        elif rel == "license":
                            license_link = href
                    
                    # 存储数据集信息（包含所有重要字段）
                    self.datasets[slug] = {
                        "slug": slug,
                        "file_path": str(file_path),
                        "raw_data": data,
                        "id": data.get("id", slug),
                        "title": data.get("title", ""),
                        "description": data.get("description", ""),
                        "keywords": data.get("keywords", []),
                        "extent": data.get("extent", {}),
                        "links": links,  # 完整links数组
                        "related_datasets": data.get("related datasets", []),
                        "webpages": data.get("webpages", {}),
                        # 新增字段
                        "doi": data.get("sci:doi"),  # DOI标识符
                        "license": data.get("license", ""),  # 许可证信息
                        "license_link": license_link,  # 许可证链接
                        "published": data.get("published"),  # 发布日期
                        "updated": data.get("updated"),  # 更新日期
                        "assets": data.get("assets", {}),  # 资源（如缩略图）
                        "stac_version": data.get("stac_version", ""),  # STAC版本
                        # API端点
                        "retrieve_endpoint": retrieve_endpoint,  # CDS API检索端点
                        "constraints_endpoint": constraints_endpoint,  # 约束端点
                        "costing_endpoint": costing_endpoint,  # 成本计算端点
                        "form_endpoint": form_endpoint,  # 表单端点
                        "layout_endpoint": layout_endpoint,  # 布局端点
                    }
                    
            except json.JSONDecodeError as e:
                logger.warning(f"Failed to load {file_path.name}: Invalid JSON - {e}")
            except Exception as e:
                logger.warning(f"Failed to load {file_path.name}: {e}")
        
        if lfs_count > 0:
            logger.warning(f"⚠️  Found {lfs_count} Git LFS pointer files. Please run 'git lfs pull' to download the actual files.")
        
        logger.info(f"  Loaded {len(self.datasets)} ERA5 datasets")
    
    def _extract_download_form(self, dataset: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """从webpages中提取下载表单结构"""
        webpages = dataset.get("webpages", {})
        if not webpages:
            return None
        
        # 查找Download section
        body = webpages.get("body", {})
        main = body.get("main", {})
        sections = main.get("sections", [])
        
        for section in sections:
            section_id = (section.get("id") or "").lower()
            section_title = (section.get("title") or "").lower()
            
            if "download" in section_id or "download" in section_title:
                blocks = section.get("blocks", [])
                if blocks:
                    # 第一个block通常是form
                    return blocks[0]
        
        return None
    
    def _classify_dataset_type(self, slug: str) -> str:
        """根据slug分类数据集类型"""
        slug_lower = slug.lower()
        
        if "reanalysis" in slug_lower:
            if "cera" in slug_lower:
                return "reanalysis_cera"
            elif "carra" in slug_lower:
                return "reanalysis_carra"
            else:
                return "reanalysis_era5"
        elif "seasonal" in slug_lower:
            return "seasonal"
        elif "satellite" in slug_lower:
            return "satellite"
        elif "derived" in slug_lower:
            return "derived"
        elif "sis-" in slug_lower:
            return "sis"
        elif "insitu" in slug_lower:
            return "insitu"
        elif "ecv" in slug_lower:
            return "ecv"
        else:
            return "other"
    
    def get_all_datasets(self) -> List[Dict[str, Any]]:
        """获取所有数据集列表"""
        return list(self.datasets.values())
    
    def get_dataset_by_slug(self, slug: str) -> Optional[Dict[str, Any]]:
        """根据slug获取数据集信息"""
        return self.datasets.get(slug)
    
    def search_by_keywords(self, keywords: str, limit: int = 20) -> List[Dict[str, Any]]:
        """根据关键词搜索数据集（文本搜索）"""
        keywords_lower = keywords.lower()
        results = []
        
        for slug, dataset in self.datasets.items():
            score = 0
            
            # 检查标题
            title = dataset.get("title", "").lower()
            if keywords_lower in title:
                score += 3
            
            # 检查描述
            description = dataset.get("description", "").lower()
            if keywords_lower in description:
                score += 2
            
            # 检查关键词
            dataset_keywords = [kw.lower() for kw in dataset.get("keywords", [])]
            for kw in dataset_keywords:
                if keywords_lower in kw or kw in keywords_lower:
                    score += 1
                    break
            
            # 检查slug
            if keywords_lower in slug.lower():
                score += 1
            
            if score > 0:
                result = dict(dataset)
                result["search_score"] = score
                result["dataset_type"] = self._classify_dataset_type(slug)
                result["download_form"] = self._extract_download_form(dataset)
                results.append(result)
        
        # 按分数排序
        results.sort(key=lambda x: x.get("search_score", 0), reverse=True)
        return results[:limit]
    
    def search_by_dataset_type(self, dataset_type: str, limit: int = 20) -> List[Dict[str, Any]]:
        """按数据集类型搜索"""
        type_lower = dataset_type.lower()
        results = []
        
        for slug, dataset in self.datasets.items():
            classified_type = self._classify_dataset_type(slug)
            
            # 匹配类型
            if type_lower in classified_type or classified_type in type_lower:
                result = dict(dataset)
                result["dataset_type"] = classified_type
                result["download_form"] = self._extract_download_form(dataset)
                results.append(result)
        
        return results[:limit]
    
    def search_by_variable(self, variable_name: str, limit: int = 20) -> List[Dict[str, Any]]:
        """按变量名搜索（在下载表单中查找）"""
        variable_lower = variable_name.lower()
        results = []
        
        for slug, dataset in self.datasets.items():
            download_form = self._extract_download_form(dataset)
            if not download_form:
                continue
            
            # 在表单中查找变量（通常在一个字段中）
            form_str = json.dumps(download_form).lower()
            if variable_lower in form_str:
                result = dict(dataset)
                result["dataset_type"] = self._classify_dataset_type(slug)
                result["download_form"] = download_form
                result["matched_variable"] = variable_name
                results.append(result)
        
        return results[:limit]
    
    def get_dataset_info(self, slug: str) -> Optional[Dict[str, Any]]:
        """获取完整数据集信息（包含所有提取的字段）"""
        dataset = self.datasets.get(slug)
        if not dataset:
            return None
        
        # 构建完整信息
        info = dict(dataset)
        info["dataset_type"] = self._classify_dataset_type(slug)
        info["download_form"] = self._extract_download_form(dataset)
        
        # 提取时间范围
        extent = dataset.get("extent", {})
        temporal = extent.get("temporal", {})
        if temporal:
            interval = temporal.get("interval", [None, None])
            if isinstance(interval, list) and len(interval) >= 2:
                info["temporal_coverage"] = {
                    "start": interval[0],
                    "end": interval[1],
                }
            else:
                info["temporal_coverage"] = {
                    "start": None,
                    "end": None,
                }
        else:
            info["temporal_coverage"] = {
                "start": None,
                "end": None,
            }
        
        # 提取空间范围
        spatial = extent.get("spatial", {})
        if spatial:
            info["spatial_coverage"] = spatial
        
        # 提取webpages中的详细信息（Overview section中的变量列表等）
        webpages = dataset.get("webpages", {})
        if webpages:
            body = webpages.get("body", {})
            main = body.get("main", {})
            sections = main.get("sections", [])
            
            # 查找Overview section中的变量信息
            for section in sections:
                section_id = (section.get("id") or "").lower()
                if section_id == "overview":
                    blocks = section.get("blocks", [])
                    for block in blocks:
                        # 查找变量表（main_variables）
                        if block.get("id") == "main_variables":
                            info["variables_table"] = block.get("content", [])
                        # 查找数据描述表（data_description）
                        elif block.get("id") == "data_description":
                            info["data_description_table"] = block.get("content", [])
        
        # 提取相关数据集的完整信息（包括title和href）
        related_datasets_full = []
        related_datasets_raw = dataset.get("related_datasets", [])
        for rel_ds in related_datasets_raw:
            if isinstance(rel_ds, dict):
                related_datasets_full.append({
                    "title": rel_ds.get("title", ""),
                    "href": rel_ds.get("href", ""),
                    "rel": rel_ds.get("rel", "related")
                })
        info["related_datasets_full"] = related_datasets_full
        
        return info

# --- Initialize Connectors ---
cmip6_connector = CMIP6Connector()
era5_connector = ERA5Connector()  # Phase 2: Added

# --- LLM Initialization ---
llm = BedrockClaudeLLM()

# --- Phase 3: Dataset Type Detection and Unified Search ---
class DatasetTypeDetector:
    """数据集类型检测器 - 智能识别查询针对的数据集类型"""
    
    # CMIP6关键词
    CMIP6_KEYWORDS = [
        'cmip6', 'cmip', 'climate model', 'model simulation', 'model output',
        'esgf', 'drs', 'experiment', 'variant', 'ensemble', 'ensemble member',
        'mip', 'model intercomparison', 'gcm', 'global climate model',
        'historical', 'ssp', 'rcp', 'scenario', 'piControl', 'amip'
    ]
    
    # ERA5关键词
    ERA5_KEYWORDS = [
        'era5', 'reanalysis', 'cds', 'copernicus', 'ecmwf',
        'hourly', 'single-level', 'pressure-level', 'land', 'ocean',
        'monthly means', 'timeseries', 'seasonal', 'satellite',
        'derived', 'sis', 'sectoral'
    ]
    
    @classmethod
    def detect(cls, query: str) -> List[str]:
        """检测查询针对的数据集类型"""
        query_lower = query.lower()
        detected = []
        
        # 检查CMIP6关键词
        for keyword in cls.CMIP6_KEYWORDS:
            if keyword in query_lower:
                if 'CMIP6' not in detected:
                    detected.append('CMIP6')
                break
        
        # 检查ERA5关键词
        for keyword in cls.ERA5_KEYWORDS:
            if keyword in query_lower:
                if 'ERA5' not in detected:
                    detected.append('ERA5')
                break
        
        # 如果都没检测到，返回两者（搜索所有）
        return detected if detected else ['CMIP6', 'ERA5']
    
    @classmethod
    def is_cmip6_query(cls, query: str) -> bool:
        """判断是否为CMIP6查询"""
        return 'CMIP6' in cls.detect(query)
    
    @classmethod
    def is_era5_query(cls, query: str) -> bool:
        """判断是否为ERA5查询"""
        return 'ERA5' in cls.detect(query)

# --- Phase 1: Basic CMIP6 Tools ---
class SearchCMIP6ByVariableTool(BaseTool):
    """按变量搜索CMIP6数据集"""
    name: str = "search_cmip6_by_variable"
    description: str = "Search CMIP6 datasets by variable_id (e.g., 'tas' for temperature, 'pr' for precipitation). Returns matching datasets with DRS fields and ESGF query information."
    
    def _run(self, variable_id: str, run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        try:
            results = cmip6_connector.search_by_variable(variable_id, limit=10)
            
            if not results:
                return f"No CMIP6 datasets found for variable '{variable_id}'. Try common variables like 'tas', 'pr', 'psl', 'ua', 'va'."
            
            output = f"Found {len(results)} CMIP6 datasets for variable '{variable_id}':\n\n"
            
            for i, result in enumerate(results, 1):
                instance_id = result.get("instance_id", "unknown")
                drs = result.get("drs_fields", {})
                
                output += f"{i}. Instance ID: {instance_id}\n"
                output += f"   Variable: {drs.get('variable_id', 'N/A')}"
                
                if "variable_description" in result:
                    output += f" ({result['variable_description']})"
                output += "\n"
                
                output += f"   Experiment: {drs.get('experiment_id', 'N/A')}\n"
                output += f"   Model: {drs.get('source_id', 'N/A')}\n"
                output += f"   Table: {drs.get('table_id', 'N/A')}\n"
                output += f"   Variant: {drs.get('variant_label', 'N/A')}\n"
                
                if result.get("esgf_node"):
                    output += f"   ESGF Node: {result['esgf_node']}\n"
                
                output += "\n"
            
            return output
            
        except Exception as e:
            return f"Error searching CMIP6 by variable: {str(e)}"

class SearchCMIP6ByExperimentTool(BaseTool):
    """按实验搜索CMIP6数据集"""
    name: str = "search_cmip6_by_experiment"
    description: str = "Search CMIP6 datasets by experiment_id (e.g., 'historical', 'ssp585', 'piControl'). Returns matching datasets."
    
    def _run(self, experiment_id: str, run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        try:
            results = cmip6_connector.search_by_experiment(experiment_id, limit=10)
            
            if not results:
                return f"No CMIP6 datasets found for experiment '{experiment_id}'. Try 'historical', 'ssp585', 'piControl', etc."
            
            output = f"Found {len(results)} CMIP6 datasets for experiment '{experiment_id}':\n\n"
            
            for i, result in enumerate(results, 1):
                instance_id = result.get("instance_id", "unknown")
                drs = result.get("drs_fields", {})
                
                output += f"{i}. Instance ID: {instance_id}\n"
                output += f"   Experiment: {drs.get('experiment_id', 'N/A')}\n"
                output += f"   Variable: {drs.get('variable_id', 'N/A')}\n"
                output += f"   Model: {drs.get('source_id', 'N/A')}\n"
                output += f"   Activity: {drs.get('activity_id', 'N/A')}\n"
                output += "\n"
            
            return output
            
        except Exception as e:
            return f"Error searching CMIP6 by experiment: {str(e)}"

class SearchCMIP6ByModelTool(BaseTool):
    """按模式搜索CMIP6数据集"""
    name: str = "search_cmip6_by_model"
    description: str = "Search CMIP6 datasets by source_id (climate model name, e.g., 'CESM2', 'HadGEM3-GC31-MM'). Returns matching datasets."
    
    def _run(self, source_id: str, run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        try:
            results = cmip6_connector.search_by_model(source_id, limit=10)
            
            if not results:
                return f"No CMIP6 datasets found for model '{source_id}'. Try model names like 'CESM2', 'HadGEM3-GC31-MM', etc."
            
            output = f"Found {len(results)} CMIP6 datasets for model '{source_id}':\n\n"
            
            for i, result in enumerate(results, 1):
                instance_id = result.get("instance_id", "unknown")
                drs = result.get("drs_fields", {})
                
                output += f"{i}. Instance ID: {instance_id}\n"
                output += f"   Model: {drs.get('source_id', 'N/A')}\n"
                output += f"   Variable: {drs.get('variable_id', 'N/A')}\n"
                output += f"   Experiment: {drs.get('experiment_id', 'N/A')}\n"
                output += "\n"
            
            return output
            
        except Exception as e:
            return f"Error searching CMIP6 by model: {str(e)}"

class GetCMIP6DatasetInfoTool(BaseTool):
    """获取CMIP6数据集详细信息"""
    name: str = "get_cmip6_dataset_info"
    description: str = "Get detailed information about a CMIP6 dataset using its instance_id. Returns complete DRS fields, ESGF query parameters, and download information."
    
    def _run(self, instance_id: str, run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        try:
            info = cmip6_connector.get_dataset_info(instance_id)
            
            if not info:
                return f"CMIP6 dataset not found: {instance_id}"
            
            output = f"CMIP6 Dataset Information\n"
            output += "=" * 50 + "\n\n"
            output += f"Instance ID: {instance_id}\n\n"
            
            drs = info.get("drs_fields", {})
            output += "DRS Fields:\n"
            for key in DRS_FIELDS:
                value = drs.get(key, "N/A")
                output += f"  {key}: {value}\n"
            
            output += "\nESGF Query Parameters:\n"
            esgf_query = info.get("esgf_query", {})
            for key, value in esgf_query.items():
                output += f"  {key}: {value}\n"
            
            if info.get("esgf_node"):
                output += f"\nESGF Node: {info['esgf_node']}\n"
            
            if info.get("variable_description"):
                output += f"\nVariable Description: {info['variable_description']}\n"
            
            return output
            
        except Exception as e:
            return f"Error getting CMIP6 dataset info: {str(e)}"

# --- Phase 3: Unified Search Tools ---
class SearchSimulationDataTool(BaseTool):
    """统一搜索仿真数据工具（自动路由到CMIP6或ERA5）"""
    name: str = "search_simulation_data"
    description: str = "🥇 PRIMARY SEARCH TOOL - Search simulation datasets (CMIP6 or ERA5) by natural language query. Automatically detects dataset type or searches both. Use this for general queries like 'temperature data', 'historical climate data', 'reanalysis data'."
    
    def _run(self, query: str, dataset_type: str = "auto", run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        """执行搜索，自动路由到相应的连接器"""
        try:
            # 检测数据集类型
            if dataset_type.lower() == "auto":
                types = DatasetTypeDetector.detect(query)
            else:
                types = [dataset_type.upper()]
            
            results = []
            
            # 搜索CMIP6
            if 'CMIP6' in types:
                # 尝试从查询中提取变量、实验或模式
                cmip6_results = self._search_cmip6(query)
                for r in cmip6_results:
                    r['dataset_type'] = 'CMIP6'
                results.extend(cmip6_results)
            
            # 搜索ERA5
            if 'ERA5' in types:
                era5_results = era5_connector.search_by_keywords(query, limit=10)
                for r in era5_results:
                    r['dataset_type'] = 'ERA5'
                results.extend(era5_results)
            
            # 统一格式化输出
            return self._format_unified_results(results, query, types)
            
        except Exception as e:
            return f"Error in unified search: {str(e)}"
    
    def _search_cmip6(self, query: str) -> List[Dict[str, Any]]:
        """搜索CMIP6数据集"""
        query_lower = query.lower()
        results = []
        
        # 尝试提取变量ID（常见变量）
        common_variables = {
            'temperature': 'tas', 'temp': 'tas', 'tas': 'tas',
            'precipitation': 'pr', 'precip': 'pr', 'pr': 'pr',
            'pressure': 'ps', 'psl': 'psl', 'sea level pressure': 'psl',
            'wind': 'ua', 'ua': 'ua', 'va': 'va',
            'humidity': 'hus', 'hus': 'hus', 'huss': 'huss',
        }
        
        # 尝试提取实验ID
        common_experiments = {
            'historical': 'historical',
            'ssp585': 'ssp585', 'ssp5-8.5': 'ssp585',
            'ssp245': 'ssp245', 'ssp2-4.5': 'ssp245',
            'piControl': 'piControl', 'control': 'piControl',
        }
        
        # 按变量搜索
        for keyword, var_id in common_variables.items():
            if keyword in query_lower:
                var_results = cmip6_connector.search_by_variable(var_id, limit=5)
                results.extend(var_results)
                break
        
        # 按实验搜索
        for keyword, exp_id in common_experiments.items():
            if keyword in query_lower:
                exp_results = cmip6_connector.search_by_experiment(exp_id, limit=5)
                results.extend(exp_results)
                break
        
        # 如果没有找到，尝试通用搜索（使用第一个变量）
        if not results and 'temperature' in query_lower:
            results = cmip6_connector.search_by_variable('tas', limit=5)
        
        return results[:10]  # 限制结果数量
    
    def _format_unified_results(self, results: List[Dict[str, Any]], query: str, types: List[str]) -> str:
        """统一格式化搜索结果"""
        if not results:
            type_str = " or ".join(types)
            return f"No simulation datasets found for query '{query}' in {type_str}. Try more specific terms or different keywords."
        
        # 按数据集类型分组
        cmip6_results = [r for r in results if r.get('dataset_type') == 'CMIP6']
        era5_results = [r for r in results if r.get('dataset_type') == 'ERA5']
        
        output = f"Found {len(results)} simulation datasets for query '{query}':\n"
        output += f"  CMIP6: {len(cmip6_results)} datasets\n"
        output += f"  ERA5: {len(era5_results)} datasets\n\n"
        
        # 显示CMIP6结果
        if cmip6_results:
            output += "=" * 60 + "\n"
            output += "CMIP6 DATASETS (Climate Model Simulations):\n"
            output += "=" * 60 + "\n\n"
            
            for i, result in enumerate(cmip6_results[:5], 1):  # 最多显示5个
                instance_id = result.get("instance_id", "unknown")
                drs = result.get("drs_fields", {})
                
                output += f"{i}. Instance ID: {instance_id}\n"
                output += f"   Variable: {drs.get('variable_id', 'N/A')}"
                if "variable_description" in result:
                    output += f" ({result['variable_description']})"
                output += "\n"
                output += f"   Experiment: {drs.get('experiment_id', 'N/A')}\n"
                output += f"   Model: {drs.get('source_id', 'N/A')}\n"
                if result.get("esgf_node"):
                    output += f"   ESGF Node: {result['esgf_node']}\n"
                output += "\n"
            
            if len(cmip6_results) > 5:
                output += f"   ... and {len(cmip6_results) - 5} more CMIP6 datasets\n\n"
        
        # 显示ERA5结果
        if era5_results:
            output += "=" * 60 + "\n"
            output += "ERA5 DATASETS (Reanalysis Data):\n"
            output += "=" * 60 + "\n\n"
            
            for i, result in enumerate(era5_results[:5], 1):  # 最多显示5个
                slug = result.get("slug", "unknown")
                title = result.get("title", "Untitled")
                dataset_type = result.get("dataset_type", "unknown")
                
                output += f"{i}. {title}\n"
                output += f"   Slug: {slug}\n"
                output += f"   Type: {dataset_type}\n"
                
                temporal = result.get("temporal_coverage", {})
                if temporal.get("start") or temporal.get("end"):
                    start = temporal.get("start", "N/A")
                    end = temporal.get("end", "N/A")
                    output += f"   Temporal: {start} to {end}\n"
                
                if result.get("download_form"):
                    output += f"   Download Form: Available\n"
                output += "\n"
            
            if len(era5_results) > 5:
                output += f"   ... and {len(era5_results) - 5} more ERA5 datasets\n\n"
        
        output += "\n💡 TIP: Use 'get_cmip6_dataset_info' or 'get_era5_dataset_info' for detailed information.\n"
        
        return output

class SearchByVariableTool(BaseTool):
    """跨数据集变量搜索工具（同时搜索CMIP6和ERA5）"""
    name: str = "search_by_variable"
    description: str = "Search for a variable across BOTH CMIP6 and ERA5 datasets. Input: variable name (e.g., 'temperature', 'precipitation', 'wind'). Returns results from both datasets."
    
    def _run(self, variable_name: str, run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        """跨数据集变量搜索"""
        try:
            results = []
            
            # CMIP6变量映射
            cmip6_var_map = {
                'temperature': 'tas', 'temp': 'tas',
                'precipitation': 'pr', 'precip': 'pr',
                'pressure': 'ps', 'sea level pressure': 'psl',
                'wind': 'ua', 'eastward wind': 'ua', 'northward wind': 'va',
                'humidity': 'hus', 'specific humidity': 'hus',
            }
            
            # 搜索CMIP6
            var_id = cmip6_var_map.get(variable_name.lower(), variable_name.lower())
            cmip6_results = cmip6_connector.search_by_variable(var_id, limit=5)
            for r in cmip6_results:
                r['dataset_type'] = 'CMIP6'
            results.extend(cmip6_results)
            
            # 搜索ERA5
            era5_results = era5_connector.search_by_variable(variable_name, limit=5)
            for r in era5_results:
                r['dataset_type'] = 'ERA5'
            results.extend(era5_results)
            
            if not results:
                return f"No datasets found for variable '{variable_name}' in CMIP6 or ERA5. Try common variables like 'temperature', 'precipitation', 'pressure', 'wind'."
            
            output = f"Found {len(results)} datasets for variable '{variable_name}':\n\n"
            
            # CMIP6结果
            cmip6_count = sum(1 for r in results if r.get('dataset_type') == 'CMIP6')
            if cmip6_count > 0:
                output += f"CMIP6: {cmip6_count} datasets\n"
                for r in [r for r in results if r.get('dataset_type') == 'CMIP6'][:3]:
                    instance_id = r.get("instance_id", "unknown")
                    drs = r.get("drs_fields", {})
                    output += f"  • {instance_id} (Variable: {drs.get('variable_id', 'N/A')}, Model: {drs.get('source_id', 'N/A')})\n"
                output += "\n"
            
            # ERA5结果
            era5_count = sum(1 for r in results if r.get('dataset_type') == 'ERA5')
            if era5_count > 0:
                output += f"ERA5: {era5_count} datasets\n"
                for r in [r for r in results if r.get('dataset_type') == 'ERA5'][:3]:
                    slug = r.get("slug", "unknown")
                    title = r.get("title", "Untitled")
                    output += f"  • {title} (Slug: {slug})\n"
                output += "\n"
            
            return output
            
        except Exception as e:
            return f"Error searching by variable: {str(e)}"

class SearchByTemporalCoverageTool(BaseTool):
    """跨数据集时间范围搜索工具"""
    name: str = "search_by_temporal_coverage"
    description: str = "Search simulation datasets by temporal coverage across BOTH CMIP6 and ERA5. Input: time period description (e.g., 'historical', '2000-2020', 'recent', 'long-term'). Returns datasets matching the time period."
    
    def _run(self, time_period: str, run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        """跨数据集时间范围搜索"""
        try:
            results = []
            time_lower = time_period.lower()
            
            # CMIP6实验映射
            if 'historical' in time_lower:
                cmip6_results = cmip6_connector.search_by_experiment('historical', limit=5)
                for r in cmip6_results:
                    r['dataset_type'] = 'CMIP6'
                results.extend(cmip6_results)
            
            # ERA5关键词搜索
            era5_keywords = []
            if 'historical' in time_lower or 'past' in time_lower:
                era5_keywords.append('historical')
            if 'recent' in time_lower or 'current' in time_lower:
                era5_keywords.append('recent')
            if 'long-term' in time_lower or 'long term' in time_lower:
                era5_keywords.append('long-term')
            
            if era5_keywords:
                for kw in era5_keywords:
                    era5_results = era5_connector.search_by_keywords(kw, limit=3)
                    for r in era5_results:
                        r['dataset_type'] = 'ERA5'
                    results.extend(era5_results)
            else:
                # 默认搜索ERA5 reanalysis（通常有长期时间覆盖）
                era5_results = era5_connector.search_by_dataset_type('reanalysis', limit=5)
                for r in era5_results:
                    r['dataset_type'] = 'ERA5'
                results.extend(era5_results)
            
            if not results:
                return f"No datasets found for temporal coverage '{time_period}'. Try 'historical', 'recent', 'long-term', or specific years."
            
            output = f"Found {len(results)} datasets for temporal coverage '{time_period}':\n\n"
            
            # 分组显示
            cmip6_results = [r for r in results if r.get('dataset_type') == 'CMIP6']
            era5_results = [r for r in results if r.get('dataset_type') == 'ERA5']
            
            if cmip6_results:
                output += f"CMIP6: {len(cmip6_results)} datasets\n"
                for r in cmip6_results[:3]:
                    instance_id = r.get("instance_id", "unknown")
                    drs = r.get("drs_fields", {})
                    output += f"  • {instance_id} (Experiment: {drs.get('experiment_id', 'N/A')})\n"
                output += "\n"
            
            if era5_results:
                output += f"ERA5: {len(era5_results)} datasets\n"
                for r in era5_results[:3]:
                    slug = r.get("slug", "unknown")
                    title = r.get("title", "Untitled")
                    temporal = r.get("temporal_coverage", {})
                    if temporal.get("start") or temporal.get("end"):
                        start = temporal.get("start", "N/A")
                        end = temporal.get("end", "N/A")
                        output += f"  • {title} (Slug: {slug}, Coverage: {start} to {end})\n"
                    else:
                        output += f"  • {title} (Slug: {slug})\n"
                output += "\n"
            
            return output
            
        except Exception as e:
            return f"Error searching by temporal coverage: {str(e)}"

# --- Phase 2: ERA5 Tools ---
class SearchERA5ByDatasetTypeTool(BaseTool):
    """按数据集类型搜索ERA5数据集"""
    name: str = "search_era5_by_dataset_type"
    description: str = "Search ERA5 datasets by type (e.g., 'reanalysis', 'seasonal', 'satellite', 'derived', 'sis'). Returns matching datasets with download information."
    
    def _run(self, dataset_type: str, run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        try:
            results = era5_connector.search_by_dataset_type(dataset_type, limit=10)
            
            if not results:
                return f"No ERA5 datasets found for type '{dataset_type}'. Try 'reanalysis', 'seasonal', 'satellite', 'derived', or 'sis'."
            
            output = f"Found {len(results)} ERA5 datasets of type '{dataset_type}':\n\n"
            
            for i, result in enumerate(results, 1):
                slug = result.get("slug", "unknown")
                title = result.get("title", "Untitled")
                dataset_type_classified = result.get("dataset_type", "unknown")
                
                output += f"{i}. {title}\n"
                output += f"   Slug: {slug}\n"
                output += f"   Type: {dataset_type_classified}\n"
                
                # 显示时间范围
                temporal = result.get("temporal_coverage", {})
                if temporal.get("start") or temporal.get("end"):
                    start = temporal.get("start", "N/A")
                    end = temporal.get("end", "N/A")
                    output += f"   Temporal Coverage: {start} to {end}\n"
                
                # 显示是否有下载表单
                if result.get("download_form"):
                    output += f"   Download Form: Available\n"
                
                output += "\n"
            
            return output
            
        except Exception as e:
            return f"Error searching ERA5 by dataset type: {str(e)}"

class SearchERA5ByKeywordsTool(BaseTool):
    """按关键词搜索ERA5数据集"""
    name: str = "search_era5_by_keywords"
    description: str = "Search ERA5 datasets by keywords (e.g., 'temperature', 'pressure', 'hourly', 'monthly'). Uses text search on title, description, and keywords."
    
    def _run(self, keywords: str, run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        try:
            results = era5_connector.search_by_keywords(keywords, limit=10)
            
            if not results:
                return f"No ERA5 datasets found for keywords '{keywords}'. Try different keywords like 'temperature', 'pressure', 'hourly', 'reanalysis'."
            
            output = f"Found {len(results)} ERA5 datasets for keywords '{keywords}':\n\n"
            
            for i, result in enumerate(results, 1):
                slug = result.get("slug", "unknown")
                title = result.get("title", "Untitled")
                score = result.get("search_score", 0)
                dataset_type = result.get("dataset_type", "unknown")
                
                output += f"{i}. {title}\n"
                output += f"   Slug: {slug}\n"
                output += f"   Type: {dataset_type}\n"
                output += f"   Relevance Score: {score}\n"
                
                # 显示描述摘要
                description = result.get("description", "")
                if description:
                    desc_short = description[:100] + "..." if len(description) > 100 else description
                    output += f"   Description: {desc_short}\n"
                
                output += "\n"
            
            return output
            
        except Exception as e:
            return f"Error searching ERA5 by keywords: {str(e)}"

class SearchERA5ByVariableTool(BaseTool):
    """按变量搜索ERA5数据集"""
    name: str = "search_era5_by_variable"
    description: str = "Search ERA5 datasets by variable name (e.g., 'temperature', 'precipitation', 'wind'). Searches in download form parameters."
    
    def _run(self, variable_name: str, run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        try:
            results = era5_connector.search_by_variable(variable_name, limit=10)
            
            if not results:
                return f"No ERA5 datasets found for variable '{variable_name}'. Try common variables like 'temperature', 'precipitation', 'wind', 'pressure'."
            
            output = f"Found {len(results)} ERA5 datasets containing variable '{variable_name}':\n\n"
            
            for i, result in enumerate(results, 1):
                slug = result.get("slug", "unknown")
                title = result.get("title", "Untitled")
                dataset_type = result.get("dataset_type", "unknown")
                
                output += f"{i}. {title}\n"
                output += f"   Slug: {slug}\n"
                output += f"   Type: {dataset_type}\n"
                output += f"   Matched Variable: {result.get('matched_variable', variable_name)}\n"
                output += "\n"
            
            return output
            
        except Exception as e:
            return f"Error searching ERA5 by variable: {str(e)}"

class GetERA5DatasetInfoTool(BaseTool):
    """获取ERA5数据集详细信息"""
    name: str = "get_era5_dataset_info"
    description: str = "Get detailed information about an ERA5 dataset using its slug. Returns complete metadata including download form structure, temporal/spatial coverage, and related datasets."
    
    def _run(self, slug: str, run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        try:
            info = era5_connector.get_dataset_info(slug)
            
            if not info:
                return f"ERA5 dataset not found: {slug}"
            
            output = f"ERA5 Dataset Information\n"
            output += "=" * 50 + "\n\n"
            output += f"Slug: {slug}\n"
            output += f"ID: {info.get('id', 'N/A')}\n"
            output += f"Title: {info.get('title', 'N/A')}\n"
            output += f"Type: {info.get('dataset_type', 'N/A')}\n\n"
            
            # 描述
            description = info.get("description", "")
            if description:
                output += f"Description:\n{description[:300]}{'...' if len(description) > 300 else ''}\n\n"
            
            # 关键词
            keywords = info.get("keywords", [])
            if keywords:
                output += f"Keywords: {', '.join(keywords[:10])}\n\n"
            
            # 时间范围
            temporal = info.get("temporal_coverage", {})
            if temporal:
                start = temporal.get("start", "N/A")
                end = temporal.get("end", "N/A")
                output += f"Temporal Coverage: {start} to {end}\n\n"
            
            # 空间范围
            spatial = info.get("spatial_coverage", {})
            if spatial:
                output += f"Spatial Coverage: {json.dumps(spatial, indent=2)}\n\n"
            
            # 下载表单
            download_form = info.get("download_form")
            if download_form:
                output += "Download Form: Available\n"
                output += f"  Form structure contains {len(str(download_form))} characters\n\n"
            else:
                output += "Download Form: Not available\n\n"
            
            # 相关数据集
            related = info.get("related_datasets", [])
            if related:
                output += f"Related Datasets: {len(related)} found\n\n"
            
            return output
            
        except Exception as e:
            return f"Error getting ERA5 dataset info: {str(e)}"

# --- Phase 4: Storage and Database Tools ---
class StoreSimulationDatasetTool(BaseTool):
    """🚨 MANDATORY STORAGE TOOL - Store simulation datasets (CMIP6 or ERA5) in SQLite database"""
    name: str = "store_simulation_dataset"
    description: str = "🚨 REQUIRED FOR ALL DATASETS - You MUST use this tool for EVERY relevant dataset you find! Given a dataset identifier (instance_id for CMIP6, slug for ERA5), retrieve and store ALL its metadata, DRS fields (CMIP6), download information, and properties in SQLite database. Returns comprehensive stored information."
    
    def _run(self, dataset_identifier: str, dataset_type: str = "auto", run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        """存储仿真数据集到数据库"""
        try:
            # 自动检测数据集类型
            if dataset_type.lower() == "auto":
                # 尝试从identifier判断
                if "." in dataset_identifier and len(dataset_identifier.split(".")) >= 5:
                    dataset_type = "CMIP6"
                else:
                    # 尝试查询ERA5
                    era5_info = era5_connector.get_dataset_by_slug(dataset_identifier)
                    if era5_info:
                        dataset_type = "ERA5"
                    else:
                        # 尝试查询CMIP6
                        cmip6_info = cmip6_connector.get_dataset_info(dataset_identifier)
                        if cmip6_info:
                            dataset_type = "CMIP6"
                        else:
                            return f"Cannot determine dataset type for '{dataset_identifier}'. Please specify 'CMIP6' or 'ERA5'."
            else:
                dataset_type = dataset_type.upper()
            
            # 根据类型存储
            if dataset_type == "CMIP6":
                return self._store_cmip6_dataset(dataset_identifier)
            elif dataset_type == "ERA5":
                return self._store_era5_dataset(dataset_identifier)
            else:
                return f"Invalid dataset type: {dataset_type}. Must be 'CMIP6' or 'ERA5'."
                
        except Exception as e:
            return f"Error storing simulation dataset: {str(e)}"
    
    def _ensure_table_schema(self, conn):
        """确保数据库表schema是最新的，添加缺失的字段"""
        # 首先创建表（如果不存在）
        conn.execute("""
            CREATE TABLE IF NOT EXISTS stored_simulation_datasets (
                dataset_id TEXT PRIMARY KEY,
                dataset_type TEXT NOT NULL,
                title TEXT,
                short_name TEXT,
                description TEXT,
                
                -- CMIP6专用字段
                mip_era TEXT,
                activity_id TEXT,
                activity_description TEXT,
                institution_id TEXT,
                institution_name TEXT,
                source_id TEXT,
                source_name TEXT,
                source_type TEXT,
                experiment_id TEXT,
                experiment_description TEXT,
                variant_label TEXT,
                table_id TEXT,
                table_description TEXT,
                variable_id TEXT,
                variable_name TEXT,
                variable_long_name TEXT,
                variable_units TEXT,
                variable_description TEXT,
                grid_label TEXT,
                grid_description TEXT,
                version TEXT,
                realm TEXT,
                frequency TEXT,
                nominal_resolution TEXT,
                license TEXT,
                
                -- ERA5专用字段
                era5_dataset_type TEXT,
                era5_dataset_category TEXT,
                era5_product_type TEXT,
                era5_available_variables TEXT,
                era5_variable_descriptions TEXT,
                era5_cds_api_endpoint TEXT,
                era5_download_form_schema TEXT,
                era5_download_parameters TEXT,
                era5_retrieve_endpoint TEXT,
                era5_constraints_endpoint TEXT,
                era5_costing_endpoint TEXT,
                era5_form_endpoint TEXT,
                era5_layout_endpoint TEXT,
                era5_doi TEXT,
                era5_license TEXT,
                era5_license_link TEXT,
                era5_published_date TEXT,
                era5_updated_date TEXT,
                era5_stac_version TEXT,
                era5_assets TEXT,
                era5_variables_table TEXT,
                era5_data_description_table TEXT,
                
                -- 通用时间空间信息
                temporal_coverage_start TEXT,
                temporal_coverage_end TEXT,
                temporal_resolution TEXT,
                spatial_coverage TEXT,
                spatial_resolution TEXT,
                
                -- 通用访问信息
                cmip6_esgf_query_params TEXT,
                cmip6_esgf_node_urls TEXT,
                cmip6_download_urls TEXT,
                cmip6_file_naming_pattern TEXT,
                era5_data_format TEXT,
                era5_file_naming_pattern TEXT,
                
                -- 通用元数据
                keywords TEXT,
                dataset_properties TEXT,
                related_datasets TEXT,
                related_datasets_full TEXT,
                documentation_links TEXT,
                
                -- 时间戳
                created_at TEXT,
                updated_at TEXT
            )
        """)
        
        # 检查现有字段
        cursor = conn.execute("PRAGMA table_info(stored_simulation_datasets)")
        existing_columns = {row[1] for row in cursor.fetchall()}
        
        # 需要添加的新字段（如果不存在）
        new_fields = {
            'era5_retrieve_endpoint': 'TEXT',
            'era5_constraints_endpoint': 'TEXT',
            'era5_costing_endpoint': 'TEXT',
            'era5_form_endpoint': 'TEXT',
            'era5_layout_endpoint': 'TEXT',
            'era5_doi': 'TEXT',
            'era5_license': 'TEXT',
            'era5_license_link': 'TEXT',
            'era5_published_date': 'TEXT',
            'era5_updated_date': 'TEXT',
            'era5_stac_version': 'TEXT',
            'era5_assets': 'TEXT',
            'era5_variables_table': 'TEXT',
            'era5_data_description_table': 'TEXT',
            'related_datasets_full': 'TEXT',
        }
        
        # 添加缺失的字段
        for field_name, field_type in new_fields.items():
            if field_name not in existing_columns:
                try:
                    conn.execute(f"ALTER TABLE stored_simulation_datasets ADD COLUMN {field_name} {field_type}")
                    logger.info(f"Added missing column: {field_name}")
                    # 重新获取列信息以确保更新
                    cursor = conn.execute("PRAGMA table_info(stored_simulation_datasets)")
                    existing_columns = {row[1] for row in cursor.fetchall()}
                except sqlite3.OperationalError as e:
                    # 字段可能已经存在（并发情况）
                    logger.warning(f"Could not add column {field_name}: {e}")
        
        conn.commit()
        
        # 验证所有必需字段都存在
        cursor = conn.execute("PRAGMA table_info(stored_simulation_datasets)")
        final_columns = {row[1] for row in cursor.fetchall()}
        missing = [f for f in new_fields.keys() if f not in final_columns]
        if missing:
            logger.warning(f"Some columns could not be added: {missing}")
    
    def _store_cmip6_dataset(self, instance_id: str) -> str:
        """存储CMIP6数据集"""
        try:
            # 获取数据集信息
            dataset_info = cmip6_connector.get_dataset_info(instance_id)
            if not dataset_info:
                return f"CMIP6 dataset not found: {instance_id}"
            
            drs_fields = dataset_info.get("drs_fields", {})
            esgf_query = dataset_info.get("esgf_query", {})
            esgf_node = dataset_info.get("esgf_node", "")
            esgf_docs = dataset_info.get("esgf_docs", [])
            esgf_file_docs = dataset_info.get("esgf_file_docs", [])
            esgf_dataset_ids = dataset_info.get("esgf_dataset_ids", [])
            esgf_portal_url = dataset_info.get("esgf_portal_url")
            
            # 提取下载URL（优先使用已提取的，否则从file_docs中提取）
            download_urls = dataset_info.get("download_urls", [])
            if not download_urls and esgf_file_docs:
                for doc in esgf_file_docs:
                    # 提取Dataset ID
                    dataset_id = doc.get("dataset_id") or doc.get("id")
                    if dataset_id and dataset_id not in esgf_dataset_ids:
                        esgf_dataset_ids.append(dataset_id)
                    
                    # 提取URL
                    urls = doc.get("url", [])
                    if isinstance(urls, list):
                        for url in urls:
                            if isinstance(url, str):
                                parts = url.split("|")
                                if len(parts) >= 3 and parts[-1].lower() in ("httpserver", "thredds"):
                                    download_urls.append({
                                        "url": parts[0],
                                        "protocol": parts[1] if len(parts) > 1 else "",
                                        "type": parts[-1],
                                        "full_url_string": url,
                                        "note": "ESGF download requires authentication. Use ESGF wget script or access via ESGF portal."
                                    })
                    elif isinstance(urls, str):
                        parts = urls.split("|")
                        if len(parts) >= 3 and parts[-1].lower() in ("httpserver", "thredds"):
                            download_urls.append({
                                "url": parts[0],
                                "protocol": parts[1] if len(parts) > 1 else "",
                                "type": parts[-1],
                                "full_url_string": urls,
                                "note": "ESGF download requires authentication. Use ESGF wget script or access via ESGF portal."
                            })
            
            # 如果没有Dataset ID，从Dataset文档中提取
            if not esgf_dataset_ids and esgf_docs:
                for doc in esgf_docs[:1]:
                    dataset_id = doc.get("id") or doc.get("dataset_id")
                    if dataset_id:
                        esgf_dataset_ids.append(dataset_id)
            
            # 如果没有portal URL，构建一个
            if not esgf_portal_url and esgf_node:
                esgf_portal_url = f"{esgf_node}/search/cmip6/"
            
            # 构建完整属性（包含ESGF访问信息）
            dataset_properties = {
                **drs_fields,
                "variable_description": dataset_info.get("variable_description", ""),
                "esgf_node": esgf_node,
                "esgf_query": esgf_query,
                "esgf_dataset_ids": esgf_dataset_ids,
                "esgf_portal_url": esgf_portal_url,
                "download_note": "ESGF downloads require authentication. Use ESGF wget script or access via ESGF portal.",
            }
            
            # 从元数据字典获取描述信息
            activity_id = drs_fields.get("activity_id", "")
            experiment_id = drs_fields.get("experiment_id", "")
            variable_id = drs_fields.get("variable_id", "")
            source_id = drs_fields.get("source_id", "")
            
            # 构建标题
            title_parts = []
            if variable_id:
                var_desc = cmip6_connector.metadata_dicts.get("variable_id", {}).get(variable_id, "")
                if isinstance(var_desc, str):
                    title_parts.append(var_desc.split("(")[0].strip())
            if experiment_id:
                title_parts.append(f"{experiment_id} experiment")
            if source_id:
                title_parts.append(f"Model: {source_id}")
            
            title = " - ".join(title_parts) if title_parts else instance_id
            short_name = f"{variable_id}_{experiment_id}_{source_id}" if variable_id and experiment_id and source_id else instance_id.split(".")[-1] if "." in instance_id else instance_id
            
            # 存储到数据库
            db_path = "simulation_data_knowledge_graph.db"
            current_time = datetime.now().isoformat()
            
            with sqlite3.connect(db_path) as conn:
                # 确保表存在并更新schema（添加缺失的字段）
                self._ensure_table_schema(conn)
                
                # 检查是否存在
                cursor = conn.execute("SELECT dataset_id FROM stored_simulation_datasets WHERE dataset_id = ?", (instance_id,))
                exists = cursor.fetchone()
                
                # 准备数据
                esgf_node_urls = [esgf_node] if esgf_node else []
                
                if exists:
                    # 更新
                    conn.execute("""
                        UPDATE stored_simulation_datasets 
                        SET dataset_type = ?, title = ?, short_name = ?,
                            mip_era = ?, activity_id = ?, institution_id = ?, source_id = ?,
                            experiment_id = ?, variant_label = ?, table_id = ?,
                            variable_id = ?, grid_label = ?, version = ?,
                            cmip6_esgf_query_params = ?, cmip6_esgf_node_urls = ?,
                            cmip6_download_urls = ?, dataset_properties = ?,
                            updated_at = ?
                        WHERE dataset_id = ?
                    """, (
                        "CMIP6", title, short_name,
                        drs_fields.get("mip_era", "CMIP6"),
                        activity_id, drs_fields.get("institution_id", ""),
                        source_id, experiment_id,
                        drs_fields.get("variant_label", ""),
                        drs_fields.get("table_id", ""),
                        variable_id, drs_fields.get("grid_label", ""),
                        drs_fields.get("version", ""),
                        json.dumps(esgf_query), json.dumps(esgf_node_urls),
                        json.dumps(download_urls), json.dumps(dataset_properties),
                        current_time, instance_id
                    ))
                    action = "UPDATED"
                else:
                    # 插入
                    conn.execute("""
                        INSERT INTO stored_simulation_datasets 
                        (dataset_id, dataset_type, title, short_name,
                         mip_era, activity_id, institution_id, source_id,
                         experiment_id, variant_label, table_id,
                         variable_id, grid_label, version,
                         cmip6_esgf_query_params, cmip6_esgf_node_urls,
                         cmip6_download_urls, dataset_properties,
                         created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        instance_id, "CMIP6", title, short_name,
                        drs_fields.get("mip_era", "CMIP6"),
                        activity_id, drs_fields.get("institution_id", ""),
                        source_id, experiment_id,
                        drs_fields.get("variant_label", ""),
                        drs_fields.get("table_id", ""),
                        variable_id, drs_fields.get("grid_label", ""),
                        drs_fields.get("version", ""),
                        json.dumps(esgf_query), json.dumps(esgf_node_urls),
                        json.dumps(download_urls), json.dumps(dataset_properties),
                        current_time, current_time
                    ))
                    action = "CREATED"
                
                conn.commit()
            
            # 生成输出
            output = f"✅ STORED CMIP6 DATASET: {instance_id}\n"
            output += "=" * 60 + "\n"
            output += f"Title: {title}\n"
            output += f"Short Name: {short_name}\n"
            output += f"Action: {action}\n\n"
            
            output += "DRS Fields:\n"
            for key in DRS_FIELDS:
                value = drs_fields.get(key, "N/A")
                output += f"  • {key}: {value}\n"
            
            if download_urls:
                output += f"\n⚠️  DOWNLOAD INFORMATION:\n"
                output += f"   Found {len(download_urls)} download URLs\n"
                output += f"   ⚠️  IMPORTANT: ESGF downloads require authentication!\n"
                output += f"   Options:\n"
                output += f"   1. Use ESGF wget script (recommended)\n"
                output += f"   2. Access via ESGF portal: {esgf_portal_url or esgf_node or 'https://esgf-node.llnl.gov'}/search/cmip6/\n"
                output += f"   3. Use ESGF query parameters stored in database\n"
                output += f"\n   Sample URLs (require ESGF login):\n"
                for i, url_info in enumerate(download_urls[:3], 1):
                    url = url_info.get('url', '')
                    url_type = url_info.get('type', 'N/A')
                    output += f"   {i}. [{url_type}] {url[:70]}{'...' if len(url) > 70 else ''}\n"
            else:
                output += f"\n⚠️  No direct download URLs found.\n"
                output += f"   Use ESGF query parameters to search on ESGF portal:\n"
                output += f"   {esgf_node or 'https://esgf-node.llnl.gov'}/search/cmip6/\n"
                if esgf_query:
                    output += f"   Query params: {json.dumps(esgf_query, indent=2)}\n"
            
            if esgf_dataset_ids:
                output += f"\nESGF Dataset IDs: {', '.join(esgf_dataset_ids[:3])}\n"
            
            output += f"\n💽 Database: {db_path}\n"
            output += f"📅 Timestamp: {current_time}\n"
            
            return output
            
        except Exception as e:
            return f"Error storing CMIP6 dataset: {str(e)}\n{traceback.format_exc()}"
    
    def _store_era5_dataset(self, slug: str) -> str:
        """存储ERA5数据集"""
        try:
            # 获取数据集信息
            dataset_info = era5_connector.get_dataset_info(slug)
            if not dataset_info:
                return f"ERA5 dataset not found: {slug}"
            
            title = dataset_info.get("title", "Untitled")
            description = dataset_info.get("description", "")
            keywords = dataset_info.get("keywords", [])
            dataset_type_classified = dataset_info.get("dataset_type", "unknown")
            download_form = dataset_info.get("download_form")
            temporal_coverage = dataset_info.get("temporal_coverage", {})
            spatial_coverage = dataset_info.get("spatial_coverage", {})
            related_datasets = dataset_info.get("related_datasets", [])
            related_datasets_full = dataset_info.get("related_datasets_full", [])
            
            # 提取所有新增字段
            doi = dataset_info.get("doi")
            license_info = dataset_info.get("license", "")
            license_link = dataset_info.get("license_link")
            published_date = dataset_info.get("published")
            updated_date = dataset_info.get("updated")
            stac_version = dataset_info.get("stac_version", "")
            assets = dataset_info.get("assets", {})
            variables_table = dataset_info.get("variables_table", [])
            data_description_table = dataset_info.get("data_description_table", [])
            
            # API端点
            retrieve_endpoint = dataset_info.get("retrieve_endpoint")
            constraints_endpoint = dataset_info.get("constraints_endpoint")
            costing_endpoint = dataset_info.get("costing_endpoint")
            form_endpoint = dataset_info.get("form_endpoint")
            layout_endpoint = dataset_info.get("layout_endpoint")
            
            # 存储到数据库
            db_path = "simulation_data_knowledge_graph.db"
            current_time = datetime.now().isoformat()
            
            with sqlite3.connect(db_path) as conn:
                # 创建表（如果不存在）- 与CMIP6使用同一个表
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS stored_simulation_datasets (
                        dataset_id TEXT PRIMARY KEY,
                        dataset_type TEXT NOT NULL,
                        title TEXT,
                        short_name TEXT,
                        description TEXT,
                        
                        -- CMIP6专用字段
                        mip_era TEXT,
                        activity_id TEXT,
                        activity_description TEXT,
                        institution_id TEXT,
                        institution_name TEXT,
                        source_id TEXT,
                        source_name TEXT,
                        source_type TEXT,
                        experiment_id TEXT,
                        experiment_description TEXT,
                        variant_label TEXT,
                        table_id TEXT,
                        table_description TEXT,
                        variable_id TEXT,
                        variable_name TEXT,
                        variable_long_name TEXT,
                        variable_units TEXT,
                        variable_description TEXT,
                        grid_label TEXT,
                        grid_description TEXT,
                        version TEXT,
                        realm TEXT,
                        frequency TEXT,
                        nominal_resolution TEXT,
                        license TEXT,
                        
                        -- ERA5专用字段
                        era5_dataset_type TEXT,
                        era5_dataset_category TEXT,
                        era5_product_type TEXT,
                        era5_available_variables TEXT,
                        era5_variable_descriptions TEXT,
                        era5_cds_api_endpoint TEXT,
                        era5_download_form_schema TEXT,
                        era5_download_parameters TEXT,
                        era5_retrieve_endpoint TEXT,
                        era5_constraints_endpoint TEXT,
                        era5_costing_endpoint TEXT,
                        era5_form_endpoint TEXT,
                        era5_layout_endpoint TEXT,
                        era5_doi TEXT,
                        era5_license TEXT,
                        era5_license_link TEXT,
                        era5_published_date TEXT,
                        era5_updated_date TEXT,
                        era5_stac_version TEXT,
                        era5_assets TEXT,
                        era5_variables_table TEXT,
                        era5_data_description_table TEXT,
                        
                        -- 通用时间空间信息
                        temporal_coverage_start TEXT,
                        temporal_coverage_end TEXT,
                        temporal_resolution TEXT,
                        spatial_coverage TEXT,
                        spatial_resolution TEXT,
                        
                        -- 通用访问信息
                        cmip6_esgf_query_params TEXT,
                        cmip6_esgf_node_urls TEXT,
                        cmip6_download_urls TEXT,
                        cmip6_file_naming_pattern TEXT,
                        era5_data_format TEXT,
                        era5_file_naming_pattern TEXT,
                        
                        -- 通用元数据
                        keywords TEXT,
                        dataset_properties TEXT,
                        related_datasets TEXT,
                        related_datasets_full TEXT,
                        documentation_links TEXT,
                        
                        -- 时间戳
                        created_at TEXT,
                        updated_at TEXT
                    )
                """)
                
                # 检查是否存在
                cursor = conn.execute("SELECT dataset_id FROM stored_simulation_datasets WHERE dataset_id = ?", (slug,))
                exists = cursor.fetchone()
                
                # 构建完整属性（包含所有新字段）
                dataset_properties = {
                    "id": dataset_info.get("id", slug),
                    "slug": slug,
                    "title": title,
                    "description": description,
                    "keywords": keywords,
                    "dataset_type": dataset_type_classified,
                    "temporal_coverage": temporal_coverage,
                    "spatial_coverage": spatial_coverage,
                    "download_form": download_form,
                    "related_datasets": related_datasets,
                    "doi": doi,
                    "license": license_info,
                    "license_link": license_link,
                    "published": published_date,
                    "updated": updated_date,
                    "stac_version": stac_version,
                    "assets": assets,
                    "variables_table": variables_table,
                    "data_description_table": data_description_table,
                }
                
                # CDS API端点
                cds_endpoint = f"{era5_connector.cds_api_base}/collections/{slug}"
                
                if exists:
                    # 更新（包含所有新字段）- 使用动态SQL避免字段不存在错误
                    # 先检查哪些字段存在
                    cursor = conn.execute("PRAGMA table_info(stored_simulation_datasets)")
                    available_columns = {row[1] for row in cursor.fetchall()}
                    
                    # 构建UPDATE语句，只包含存在的字段
                    update_fields = []
                    update_values = []
                    
                    # 基础字段（应该总是存在）
                    update_fields.append("dataset_type = ?")
                    update_values.append("ERA5")
                    update_fields.append("title = ?")
                    update_values.append(title)
                    update_fields.append("short_name = ?")
                    update_values.append(slug)
                    if "description" in available_columns:
                        update_fields.append("description = ?")
                        update_values.append(description)
                    
                    # ERA5专用字段（检查是否存在）
                    if "era5_dataset_type" in available_columns:
                        update_fields.append("era5_dataset_type = ?")
                        update_values.append(dataset_type_classified)
                    if "era5_cds_api_endpoint" in available_columns:
                        update_fields.append("era5_cds_api_endpoint = ?")
                        update_values.append(cds_endpoint)
                    if "era5_download_form_schema" in available_columns:
                        update_fields.append("era5_download_form_schema = ?")
                        update_values.append(json.dumps(download_form) if download_form else None)
                    if "era5_retrieve_endpoint" in available_columns:
                        update_fields.append("era5_retrieve_endpoint = ?")
                        update_values.append(retrieve_endpoint)
                    if "era5_constraints_endpoint" in available_columns:
                        update_fields.append("era5_constraints_endpoint = ?")
                        update_values.append(constraints_endpoint)
                    if "era5_costing_endpoint" in available_columns:
                        update_fields.append("era5_costing_endpoint = ?")
                        update_values.append(costing_endpoint)
                    if "era5_form_endpoint" in available_columns:
                        update_fields.append("era5_form_endpoint = ?")
                        update_values.append(form_endpoint)
                    if "era5_layout_endpoint" in available_columns:
                        update_fields.append("era5_layout_endpoint = ?")
                        update_values.append(layout_endpoint)
                    if "era5_doi" in available_columns:
                        update_fields.append("era5_doi = ?")
                        update_values.append(doi)
                    if "era5_license" in available_columns:
                        update_fields.append("era5_license = ?")
                        update_values.append(license_info)
                    if "era5_license_link" in available_columns:
                        update_fields.append("era5_license_link = ?")
                        update_values.append(license_link)
                    if "era5_published_date" in available_columns:
                        update_fields.append("era5_published_date = ?")
                        update_values.append(published_date)
                    if "era5_updated_date" in available_columns:
                        update_fields.append("era5_updated_date = ?")
                        update_values.append(updated_date)
                    if "era5_stac_version" in available_columns:
                        update_fields.append("era5_stac_version = ?")
                        update_values.append(stac_version)
                    if "era5_assets" in available_columns:
                        update_fields.append("era5_assets = ?")
                        update_values.append(json.dumps(assets) if assets else None)
                    if "era5_variables_table" in available_columns:
                        update_fields.append("era5_variables_table = ?")
                        update_values.append(json.dumps(variables_table) if variables_table else None)
                    if "era5_data_description_table" in available_columns:
                        update_fields.append("era5_data_description_table = ?")
                        update_values.append(json.dumps(data_description_table) if data_description_table else None)
                    
                    # 通用字段
                    if "temporal_coverage_start" in available_columns:
                        update_fields.append("temporal_coverage_start = ?")
                        update_values.append(temporal_coverage.get("start"))
                    if "temporal_coverage_end" in available_columns:
                        update_fields.append("temporal_coverage_end = ?")
                        update_values.append(temporal_coverage.get("end"))
                    if "spatial_coverage" in available_columns:
                        update_fields.append("spatial_coverage = ?")
                        update_values.append(json.dumps(spatial_coverage) if spatial_coverage else None)
                    if "keywords" in available_columns:
                        update_fields.append("keywords = ?")
                        update_values.append(json.dumps(keywords) if keywords else None)
                    if "dataset_properties" in available_columns:
                        update_fields.append("dataset_properties = ?")
                        update_values.append(json.dumps(dataset_properties))
                    if "related_datasets" in available_columns:
                        update_fields.append("related_datasets = ?")
                        update_values.append(json.dumps(related_datasets) if related_datasets else None)
                    if "related_datasets_full" in available_columns:
                        update_fields.append("related_datasets_full = ?")
                        update_values.append(json.dumps(related_datasets_full) if related_datasets_full else None)
                    if "updated_at" in available_columns:
                        update_fields.append("updated_at = ?")
                        update_values.append(current_time)
                    
                    # 执行UPDATE
                    update_sql = f"UPDATE stored_simulation_datasets SET {', '.join(update_fields)} WHERE dataset_id = ?"
                    update_values.append(slug)
                    conn.execute(update_sql, tuple(update_values))
                    action = "UPDATED"
                else:
                    # 插入（包含所有新字段）
                    conn.execute("""
                        INSERT INTO stored_simulation_datasets 
                        (dataset_id, dataset_type, title, short_name, description,
                         era5_dataset_type, era5_cds_api_endpoint,
                         era5_download_form_schema,
                         era5_retrieve_endpoint, era5_constraints_endpoint,
                         era5_costing_endpoint, era5_form_endpoint,
                         era5_layout_endpoint, era5_doi, era5_license,
                         era5_license_link, era5_published_date,
                         era5_updated_date, era5_stac_version,
                         era5_assets, era5_variables_table,
                         era5_data_description_table,
                         temporal_coverage_start, temporal_coverage_end,
                         spatial_coverage, keywords,
                         dataset_properties, related_datasets,
                         related_datasets_full,
                         created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        slug, "ERA5", title, slug, description,
                        dataset_type_classified, cds_endpoint,
                        json.dumps(download_form) if download_form else None,
                        retrieve_endpoint, constraints_endpoint,
                        costing_endpoint, form_endpoint,
                        layout_endpoint, doi, license_info,
                        license_link, published_date,
                        updated_date, stac_version,
                        json.dumps(assets) if assets else None,
                        json.dumps(variables_table) if variables_table else None,
                        json.dumps(data_description_table) if data_description_table else None,
                        temporal_coverage.get("start"), temporal_coverage.get("end"),
                        json.dumps(spatial_coverage) if spatial_coverage else None,
                        json.dumps(keywords) if keywords else None,
                        json.dumps(dataset_properties),
                        json.dumps(related_datasets) if related_datasets else None,
                        json.dumps(related_datasets_full) if related_datasets_full else None,
                        current_time, current_time
                    ))
                    action = "CREATED"
                
                conn.commit()
            
            # 生成输出
            output = f"✅ STORED ERA5 DATASET: {slug}\n"
            output += "=" * 60 + "\n"
            output += f"Title: {title}\n"
            output += f"Type: {dataset_type_classified}\n"
            output += f"Action: {action}\n\n"
            
            if description:
                desc_short = description[:200] + "..." if len(description) > 200 else description
                output += f"Description: {desc_short}\n\n"
            
            if doi:
                output += f"DOI: {doi}\n"
            if license_info:
                output += f"License: {license_info}\n"
            if published_date:
                output += f"Published: {published_date}\n"
            if updated_date:
                output += f"Updated: {updated_date}\n"
            output += "\n"
            
            if temporal_coverage.get("start") or temporal_coverage.get("end"):
                start = temporal_coverage.get("start", "N/A")
                end = temporal_coverage.get("end", "N/A")
                output += f"Temporal Coverage: {start} to {end}\n"
            
            if download_form:
                output += f"Download Form: Available ({len(str(download_form))} characters)\n"
            
            if retrieve_endpoint:
                output += f"Retrieve Endpoint: {retrieve_endpoint}\n"
            if constraints_endpoint:
                output += f"Constraints Endpoint: {constraints_endpoint}\n"
            if costing_endpoint:
                output += f"Costing Endpoint: {costing_endpoint}\n"
            
            if related_datasets_full:
                output += f"\nRelated Datasets: {len(related_datasets_full)} found\n"
                for i, rel_ds in enumerate(related_datasets_full[:5], 1):
                    title_rel = rel_ds.get("title", "N/A")
                    output += f"  {i}. {title_rel}\n"
            
            if variables_table:
                output += f"\nVariables Table: Available ({len(variables_table)} entries)\n"
            if data_description_table:
                output += f"Data Description Table: Available\n"
            
            output += f"\n💽 Database: {db_path}\n"
            output += f"📅 Timestamp: {current_time}\n"
            
            return output
            
        except Exception as e:
            return f"Error storing ERA5 dataset: {str(e)}\n{traceback.format_exc()}"

class QuerySimulationDatasetTool(BaseTool):
    """查询已存储的仿真数据集"""
    name: str = "query_simulation_dataset"
    description: str = "Query a stored simulation dataset by its identifier (instance_id for CMIP6, slug for ERA5) from the database. Returns complete dataset information including all stored metadata, DRS fields (CMIP6), download information, and properties."
    
    def _run(self, dataset_identifier: str, run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        """查询已存储的数据集"""
        try:
            db_path = "simulation_data_knowledge_graph.db"
            
            with sqlite3.connect(db_path) as conn:
                cursor = conn.execute("""
                    SELECT * FROM stored_simulation_datasets 
                    WHERE dataset_id = ?
                """, (dataset_identifier,))
                
                columns = [desc[0] for desc in cursor.description]
                result = cursor.fetchone()
                
                if not result:
                    return f"Dataset not found in database: {dataset_identifier}"
                
                dataset = dict(zip(columns, result))
                
                # 格式化输出
                output = f"📊 STORED DATASET INFORMATION\n"
                output += "=" * 60 + "\n\n"
                output += f"Dataset ID: {dataset['dataset_id']}\n"
                output += f"Dataset Type: {dataset['dataset_type']}\n"
                output += f"Title: {dataset.get('title', 'N/A')}\n"
                output += f"Short Name: {dataset.get('short_name', 'N/A')}\n\n"
                
                if dataset['dataset_type'] == 'CMIP6':
                    output += "CMIP6 DRS Fields:\n"
                    for field in ['mip_era', 'activity_id', 'institution_id', 'source_id', 
                                 'experiment_id', 'variant_label', 'table_id', 'variable_id', 
                                 'grid_label', 'version']:
                        value = dataset.get(field)
                        if value:
                            output += f"  • {field}: {value}\n"
                    
                    # ESGF信息
                    esgf_query = dataset.get('cmip6_esgf_query_params')
                    if esgf_query:
                        try:
                            query_params = json.loads(esgf_query)
                            output += f"\nESGF Query Parameters:\n"
                            for key, value in query_params.items():
                                output += f"  • {key}: {value}\n"
                        except:
                            pass
                    
                    download_urls = dataset.get('cmip6_download_urls')
                    if download_urls:
                        try:
                            urls = json.loads(download_urls)
                            if urls:
                                output += f"\nDownload URLs: {len(urls)} available\n"
                                for i, url_info in enumerate(urls[:3], 1):
                                    output += f"  {i}. {url_info.get('type', 'N/A')}: {url_info.get('url', '')[:60]}...\n"
                        except:
                            pass
                
                elif dataset['dataset_type'] == 'ERA5':
                    output += f"ERA5 Dataset Type: {dataset.get('era5_dataset_type', 'N/A')}\n"
                    
                    if dataset.get('description'):
                        desc = dataset['description'][:200] + "..." if len(dataset['description']) > 200 else dataset['description']
                        output += f"\nDescription: {desc}\n"
                    
                    if dataset.get('temporal_coverage_start') or dataset.get('temporal_coverage_end'):
                        start = dataset.get('temporal_coverage_start', 'N/A')
                        end = dataset.get('temporal_coverage_end', 'N/A')
                        output += f"\nTemporal Coverage: {start} to {end}\n"
                    
                    download_form = dataset.get('era5_download_form_schema')
                    if download_form:
                        output += f"\nDownload Form: Available\n"
                        output += f"  CDS API Endpoint: {dataset.get('era5_cds_api_endpoint', 'N/A')}\n"
                    
                    keywords = dataset.get('keywords')
                    if keywords:
                        try:
                            kw_list = json.loads(keywords)
                            if kw_list:
                                output += f"\nKeywords: {', '.join(kw_list[:10])}\n"
                        except:
                            pass
                
                # 通用信息
                output += f"\n📅 Created: {dataset.get('created_at', 'N/A')}\n"
                output += f"📅 Updated: {dataset.get('updated_at', 'N/A')}\n"
                output += f"💽 Database: {db_path}\n"
                
                return output
                
        except Exception as e:
            return f"Error querying dataset: {str(e)}"

class ListStoredDatasetsTool(BaseTool):
    """列出所有已存储的数据集"""
    name: str = "list_stored_datasets"
    description: str = "List all stored simulation datasets from the database. Can filter by dataset_type (CMIP6 or ERA5) or show all. Returns summary information for each dataset."
    
    def _run(self, dataset_type: str = "all", limit: int = 20, run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        """列出已存储的数据集"""
        try:
            db_path = "simulation_data_knowledge_graph.db"
            
            with sqlite3.connect(db_path) as conn:
                if dataset_type.upper() == "ALL":
                    cursor = conn.execute("""
                        SELECT dataset_id, dataset_type, title, short_name, created_at
                        FROM stored_simulation_datasets
                        ORDER BY created_at DESC
                        LIMIT ?
                    """, (limit,))
                else:
                    cursor = conn.execute("""
                        SELECT dataset_id, dataset_type, title, short_name, created_at
                        FROM stored_simulation_datasets
                        WHERE dataset_type = ?
                        ORDER BY created_at DESC
                        LIMIT ?
                    """, (dataset_type.upper(), limit))
                
                results = cursor.fetchall()
                
                if not results:
                    return f"No stored datasets found" + (f" for type '{dataset_type}'" if dataset_type.upper() != "ALL" else "")
                
                output = f"📋 STORED SIMULATION DATASETS\n"
                output += "=" * 60 + "\n\n"
                
                # 统计
                cmip6_count = sum(1 for r in results if r[1] == 'CMIP6')
                era5_count = sum(1 for r in results if r[1] == 'ERA5')
                output += f"Total: {len(results)} datasets (CMIP6: {cmip6_count}, ERA5: {era5_count})\n\n"
                
                for i, (dataset_id, ds_type, title, short_name, created_at) in enumerate(results, 1):
                    output += f"{i}. [{ds_type}] {title or dataset_id}\n"
                    output += f"   ID: {dataset_id}\n"
                    if short_name and short_name != dataset_id:
                        output += f"   Short Name: {short_name}\n"
                    output += f"   Created: {created_at}\n"
                    output += "\n"
                
                output += f"\n💡 Use 'query_simulation_dataset' with dataset ID for detailed information.\n"
                
                return output
                
        except Exception as e:
            return f"Error listing stored datasets: {str(e)}"

# --- Phase 5: Vector Search Support (if embedding model available) ---
class VectorSearchSimulationDataTool(BaseTool):
    """向量搜索仿真数据工具（语义搜索）"""
    name: str = "vector_search_simulation_data"
    description: str = "🔍 SEMANTIC SEARCH - Search simulation datasets using semantic similarity. Input: natural language query describing what you're looking for. Returns datasets semantically similar to your query. Use this for conceptual queries like 'extreme weather events', 'ocean circulation patterns', 'atmospheric dynamics'."
    
    def _run(self, query: str, limit: int = 10, run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        """向量搜索"""
        if not embedding_model:
            return "Vector search is not available. Embedding model not loaded. Use 'search_simulation_data' instead."
        
        try:
            # 生成查询向量
            query_embedding = embedding_model.encode(query, convert_to_numpy=True)
            
            results = []
            
            # 搜索CMIP6数据集（从元数据中）
            cmip6_results = self._vector_search_cmip6(query_embedding, limit=limit//2)
            for r in cmip6_results:
                r['dataset_type'] = 'CMIP6'
            results.extend(cmip6_results)
            
            # 搜索ERA5数据集
            era5_results = self._vector_search_era5(query_embedding, limit=limit//2)
            for r in era5_results:
                r['dataset_type'] = 'ERA5'
            results.extend(era5_results)
            
            # 按相似度排序
            results.sort(key=lambda x: x.get('similarity', 0), reverse=True)
            results = results[:limit]
            
            if not results:
                return f"No semantically similar datasets found for query '{query}'. Try using 'search_simulation_data' for keyword-based search."
            
            return self._format_vector_results(results, query)
            
        except Exception as e:
            return f"Error in vector search: {str(e)}"
    
    def _vector_search_cmip6(self, query_embedding, limit: int = 5) -> List[Dict[str, Any]]:
        """CMIP6向量搜索"""
        results = []
        
        # 从已存储的数据集中搜索
        try:
            db_path = "simulation_data_knowledge_graph.db"
            with sqlite3.connect(db_path) as conn:
                cursor = conn.execute("""
                    SELECT dataset_id, title, short_name, variable_id, experiment_id, source_id,
                           variable_description, dataset_properties
                    FROM stored_simulation_datasets
                    WHERE dataset_type = 'CMIP6'
                    LIMIT 100
                """)
                
                datasets = cursor.fetchall()
                
                for dataset_id, title, short_name, var_id, exp_id, source_id, var_desc, props_json in datasets:
                    # 构建搜索文本
                    search_text = f"{title or ''} {short_name or ''} {var_id or ''} {exp_id or ''} {source_id or ''} {var_desc or ''}"
                    
                    # 生成向量
                    try:
                        text_embedding = embedding_model.encode(search_text, convert_to_numpy=True)
                        similarity = float(np.dot(query_embedding, text_embedding) / (np.linalg.norm(query_embedding) * np.linalg.norm(text_embedding)))
                        
                        if similarity > 0.3:  # 相似度阈值
                            results.append({
                                "instance_id": dataset_id,
                                "title": title or dataset_id,
                                "similarity": similarity,
                                "drs_fields": {
                                    "variable_id": var_id,
                                    "experiment_id": exp_id,
                                    "source_id": source_id,
                                }
                            })
                    except:
                        continue
        except:
            pass
        
        return results[:limit]
    
    def _vector_search_era5(self, query_embedding, limit: int = 5) -> List[Dict[str, Any]]:
        """ERA5向量搜索"""
        results = []
        
        # 从ERA5连接器搜索
        all_datasets = era5_connector.get_all_datasets()
        
        for dataset in all_datasets[:50]:  # 限制搜索数量以提高性能
            title = dataset.get("title", "")
            description = dataset.get("description", "")
            keywords = " ".join(dataset.get("keywords", []))
            
            search_text = f"{title} {description} {keywords}"
            
            try:
                text_embedding = embedding_model.encode(search_text, convert_to_numpy=True)
                similarity = float(np.dot(query_embedding, text_embedding) / (np.linalg.norm(query_embedding) * np.linalg.norm(text_embedding)))
                
                if similarity > 0.3:  # 相似度阈值
                    results.append({
                        "slug": dataset.get("slug"),
                        "title": title,
                        "similarity": similarity,
                        "dataset_type": dataset.get("dataset_type", "unknown"),
                    })
            except:
                continue
        
        return results[:limit]
    
    def _format_vector_results(self, results: List[Dict[str, Any]], query: str) -> str:
        """格式化向量搜索结果"""
        output = f"🔍 SEMANTIC SEARCH RESULTS for '{query}'\n"
        output += "=" * 60 + "\n\n"
        output += f"Found {len(results)} semantically similar datasets:\n\n"
        
        # 分组显示
        cmip6_results = [r for r in results if r.get('dataset_type') == 'CMIP6']
        era5_results = [r for r in results if r.get('dataset_type') == 'ERA5']
        
        if cmip6_results:
            output += "CMIP6 Datasets (by similarity):\n"
            for i, result in enumerate(cmip6_results[:5], 1):
                instance_id = result.get("instance_id", "unknown")
                similarity = result.get("similarity", 0)
                drs = result.get("drs_fields", {})
                
                output += f"  {i}. Similarity: {similarity:.3f}\n"
                output += f"     Instance ID: {instance_id}\n"
                output += f"     Variable: {drs.get('variable_id', 'N/A')}, "
                output += f"Experiment: {drs.get('experiment_id', 'N/A')}, "
                output += f"Model: {drs.get('source_id', 'N/A')}\n\n"
        
        if era5_results:
            output += "ERA5 Datasets (by similarity):\n"
            for i, result in enumerate(era5_results[:5], 1):
                slug = result.get("slug", "unknown")
                title = result.get("title", "Untitled")
                similarity = result.get("similarity", 0)
                
                output += f"  {i}. Similarity: {similarity:.3f}\n"
                output += f"     Title: {title}\n"
                output += f"     Slug: {slug}\n\n"
        
        output += "\n💡 Use 'get_cmip6_dataset_info' or 'get_era5_dataset_info' for detailed information.\n"
        output += "💡 Use 'store_simulation_dataset' to save relevant datasets.\n"
        
        return output

# 添加numpy导入（如果还没有）
try:
    import numpy as np
except ImportError:
    np = None
    print("⚠️ NumPy not available - vector search will be limited")

# --- Phase 5: Create Agent (Complete Integration) ---
def create_simulation_data_kg_agent():
    """创建统一的仿真数据KG Agent（Phase 5: 完整集成 - CMIP6 + ERA5 + 统一搜索 + 存储 + 向量搜索）"""
    
    # Phase 5工具集（完整集成：统一搜索 + CMIP6 + ERA5 + 存储 + 向量搜索）
    tools = [
        # Phase 3: 统一搜索工具（优先级最高）
        SearchSimulationDataTool(),
        SearchByVariableTool(),
        SearchByTemporalCoverageTool(),
        
        # Phase 5: 向量搜索（如果可用）
        VectorSearchSimulationDataTool() if embedding_model else None,
        
        # CMIP6专用工具
        SearchCMIP6ByVariableTool(),
        SearchCMIP6ByExperimentTool(),
        SearchCMIP6ByModelTool(),
        GetCMIP6DatasetInfoTool(),
        
        # ERA5专用工具
        SearchERA5ByDatasetTypeTool(),
        SearchERA5ByKeywordsTool(),
        SearchERA5ByVariableTool(),
        GetERA5DatasetInfoTool(),
        
        # Phase 4: 存储和查询工具
        StoreSimulationDatasetTool(),
        QuerySimulationDatasetTool(),
        ListStoredDatasetsTool(),
    ]
    
    # 过滤掉None值（如果向量搜索不可用）
    tools = [t for t in tools if t is not None]
    
    # 构建向量搜索说明（如果可用）
    vector_search_note = ""
    if embedding_model:
        vector_search_note = "   - 'vector_search_simulation_data' - 🔍 SEMANTIC SEARCH for conceptual queries (e.g., 'extreme weather', 'ocean circulation')"
    
    # Phase 5 Prompt（完整优化版）
    template = """You are a Simulation Data Knowledge Graph Assistant for Climate Research.

You handle TWO types of simulation datasets:
1. CMIP6: Climate model simulations (multi-model ensemble)
2. ERA5: Reanalysis data (observation-model fusion)

CRITICAL WORKFLOW:

1. UNDERSTAND REQUEST & DETECT DATASET TYPE:
   - Parse user query for dataset type indicators
   - CMIP6 keywords: "CMIP6", "climate model", "model simulation", "experiment", "ensemble", "ESGF", "DRS"
   - ERA5 keywords: "ERA5", "reanalysis", "CDS", "Copernicus", "ECMWF", "hourly", "single-level", "pressure-level"
   - If unclear, use unified search tools that automatically search both

2. SEARCH STRATEGY (PRIORITY ORDER):

   🥇 PRIMARY: Use unified search tools for general queries:
   - 'search_simulation_data' - 🥇 BEST for general queries! Automatically detects dataset type and searches both if needed
   - 'search_by_variable' - Search for a variable across BOTH CMIP6 and ERA5
   - 'search_by_temporal_coverage' - Search by time period across both datasets
{vector_search_note}
   
   🥈 SECONDARY: Use dataset-specific tools when type is clear:
   
   FOR CMIP6:
   - 'search_cmip6_by_variable' - Search by variable ID (e.g., 'tas', 'pr')
   - 'search_cmip6_by_experiment' - Search by experiment (e.g., 'historical', 'ssp585')
   - 'search_cmip6_by_model' - Search by climate model (e.g., 'CESM2')
   - 'get_cmip6_dataset_info' - Get detailed information about a specific dataset

   FOR ERA5:
   - 'search_era5_by_dataset_type' - Search by type (e.g., 'reanalysis', 'seasonal', 'satellite')
   - 'search_era5_by_keywords' - Search by keywords (e.g., 'temperature', 'hourly', 'monthly')
   - 'search_era5_by_variable' - Search by variable name
   - 'get_era5_dataset_info' - Get detailed information about a specific dataset

3. DATASET UNDERSTANDING:

   CMIP6:
   - Uses DRS (Data Reference Syntax) with 10 core fields
   - Key fields: activity_id, experiment_id, source_id (model), variable_id, table_id, variant_label
   - Each dataset has a unique instance_id (dot-separated DRS fields)
   - Data accessed via ESGF (Earth System Grid Federation)
   - Example instance_id: "CMIP6.CMIP.NCAR.CESM2.historical.r1i1p1f1.Amon.tas.gn.v20190308"

   ERA5:
   - Datasets identified by slug (e.g., 'reanalysis-era5-single-levels')
   - Dataset types: reanalysis, seasonal, satellite, derived, SIS (Sectoral Information System)
   - Data accessed via CDS (Copernicus Climate Data Store) API
   - Each dataset has a download form with parameters (time, variables, area, etc.)

4. WHEN TO USE WHICH TOOL:
   - General queries like "temperature data" → Use 'search_simulation_data' (searches both)
   - Conceptual queries like "extreme weather" → Use 'vector_search_simulation_data' (semantic search, if available)
   - Specific CMIP6 queries like "historical experiment" → Use 'search_cmip6_by_experiment'
   - Specific ERA5 queries like "reanalysis data" → Use 'search_era5_by_dataset_type'
   - Variable-focused queries → Use 'search_by_variable' (searches both)
   - Time-focused queries → Use 'search_by_temporal_coverage' (searches both)

5. MANDATORY STORAGE - CRITICAL:
   - 🚨🚨🚨 YOU MUST STORE ALL DATASETS FOUND - NO EXCEPTIONS! 🚨🚨🚨
   - If you find 10 datasets, you MUST store ALL 10 datasets
   - If you find 5 datasets, you MUST store ALL 5 datasets
   - DO NOT selectively store only "relevant" or "best" datasets - STORE EVERYTHING!
   - Store both CMIP6 and ERA5 datasets in the same database
   - The tool automatically detects dataset type (CMIP6 or ERA5)
   - Input: dataset identifier (instance_id for CMIP6, slug for ERA5)
   - Call 'store_simulation_dataset' MULTIPLE TIMES if needed - once for each dataset
   - This ensures all discovered datasets are saved for downstream agents
   - Example: If search returns 10 results, call 'store_simulation_dataset' 10 times (once per dataset)

6. RESPONSE FORMAT:
   - Present results clearly with dataset identifiers (instance_id for CMIP6, slug for ERA5)
   - Group results by dataset type (CMIP6 vs ERA5)
   - Include dataset type information
   - For CMIP6: Include variable, experiment, model, ESGF query info
   - For ERA5: Include dataset type, temporal coverage, download form availability
   - 🚨 After finding datasets, ALWAYS store them using 'store_simulation_dataset'
   - Suggest next steps (e.g., get detailed info, search with different criteria)
   - When both datasets are found, explain the difference (model simulation vs reanalysis)

EXAMPLE WORKFLOWS:

Query: "Find temperature data"
→ search_simulation_data: "temperature data" (searches both CMIP6 and ERA5)
→ Present results from both datasets
→ 🚨🚨🚨 store_simulation_dataset: for EVERY dataset found (if 10 found, store all 10!)
→ Explain differences: CMIP6 (model simulations) vs ERA5 (reanalysis)
→ Confirm: "Stored X CMIP6 datasets and Y ERA5 datasets"

Query: "Find datasets about extreme weather events"
→ vector_search_simulation_data: "extreme weather events" (semantic search, if available)
→ Or search_simulation_data: "extreme weather" (keyword search)
→ 🚨 store_simulation_dataset: for relevant datasets
→ Present results with similarity scores

Query: "Get historical climate model data and save them"
→ search_cmip6_by_experiment: "historical" (returns 10 datasets)
→ 🚨🚨🚨 store_simulation_dataset: call 10 times (once for each dataset - store ALL 10!)
→ Confirm: "Successfully stored all 10 historical CMIP6 datasets"

Query: "Compare temperature from models and reanalysis"
→ search_by_variable: "temperature" (searches both)
→ Present results from both CMIP6 and ERA5
→ 🚨 store_simulation_dataset: for each dataset
→ Explain differences and use cases

You have access to these tools:
{tools}

Use the following format:
Question: the input question you must answer
Thought: I should search for CMIP6 datasets based on the user's query
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought:{agent_scratchpad}"""

    # 使用 partial_variables 填充所有变量，包括 vector_search_note
    prompt = PromptTemplate(
        input_variables=["input", "agent_scratchpad"],
        template=template,
        partial_variables={
            "vector_search_note": vector_search_note,
            "tools": "\n".join([f"- {tool.name}: {tool.description}" for tool in tools]),
            "tool_names": ", ".join([tool.name for tool in tools])
        }
    )
    
    # Create the ReAct agent
    agent = create_react_agent(llm, tools, prompt)
    
    # Create memory
    memory = ConversationBufferWindowMemory(
        memory_key="chat_history",
        k=5,
        return_messages=True
    )
    
    # Create agent executor
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        memory=memory,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=30,
        early_stopping_method="generate"
    )
    
    return agent_executor

# --- Test and example usage ---
if __name__ == "__main__":
    print("=" * 80)
    print("SimulationDataKGAgent - Phase 5: COMPLETE INTEGRATION")
    print("=" * 80)
    print("\n✅ Using AWS Bedrock Claude Sonnet for reasoning")
    print("✅ CMIP6Connector initialized")
    print("✅ ERA5Connector initialized")
    print("✅ Unified search tools initialized")
    print("✅ Dataset type detection enabled")
    print("✅ Storage and database tools initialized")
    if embedding_model:
        print("✅ Vector search enabled (semantic search available)")
    else:
        print("⚠️ Vector search disabled (embedding model not available)")
    print("\n🎉 All phases completed! Agent is ready for use.")
    
    print("\n" + "="*80)
    print("TESTING SimulationDataKGAgent with CMIP6")
    print("="*80)
    
    try:
        # Create the agent
        print("\n📦 Initializing LangChain agent with Bedrock...")
        agent = create_simulation_data_kg_agent()
        print("✅ Agent initialized successfully!")
        
        # Test with a research question
        test_queries = [
            "Find temperature data",  # Should search both CMIP6 and ERA5
            "Search for historical experiment data",  # Should detect CMIP6
            "Get ERA5 reanalysis data",  # Should detect ERA5
        ]
        
        for query in test_queries[:1]:  # Test with first query
            print(f"\n🔍 Research Question: {query}")
            print("Running agent...")
            response = agent.invoke({"input": query})
            print("\n" + "="*80)
            print("RESPONSE:")
            print("="*80)
            print(response.get('output', 'No output'))
            print("="*80)
        
    except Exception as e:
        print(f"❌ TEST FAILED: {str(e)}")
        traceback.print_exc()

