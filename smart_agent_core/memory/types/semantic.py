"""语义记忆实现 (精简修复版)

已修复:
1. 移除 Neo4j 依赖
2. 移除 Relation 引用
3. ✅ 补全 update 抽象方法 (解决 TypeError)
"""

from typing import List, Dict, Any, Optional
from datetime import datetime
import json
import logging
import uuid

from ..base import BaseMemory, MemoryItem, MemoryConfig
from ..embedding import get_text_embedder

# 配置日志
logger = logging.getLogger(__name__)

class Entity:
    """实体类 (简化版)"""
    def __init__(self, entity_id: str, name: str, entity_type: str = "MISC", description: str = "", properties: Dict[str, Any] = None):
        self.entity_id = entity_id
        self.name = name
        self.entity_type = entity_type
        self.description = description
        self.properties = properties or {}
        self.created_at = datetime.now()
        self.frequency = 1
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "name": self.name,
            "entity_type": self.entity_type,
            "description": self.description,
            "properties": self.properties
        }

class SemanticMemory(BaseMemory):
    """语义记忆实现"""
    
    def __init__(self, config: MemoryConfig, storage_backend=None):
        super().__init__(config, storage_backend)
        self.embedder = get_text_embedder()
        self.entities: Dict[str, Entity] = {}
        logger.info("✅ 语义记忆模块初始化完成 (Lite模式)")

    def add(self, memory_item: MemoryItem) -> str:
        """添加语义记忆"""
        # 1. 基础存储 (SQLite)
        if self.storage:
            self.storage.add_memory(
                memory_id=memory_item.id,
                user_id=memory_item.user_id,
                content=memory_item.content,
                memory_type="semantic",
                timestamp=int(memory_item.timestamp.timestamp()),
                importance=memory_item.importance,
                properties=memory_item.metadata
            )
        # 2. 模拟实体提取
        self._simple_entity_extraction(memory_item)
        return memory_item.id

    def update(self, memory_id: str, content: Optional[str] = None, importance: Optional[float] = None, metadata: Optional[Dict[str, Any]] = None) -> bool:
        """更新语义记忆 (这是之前缺失的方法!)"""
        if self.storage:
            return self.storage.update_memory(
                memory_id=memory_id,
                content=content,
                importance=importance,
                properties=metadata
            )
        return False

    def retrieve(self, query: str, limit: int = 5) -> List[MemoryItem]:
        """检索语义记忆"""
        if self.storage:
            results = self.storage.search_memories(memory_type="semantic", limit=limit)
            return [
                MemoryItem(
                    id=r['id'],
                    content=r['content'],
                    memory_type=r['memory_type'],
                    user_id=r['user_id'],
                    timestamp=datetime.fromtimestamp(r['timestamp']),
                    importance=r['importance'],
                    metadata=json.loads(r['properties']) if isinstance(r['properties'], str) else r['properties']
                ) for r in results
            ]
        return []

    def remove(self, memory_id: str) -> bool:
        if self.storage:
            return self.storage.remove_memory(memory_id)
        return False

    def has_memory(self, memory_id: str) -> bool:
        if self.storage:
            return self.storage.get_memory(memory_id) is not None
        return False

    def clear(self):
        self.entities.clear()

    def get_stats(self) -> Dict[str, Any]:
        return {"entity_count": len(self.entities), "status": "lite_mode"}

    def _simple_entity_extraction(self, memory_item: MemoryItem):
        content = memory_item.content
        if len(content) < 50:
            entity_id = str(uuid.uuid4())
            entity = Entity(entity_id, content[:20], "CONCEPT", content)
            self.entities[entity_id] = entity