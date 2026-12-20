# 🏭 机器异常音频RAG系统完整指南

## 📋 目录
- [系统概述](#系统概述)
- [技术选型分析](#技术选型分析)
- [系统架构](#系统架构)
- [安装配置](#安装配置)
- [数据收集](#数据收集)
- [系统使用](#系统使用)
- [实际案例](#实际案例)
- [性能优化](#性能优化)
- [部署建议](#部署建议)

## 🎯 系统概述

机器异常音频RAG系统是一个基于音频特征的检索增强生成系统，专门用于工业设备异常诊断。系统能够：

- **音频特征提取**：使用CLAP模型提取音频embedding
- **相似性检索**：通过音频或文本查询相似异常案例
- **智能诊断**：基于历史案例进行异常诊断和建议
- **知识管理**：系统化管理机器异常音频知识库

### 核心优势

✅ **跨模态检索**：支持音频-音频、文本-音频检索  
✅ **少样本学习**：利用预训练模型，数据需求少  
✅ **实时诊断**：快速响应，支持实时异常检测  
✅ **可扩展性**：支持多种机器类型和异常类型  
✅ **易于部署**：模块化设计，便于集成和部署  

## 🔬 技术选型分析

### 音频Embedding模型对比

| 模型 | 优势 | 劣势 | 适用场景 |
|------|------|------|----------|
| **CLAP** ⭐ | 跨模态、预训练效果好 | 模型较大(500MB) | **推荐用于RAG** |
| **Wav2Vec2** | 少样本友好、效果稳定 | 无文本理解能力 | 纯音频相似性检索 |
| **VGGish** | 轻量、部署简单 | 特征维度低、效果一般 | 快速原型验证 |
| **Whisper** | 语音理解强 | 主要针对语音 | 语音指令场景 |

### 为什么选择CLAP？

```python
# CLAP的核心优势
advantages = {
    "跨模态能力": "支持'电机轴承磨损声音'这样的文本查询",
    "预训练效果": "在大规模音频-文本数据上预训练",
    "特征质量": "512维高质量embedding",
    "检索精度": "余弦相似度检索效果好",
    "可微调性": "可以在特定领域数据上微调"
}
```

## 🏗️ 系统架构

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   音频输入      │    │   文本查询      │    │   过滤条件      │
│  Audio Input    │    │  Text Query     │    │   Filters       │
└─────────┬───────┘    └─────────┬───────┘    └─────────┬───────┘
          │                      │                      │
          ▼                      ▼                      ▼
┌─────────────────────────────────────────────────────────────────┐
│                    特征提取层                                    │
│  ┌─────────────┐              ┌─────────────┐                   │
│  │ CLAP Audio  │              │ CLAP Text   │                   │
│  │ Encoder     │              │ Encoder     │                   │
│  └─────────────┘              └─────────────┘                   │
└─────────┬───────────────────────────┬───────────────────────────┘
          │                           │
          ▼                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                    向量数据库层                                  │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │              ChromaDB Collection                        │   │
│  │  • Audio Embeddings [N, 512]                          │   │
│  │  • Metadata (machine_type, anomaly_type, etc.)       │   │
│  │  • Documents (searchable text)                        │   │
│  └─────────────────────────────────────────────────────────┘   │
└─────────┬───────────────────────────────────────────────────────┘
          │
          ▼
┌─────────────────────────────────────────────────────────────────┐
│                    检索与分析层                                  │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐             │
│  │ 相似性检索   │  │ 统计分析     │  │ 诊断推理     │             │
│  │ Similarity  │  │ Statistics  │  │ Diagnosis   │             │
│  │ Search      │  │ Analysis    │  │ Reasoning   │             │
│  └─────────────┘  └─────────────┘  └─────────────┘             │
└─────────┬───────────────────────────────────────────────────────┘
          │
          ▼
┌─────────────────────────────────────────────────────────────────┐
│                    输出层                                        │
│  • 相似案例列表                                                  │
│  • 异常诊断结果                                                  │
│  • 维护建议                                                      │
│  • 置信度评估                                                    │
└─────────────────────────────────────────────────────────────────┘
```

## 🛠️ 安装配置

### 环境要求

```bash
# Python 3.8+
# CUDA 11.0+ (可选，用于GPU加速)
```

### 依赖安装

```bash
# 创建虚拟环境
python -m venv machine_audio_rag
source machine_audio_rag/bin/activate  # Linux/Mac
# machine_audio_rag\Scripts\activate  # Windows

# 安装依赖
pip install torch torchaudio transformers
pip install chromadb librosa pandas matplotlib seaborn
pip install scikit-learn numpy scipy
```

### 快速开始

```python
from machine_audio_rag import MachineAudioRAG
from audio_data_manager import AudioDataManager

# 1. 初始化系统
rag_system = MachineAudioRAG()
data_manager = AudioDataManager()

# 2. 添加音频数据
record_id = rag_system.add_machine_audio(
    audio_path="motor_bearing_wear.wav",
    machine_type="电机",
    anomaly_type="轴承磨损",
    severity="中等",
    description="电机轴承出现磨损，运行时有明显的摩擦声音"
)

# 3. 查询相似异常
results = rag_system.search_by_text("电机轴承磨损的声音")
print(f"找到 {len(results)} 个相似案例")

# 4. 异常诊断
diagnosis = rag_system.diagnose_anomaly("unknown_sound.wav")
print(f"诊断结果: {diagnosis['diagnosis']}")
```

## 📊 数据收集

### 数据收集策略

#### 1. **机器类型分类**
```python
machine_types = {
    "旋转机械": ["电机", "泵", "风机", "压缩机", "齿轮箱"],
    "往复机械": ["活塞压缩机", "柴油机", "冲压机"],
    "流体机械": ["离心泵", "螺杆泵", "阀门"],
    "传动机械": ["皮带传动", "链传动", "联轴器"]
}
```

#### 2. **异常类型分类**
```python
anomaly_types = {
    "机械故障": ["轴承磨损", "不平衡", "松动", "对中不良"],
    "润滑问题": ["润滑不足", "润滑过量", "润滑污染"],
    "电气故障": ["电机故障", "绝缘问题", "接触不良"],
    "流体问题": ["气蚀", "流量异常", "压力异常"]
}
```

#### 3. **严重程度分级**
```python
severity_levels = {
    "轻微": "设备可继续运行，建议监测",
    "中等": "需要安排维护，增加监测频率", 
    "严重": "建议立即停机检查",
    "危急": "立即停机，存在安全风险"
}
```

### 数据收集工具使用

#### 批量导入配置

```csv
audio_path,machine_type,anomaly_type,severity,description,rpm,power_kw,location
/data/motor_001.wav,电机,轴承磨损,中等,电机轴承磨损声音,1500,5,车间A
/data/pump_001.wav,水泵,气蚀,严重,水泵气蚀现象,2900,10,车间B
```

```python
# 使用数据管理器批量导入
data_manager = AudioDataManager()
data_manager.batch_import("machine_audio_config.csv")

# 导出RAG训练数据
data_manager.export_for_rag("rag_training_data.json")

# 加载到RAG系统
with open("rag_training_data.json", 'r') as f:
    training_data = json.load(f)

for item in training_data:
    rag_system.add_machine_audio(**item)
```

## 🎯 系统使用

### 1. 音频相似性检索

```python
# 通过音频查询相似异常
results = rag_system.search_by_audio(
    query_audio_path="unknown_motor_sound.wav",
    top_k=5,
    similarity_threshold=0.7
)

for result in results:
    print(f"相似度: {result['similarity']:.3f}")
    print(f"机器: {result['machine_type']}")
    print(f"异常: {result['anomaly_type']}")
    print(f"描述: {result['description']}")
    print("---")
```

### 2. 文本语义检索

```python
# 支持自然语言查询
queries = [
    "电机轴承磨损的声音",
    "水泵出现异常噪音",
    "严重的机械故障",
    "高频振动声音",
    "金属摩擦声"
]

for query in queries:
    results = rag_system.search_by_text(query, top_k=3)
    print(f"查询: {query}")
    for result in results:
        print(f"  - {result['machine_type']}: {result['anomaly_type']}")
```

### 3. 条件过滤检索

```python
# 按条件过滤
severe_motor_issues = rag_system.search_by_filters(
    machine_type="电机",
    severity="严重"
)

bearing_issues = rag_system.search_by_filters(
    anomaly_type="轴承磨损"
)
```

### 4. 智能异常诊断

```python
# 综合诊断
diagnosis = rag_system.diagnose_anomaly("test_motor_sound.wav")

print(f"诊断结果: {diagnosis['diagnosis']}")
print(f"严重程度: {diagnosis['severity']}")
print(f"置信度: {diagnosis['confidence']:.3f}")
print(f"相似案例数: {diagnosis['similar_cases']}")

print("\n维护建议:")
for recommendation in diagnosis['recommendations']:
    print(f"  • {recommendation}")

print("\n异常类型分布:")
for anomaly, score in diagnosis['anomaly_distribution'].items():
    print(f"  {anomaly}: {score:.3f}")
```

## 📈 实际案例

### 案例1：电机轴承磨损检测

```python
# 场景：车间电机出现异常声音，需要快速诊断
audio_file = "workshop_motor_20240115.wav"

# 1. 音频诊断
diagnosis = rag_system.diagnose_anomaly(audio_file)

# 2. 结果分析
if diagnosis['confidence'] > 0.8:
    print("🔴 高置信度异常检测")
    if diagnosis['severity'] == '严重':
        print("⚠️  建议立即停机检查")
    else:
        print("📋 安排维护计划")
else:
    print("🟡 建议人工二次确认")

# 3. 查看相似历史案例
for case in diagnosis['top_matches']:
    print(f"历史案例: {case['description']}")
    print(f"处理方案: {case['metadata'].get('solution', '未记录')}")
```

### 案例2：新设备异常学习

```python
# 场景：新安装的水泵出现异常，添加到知识库
pump_record = rag_system.add_machine_audio(
    audio_path="new_pump_cavitation.wav",
    machine_type="水泵",
    anomaly_type="气蚀",
    severity="严重",
    description="新安装水泵出现气蚀，进水压力不足",
    metadata={
        "model": "XYZ-100",
        "installation_date": "2024-01-15",
        "solution": "调整进水管路，增加进水压力",
        "repair_cost": 5000,
        "downtime_hours": 4
    }
)

print(f"新案例已添加: {pump_record}")
```

### 案例3：批量设备健康检查

```python
# 场景：对车间所有电机进行健康检查
motor_audio_files = [
    "motor_01_20240115.wav",
    "motor_02_20240115.wav", 
    "motor_03_20240115.wav"
]

health_report = []

for audio_file in motor_audio_files:
    diagnosis = rag_system.diagnose_anomaly(audio_file)
    
    health_report.append({
        'motor_id': audio_file.split('_')[1],
        'status': 'normal' if diagnosis['confidence'] < 0.5 else 'abnormal',
        'diagnosis': diagnosis['diagnosis'],
        'confidence': diagnosis['confidence'],
        'priority': diagnosis['severity']
    })

# 生成健康报告
df_report = pd.DataFrame(health_report)
print("设备健康检查报告:")
print(df_report.to_string(index=False))

# 优先级排序
urgent_cases = df_report[df_report['priority'] == '严重']
print(f"\n需要紧急处理的设备: {len(urgent_cases)} 台")
```

## ⚡ 性能优化

### 1. 模型优化

```python
# GPU加速
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
rag_system = MachineAudioRAG(device=device)

# 批量处理
def batch_process_audio(audio_files, batch_size=8):
    results = []
    for i in range(0, len(audio_files), batch_size):
        batch = audio_files[i:i+batch_size]
        batch_results = []
        
        for audio_file in batch:
            result = rag_system.diagnose_anomaly(audio_file)
            batch_results.append(result)
        
        results.extend(batch_results)
    
    return results
```

### 2. 数据库优化

```python
# 索引优化
collection.create_index("machine_type")
collection.create_index("anomaly_type") 
collection.create_index("severity")

# 分片存储
def create_sharded_collections(machine_types):
    collections = {}
    for machine_type in machine_types:
        collection_name = f"machine_anomalies_{machine_type}"
        collections[machine_type] = client.create_collection(collection_name)
    return collections
```

### 3. 缓存策略

```python
from functools import lru_cache
import hashlib

class CachedRAGSystem(MachineAudioRAG):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.feature_cache = {}
    
    @lru_cache(maxsize=1000)
    def cached_text_search(self, query_text, top_k=5):
        return self.search_by_text(query_text, top_k)
    
    def cached_audio_features(self, audio_path):
        # 计算文件hash作为缓存key
        with open(audio_path, 'rb') as f:
            file_hash = hashlib.md5(f.read()).hexdigest()
        
        if file_hash not in self.feature_cache:
            segments = self.preprocess_audio(audio_path)
            features = self.extract_audio_features(segments)
            self.feature_cache[file_hash] = features
        
        return self.feature_cache[file_hash]
```

## 🚀 部署建议

### 1. 容器化部署

```dockerfile
# Dockerfile
FROM python:3.9-slim

WORKDIR /app

# 安装系统依赖
RUN apt-get update && apt-get install -y \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# 安装Python依赖
COPY requirements.txt .
RUN pip install -r requirements.txt

# 复制代码
COPY . .

# 暴露端口
EXPOSE 8000

# 启动命令
CMD ["python", "api_server.py"]
```

```yaml
# docker-compose.yml
version: '3.8'
services:
  machine-audio-rag:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./data:/app/data
      - ./models:/app/models
    environment:
      - CUDA_VISIBLE_DEVICES=0
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

### 2. API服务

```python
# api_server.py
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
import tempfile
import os

app = FastAPI(title="机器异常音频RAG API")
rag_system = MachineAudioRAG()

class TextQuery(BaseModel):
    query: str
    top_k: int = 5

@app.post("/search/text")
async def search_by_text(query: TextQuery):
    results = rag_system.search_by_text(query.query, query.top_k)
    return {"results": results}

@app.post("/search/audio")
async def search_by_audio(file: UploadFile = File(...)):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    
    try:
        results = rag_system.search_by_audio(tmp_path)
        return {"results": results}
    finally:
        os.unlink(tmp_path)

@app.post("/diagnose")
async def diagnose_anomaly(file: UploadFile = File(...)):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    
    try:
        diagnosis = rag_system.diagnose_anomaly(tmp_path)
        return diagnosis
    finally:
        os.unlink(tmp_path)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

### 3. 监控和日志

```python
# monitoring.py
import logging
from prometheus_client import Counter, Histogram, start_http_server
import time

# 指标定义
SEARCH_REQUESTS = Counter('rag_search_requests_total', 'Total search requests')
SEARCH_DURATION = Histogram('rag_search_duration_seconds', 'Search duration')
DIAGNOSIS_REQUESTS = Counter('rag_diagnosis_requests_total', 'Total diagnosis requests')

class MonitoredRAGSystem(MachineAudioRAG):
    def search_by_text(self, *args, **kwargs):
        SEARCH_REQUESTS.inc()
        start_time = time.time()
        
        try:
            result = super().search_by_text(*args, **kwargs)
            return result
        finally:
            SEARCH_DURATION.observe(time.time() - start_time)
    
    def diagnose_anomaly(self, *args, **kwargs):
        DIAGNOSIS_REQUESTS.inc()
        return super().diagnose_anomaly(*args, **kwargs)

# 启动监控服务
start_http_server(9090)
```

## 📝 最佳实践

### 1. 数据质量保证

```python
# 音频质量检查
def validate_audio_quality(audio_path):
    waveform, sr = torchaudio.load(audio_path)
    
    checks = {
        'duration_ok': waveform.shape[1] / sr >= 1.0,  # 至少1秒
        'sample_rate_ok': sr >= 16000,  # 采样率足够
        'not_silent': waveform.abs().max() > 0.01,  # 不是静音
        'not_clipped': waveform.abs().max() < 0.99  # 没有削波
    }
    
    return all(checks.values()), checks
```

### 2. 增量学习

```python
# 在线学习新案例
def online_learning(rag_system, new_audio_path, feedback):
    if feedback['correct_diagnosis']:
        # 正确诊断，增强相似案例权重
        rag_system.update_case_weight(feedback['case_id'], weight=1.1)
    else:
        # 错误诊断，添加新的正确案例
        rag_system.add_machine_audio(
            audio_path=new_audio_path,
            machine_type=feedback['correct_machine_type'],
            anomaly_type=feedback['correct_anomaly_type'],
            severity=feedback['correct_severity'],
            description=feedback['description']
        )
```

### 3. 模型微调

```python
# 领域特定微调
def fine_tune_clap(rag_system, training_data):
    from transformers import Trainer, TrainingArguments
    
    # 准备训练数据
    train_dataset = prepare_audio_text_pairs(training_data)
    
    # 训练参数
    training_args = TrainingArguments(
        output_dir='./fine_tuned_clap',
        num_train_epochs=3,
        per_device_train_batch_size=4,
        learning_rate=1e-5,
        warmup_steps=100,
        logging_steps=10,
    )
    
    # 训练器
    trainer = Trainer(
        model=rag_system.model,
        args=training_args,
        train_dataset=train_dataset,
    )
    
    # 开始微调
    trainer.train()
    trainer.save_model()
```

## 🎉 总结

机器异常音频RAG系统为工业设备维护提供了一个强大的智能诊断工具。通过结合先进的音频AI技术和检索增强生成方法，系统能够：

1. **快速诊断**：秒级响应异常音频诊断
2. **知识积累**：持续学习和积累异常案例
3. **智能建议**：基于历史经验提供维护建议
4. **降低成本**：减少设备故障停机时间

### 下一步发展方向

- **多模态融合**：结合振动、温度等传感器数据
- **实时监控**：集成到设备监控系统
- **预测维护**：从异常检测扩展到故障预测
- **知识图谱**：构建设备-异常-解决方案知识图谱

---

**🔧 开始使用**：按照本指南的步骤，你可以快速搭建自己的机器异常音频RAG系统！

---

> **License notice (2026-12-20):** this repository is licensed under the **MIT + NO CLAUDE License (MITNC-1.0)** — see [LICENSE](LICENSE). It supersedes earlier license statements in this README. Third-party components keep their original licenses. Upstream license: https://github.com/the-shop/mitnc
