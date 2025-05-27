# 🚀 机器异常音频RAG系统 - 快速开始

## 1. 环境准备

```bash
# 创建虚拟环境
python -m venv machine_rag_env
source machine_rag_env/bin/activate  # Linux/Mac
# machine_rag_env\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements_machine_rag.txt
```

## 2. 快速使用

```python
from machine_audio_rag import MachineAudioRAG

# 初始化系统
rag = MachineAudioRAG()

# 添加音频数据
rag.add_machine_audio(
    audio_path="motor_sound.wav",
    machine_type="电机",
    anomaly_type="轴承磨损",
    severity="中等",
    description="电机轴承磨损声音"
)

# 文本查询
results = rag.search_by_text("电机异常声音")

# 音频诊断
diagnosis = rag.diagnose_anomaly("unknown_sound.wav")
print(f"诊断: {diagnosis['diagnosis']}")
```

## 3. 数据收集

使用 `AudioDataManager` 进行批量数据管理:

```python
from audio_data_manager import AudioDataManager

manager = AudioDataManager()
manager.batch_import("audio_config.csv")
manager.export_for_rag("training_data.json")
```

## 4. API服务

```bash
python api_server.py
# 访问 http://localhost:8000/docs 查看API文档
```

## 5. 监控部署

```bash
docker-compose up -d
# 访问 http://localhost:9090 查看监控指标
```