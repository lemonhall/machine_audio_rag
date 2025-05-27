"""
机器异常音频RAG系统演示脚本
展示完整的数据收集、训练、检索和诊断流程
"""

import os
import json
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# 模拟导入（实际使用时取消注释）
# from machine_audio_rag import MachineAudioRAG
# from audio_data_manager import AudioDataManager

def simulate_machine_audio_rag():
    """模拟机器异常音频RAG系统功能"""
    
    print("🏭 机器异常音频RAG系统演示")
    print("=" * 50)
    
    # 1. 系统初始化
    print("\n📋 1. 系统初始化")
    print("✅ 加载CLAP模型 (laion/clap-htsat-unfused)")
    print("✅ 初始化ChromaDB向量数据库")
    print("✅ 创建音频数据管理器")
    
    # 2. 数据收集演示
    print("\n📊 2. 数据收集演示")
    
    # 模拟音频数据
    sample_data = [
        {
            'audio_path': 'samples/motor_bearing_wear_001.wav',
            'machine_type': '电机',
            'anomaly_type': '轴承磨损',
            'severity': '中等',
            'description': '电机轴承出现磨损，运行时有明显的摩擦声音',
            'metadata': {'rpm': 1500, 'power_kw': 5, 'location': '车间A'}
        },
        {
            'audio_path': 'samples/pump_cavitation_001.wav',
            'machine_type': '水泵',
            'anomaly_type': '气蚀',
            'severity': '严重',
            'description': '水泵出现气蚀现象，有明显的爆裂声',
            'metadata': {'flow_rate_lpm': 100, 'pressure_bar': 2.5, 'location': '车间B'}
        },
        {
            'audio_path': 'samples/fan_imbalance_001.wav',
            'machine_type': '风机',
            'anomaly_type': '不平衡',
            'severity': '轻微',
            'description': '风机叶轮不平衡，产生周期性振动',
            'metadata': {'rpm': 2900, 'power_kw': 15, 'location': '车间C'}
        },
        {
            'audio_path': 'samples/compressor_loose_001.wav',
            'machine_type': '压缩机',
            'anomaly_type': '松动',
            'severity': '中等',
            'description': '压缩机底座螺栓松动，运行时有撞击声',
            'metadata': {'pressure_bar': 8, 'power_kw': 20, 'location': '车间D'}
        },
        {
            'audio_path': 'samples/gearbox_wear_001.wav',
            'machine_type': '齿轮箱',
            'anomaly_type': '齿轮磨损',
            'severity': '严重',
            'description': '齿轮箱内部齿轮磨损严重，有明显的金属摩擦声',
            'metadata': {'ratio': '1:10', 'power_kw': 30, 'location': '车间E'}
        }
    ]
    
    print(f"📁 收集到 {len(sample_data)} 个音频样本:")
    for i, data in enumerate(sample_data, 1):
        print(f"  {i}. {data['machine_type']} - {data['anomaly_type']} ({data['severity']})")
    
    # 3. 特征提取演示
    print("\n🔬 3. 音频特征提取")
    print("🎵 预处理音频: 重采样到48kHz, 分割为3秒片段")
    print("🧠 CLAP特征提取: 每个片段 → 512维embedding向量")
    print("💾 向量存储: 保存到ChromaDB集合")
    
    # 模拟特征提取结果
    feature_stats = {
        'total_segments': 45,
        'avg_segments_per_file': 9,
        'embedding_dimension': 512,
        'storage_size_mb': 2.3
    }
    
    print(f"📈 特征提取统计:")
    print(f"  • 总音频片段: {feature_stats['total_segments']}")
    print(f"  • 平均每文件片段数: {feature_stats['avg_segments_per_file']}")
    print(f"  • 特征向量维度: {feature_stats['embedding_dimension']}")
    print(f"  • 存储大小: {feature_stats['storage_size_mb']} MB")
    
    # 4. 检索功能演示
    print("\n🔍 4. 检索功能演示")
    
    # 4.1 文本查询
    print("\n📝 4.1 文本语义检索")
    text_queries = [
        "电机轴承磨损的声音",
        "水泵异常噪音",
        "严重的机械故障声音",
        "高频振动噪音"
    ]
    
    for query in text_queries:
        print(f"🔎 查询: '{query}'")
        # 模拟检索结果
        mock_results = simulate_search_results(query, sample_data)
        for i, result in enumerate(mock_results[:2], 1):
            print(f"  {i}. {result['machine_type']} - {result['anomaly_type']} "
                  f"(相似度: {result['similarity']:.3f})")
    
    # 4.2 音频查询
    print("\n🎵 4.2 音频相似性检索")
    query_audio = "unknown_motor_sound.wav"
    print(f"🔎 查询音频: {query_audio}")
    mock_audio_results = simulate_search_results("电机异常", sample_data)
    for i, result in enumerate(mock_audio_results[:3], 1):
        print(f"  {i}. {result['machine_type']} - {result['anomaly_type']} "
              f"(相似度: {result['similarity']:.3f})")
    
    # 4.3 条件过滤
    print("\n🔧 4.3 条件过滤检索")
    print("🔎 查询: 严重程度='严重'")
    severe_cases = [data for data in sample_data if data['severity'] == '严重']
    print(f"  找到 {len(severe_cases)} 个严重异常案例:")
    for case in severe_cases:
        print(f"    • {case['machine_type']}: {case['anomaly_type']}")
    
    # 5. 智能诊断演示
    print("\n🩺 5. 智能异常诊断")
    
    test_audio = "test_pump_sound.wav"
    print(f"🎵 待诊断音频: {test_audio}")
    
    # 模拟诊断过程
    diagnosis_result = simulate_diagnosis(test_audio, sample_data)
    
    print(f"📊 诊断结果:")
    print(f"  🔍 诊断: {diagnosis_result['diagnosis']}")
    print(f"  ⚠️  严重程度: {diagnosis_result['severity']}")
    print(f"  📈 置信度: {diagnosis_result['confidence']:.3f}")
    print(f"  📚 相似案例数: {diagnosis_result['similar_cases']}")
    
    print(f"\n💡 维护建议:")
    for i, rec in enumerate(diagnosis_result['recommendations'], 1):
        print(f"  {i}. {rec}")
    
    print(f"\n📈 异常类型分布:")
    for anomaly, score in diagnosis_result['anomaly_distribution'].items():
        print(f"  • {anomaly}: {score:.3f}")
    
    # 6. 系统统计
    print("\n📊 6. 系统统计信息")
    
    stats = calculate_system_stats(sample_data)
    print(f"📈 数据库统计:")
    print(f"  • 总记录数: {stats['total_records']}")
    print(f"  • 机器类型: {len(stats['machine_types'])} 种")
    print(f"  • 异常类型: {len(stats['anomaly_types'])} 种")
    print(f"  • 严重程度分布: {stats['severity_distribution']}")
    
    # 7. 可视化演示
    print("\n📊 7. 数据可视化")
    create_demo_visualization(sample_data)
    
    # 8. 部署建议
    print("\n🚀 8. 部署建议")
    print("🐳 容器化部署: Docker + GPU支持")
    print("🌐 API服务: FastAPI + 异步处理")
    print("📊 监控: Prometheus + Grafana")
    print("🔄 负载均衡: Nginx + 多实例")
    print("💾 数据备份: 定期备份向量数据库")
    
    print("\n✅ 演示完成！")
    print("🎯 机器异常音频RAG系统已准备就绪")

def simulate_search_results(query, sample_data):
    """模拟检索结果"""
    results = []
    
    # 简单的关键词匹配模拟
    for data in sample_data:
        similarity = 0.5  # 基础相似度
        
        # 关键词匹配加分
        if any(keyword in query for keyword in [data['machine_type'], data['anomaly_type']]):
            similarity += 0.3
        
        if '严重' in query and data['severity'] == '严重':
            similarity += 0.2
        
        # 添加随机噪声
        similarity += np.random.normal(0, 0.1)
        similarity = max(0, min(1, similarity))  # 限制在[0,1]范围
        
        results.append({
            'machine_type': data['machine_type'],
            'anomaly_type': data['anomaly_type'],
            'severity': data['severity'],
            'description': data['description'],
            'similarity': similarity,
            'metadata': data['metadata']
        })
    
    # 按相似度排序
    results.sort(key=lambda x: x['similarity'], reverse=True)
    return results

def simulate_diagnosis(audio_path, sample_data):
    """模拟异常诊断"""
    
    # 模拟诊断逻辑
    anomaly_counts = {}
    severity_counts = {}
    
    # 假设与水泵相关的音频
    for data in sample_data:
        if '水泵' in data['machine_type'] or '泵' in data['machine_type']:
            weight = np.random.uniform(0.7, 0.9)
        else:
            weight = np.random.uniform(0.3, 0.6)
        
        anomaly = data['anomaly_type']
        severity = data['severity']
        
        anomaly_counts[anomaly] = anomaly_counts.get(anomaly, 0) + weight
        severity_counts[severity] = severity_counts.get(severity, 0) + weight
    
    # 最可能的诊断
    most_likely_anomaly = max(anomaly_counts.items(), key=lambda x: x[1])
    most_likely_severity = max(severity_counts.items(), key=lambda x: x[1])
    
    # 置信度
    confidence = most_likely_anomaly[1] / len(sample_data)
    
    # 生成建议
    recommendations = generate_recommendations(most_likely_anomaly[0], most_likely_severity[0])
    
    return {
        'diagnosis': f"水泵 - {most_likely_anomaly[0]}",
        'severity': most_likely_severity[0],
        'confidence': confidence,
        'similar_cases': len([d for d in sample_data if '泵' in d['machine_type']]),
        'recommendations': recommendations,
        'anomaly_distribution': dict(anomaly_counts)
    }

def generate_recommendations(anomaly_type, severity):
    """生成维护建议"""
    base_recommendations = {
        '气蚀': ['检查进水压力', '清理进水滤网', '调整泵的安装高度'],
        '轴承磨损': ['检查轴承润滑', '考虑更换轴承', '检查轴承安装'],
        '不平衡': ['检查叶轮平衡', '清理叶轮积垢', '检查轴的直线度'],
        '松动': ['检查螺栓紧固', '检查基础稳定性', '检查连接件']
    }
    
    recommendations = base_recommendations.get(anomaly_type, ['进行详细检查'])
    
    if severity == '严重':
        recommendations.insert(0, '立即停机检查')
        recommendations.append('联系专业维修人员')
    elif severity == '中等':
        recommendations.append('安排近期维护')
    
    return recommendations

def calculate_system_stats(sample_data):
    """计算系统统计信息"""
    machine_types = set(data['machine_type'] for data in sample_data)
    anomaly_types = set(data['anomaly_type'] for data in sample_data)
    
    severity_dist = {}
    for data in sample_data:
        severity = data['severity']
        severity_dist[severity] = severity_dist.get(severity, 0) + 1
    
    return {
        'total_records': len(sample_data),
        'machine_types': machine_types,
        'anomaly_types': anomaly_types,
        'severity_distribution': severity_dist
    }

def create_demo_visualization(sample_data):
    """创建演示可视化图表"""
    try:
        # 统计数据
        machine_counts = {}
        severity_counts = {}
        
        for data in sample_data:
            machine = data['machine_type']
            severity = data['severity']
            
            machine_counts[machine] = machine_counts.get(machine, 0) + 1
            severity_counts[severity] = severity_counts.get(severity, 0) + 1
        
        # 创建图表
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # 机器类型分布
        ax1.pie(machine_counts.values(), labels=machine_counts.keys(), autopct='%1.1f%%')
        ax1.set_title('机器类型分布')
        
        # 严重程度分布
        colors = {'轻微': 'green', '中等': 'orange', '严重': 'red'}
        bar_colors = [colors.get(k, 'blue') for k in severity_counts.keys()]
        ax2.bar(severity_counts.keys(), severity_counts.values(), color=bar_colors)
        ax2.set_title('严重程度分布')
        ax2.set_ylabel('案例数量')
        
        plt.tight_layout()
        plt.savefig('machine_rag_demo_stats.png', dpi=300, bbox_inches='tight')
        print("📊 统计图表已保存: machine_rag_demo_stats.png")
        
    except Exception as e:
        print(f"⚠️  可视化生成失败: {e}")

def create_requirements_file():
    """创建依赖文件"""
    requirements = """
# 机器异常音频RAG系统依赖

# 核心依赖
torch>=1.12.0
torchaudio>=0.12.0
transformers>=4.20.0
chromadb>=0.4.0

# 音频处理
librosa>=0.9.0
soundfile>=0.10.0

# 数据处理
pandas>=1.5.0
numpy>=1.21.0
scipy>=1.9.0

# 可视化
matplotlib>=3.5.0
seaborn>=0.11.0

# 机器学习
scikit-learn>=1.1.0

# API服务 (可选)
fastapi>=0.85.0
uvicorn>=0.18.0
python-multipart>=0.0.5

# 监控 (可选)
prometheus-client>=0.14.0

# 开发工具 (可选)
jupyter>=1.0.0
ipywidgets>=7.7.0
"""
    
    with open('requirements_machine_rag.txt', 'w', encoding='utf-8') as f:
        f.write(requirements.strip())
    
    print("📋 依赖文件已创建: requirements_machine_rag.txt")

def create_quick_start_guide():
    """创建快速开始指南"""
    guide = """
# 🚀 机器异常音频RAG系统 - 快速开始

## 1. 环境准备

```bash
# 创建虚拟环境
python -m venv machine_rag_env
source machine_rag_env/bin/activate  # Linux/Mac
# machine_rag_env\\Scripts\\activate  # Windows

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
"""
    
    with open('QUICK_START.md', 'w', encoding='utf-8') as f:
        f.write(guide.strip())
    
    print("📖 快速开始指南已创建: QUICK_START.md")

if __name__ == "__main__":
    # 运行演示
    simulate_machine_audio_rag()
    
    # 创建辅助文件
    print("\n📁 创建辅助文件...")
    create_requirements_file()
    create_quick_start_guide()
    
    print("\n🎉 演示和文档生成完成！")
    print("📚 查看完整指南: MACHINE_AUDIO_RAG_GUIDE.md")
    print("🚀 快速开始: QUICK_START.md") 