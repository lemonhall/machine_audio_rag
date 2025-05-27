"""
机器异常音频RAG系统
支持音频特征提取、向量存储、相似性检索和异常诊断
"""

import numpy as np
import torch
import torchaudio
from transformers import ClapModel, ClapProcessor
import chromadb
from chromadb.config import Settings
import librosa
import json
from datetime import datetime
from typing import List, Dict, Tuple, Optional
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

class MachineAudioRAG:
    def __init__(self, 
                 model_name: str = "laion/clap-htsat-unfused",
                 db_path: str = "./machine_audio_db",
                 collection_name: str = "machine_anomalies"):
        """
        初始化机器异常音频RAG系统
        
        Args:
            model_name: CLAP模型名称
            db_path: 向量数据库路径
            collection_name: 集合名称
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {self.device}")
        
        # 加载CLAP模型
        print("加载CLAP模型...")
        self.model = ClapModel.from_pretrained(model_name).to(self.device)
        self.processor = ClapProcessor.from_pretrained(model_name)
        self.model.eval()
        
        # 初始化向量数据库
        print("初始化向量数据库...")
        self.client = chromadb.PersistentClient(
            path=db_path,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # 创建或获取集合
        try:
            self.collection = self.client.get_collection(collection_name)
            print(f"加载现有集合: {collection_name}")
        except:
            self.collection = self.client.create_collection(
                name=collection_name,
                metadata={"description": "机器异常音频特征库"}
            )
            print(f"创建新集合: {collection_name}")
    
    def preprocess_audio(self, audio_path: str, 
                        segment_duration: float = 3.0,
                        overlap: float = 0.5) -> List[np.ndarray]:
        """
        音频预处理：分割、标准化
        
        Args:
            audio_path: 音频文件路径
            segment_duration: 分割长度（秒）
            overlap: 重叠比例
            
        Returns:
            音频片段列表
        """
        # 加载音频
        waveform, sample_rate = torchaudio.load(audio_path)
        
        # 转为单声道
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        
        # 重采样到48kHz（CLAP要求）
        if sample_rate != 48000:
            resampler = torchaudio.transforms.Resample(sample_rate, 48000)
            waveform = resampler(waveform)
            sample_rate = 48000
        
        # 分割音频
        segment_samples = int(segment_duration * sample_rate)
        hop_samples = int(segment_samples * (1 - overlap))
        
        segments = []
        for start in range(0, waveform.shape[1] - segment_samples + 1, hop_samples):
            segment = waveform[:, start:start + segment_samples]
            segments.append(segment.numpy())
        
        return segments
    
    def extract_audio_features(self, audio_segments: List[np.ndarray]) -> np.ndarray:
        """
        提取音频特征
        
        Args:
            audio_segments: 音频片段列表
            
        Returns:
            特征向量数组 [N, 512]
        """
        features = []
        
        with torch.no_grad():
            for segment in audio_segments:
                # 预处理
                inputs = self.processor(
                    audios=segment,
                    return_tensors="pt",
                    sampling_rate=48000
                )
                
                # 移动到设备
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                # 提取特征
                audio_features = self.model.get_audio_features(**inputs)
                features.append(audio_features.cpu().numpy())
        
        return np.vstack(features)
    
    def extract_text_features(self, text: str) -> np.ndarray:
        """
        提取文本特征（用于查询）
        
        Args:
            text: 查询文本
            
        Returns:
            文本特征向量 [1, 512]
        """
        with torch.no_grad():
            inputs = self.processor(
                text=[text],
                return_tensors="pt"
            )
            
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            text_features = self.model.get_text_features(**inputs)
            
        return text_features.cpu().numpy()
    
    def add_machine_audio(self, 
                         audio_path: str,
                         machine_type: str,
                         anomaly_type: str,
                         severity: str,
                         description: str,
                         metadata: Optional[Dict] = None) -> str:
        """
        添加机器异常音频到RAG库
        
        Args:
            audio_path: 音频文件路径
            machine_type: 机器类型（如：电机、泵、风机等）
            anomaly_type: 异常类型（如：轴承磨损、不平衡、松动等）
            severity: 严重程度（轻微、中等、严重）
            description: 详细描述
            metadata: 额外元数据
            
        Returns:
            记录ID
        """
        print(f"处理音频文件: {audio_path}")
        
        # 预处理音频
        segments = self.preprocess_audio(audio_path)
        print(f"分割为 {len(segments)} 个片段")
        
        # 提取特征
        features = self.extract_audio_features(segments)
        print(f"提取特征维度: {features.shape}")
        
        # 准备元数据
        base_metadata = {
            "audio_path": str(audio_path),
            "machine_type": machine_type,
            "anomaly_type": anomaly_type,
            "severity": severity,
            "description": description,
            "timestamp": datetime.now().isoformat(),
            "num_segments": len(segments)
        }
        
        if metadata:
            base_metadata.update(metadata)
        
        # 存储到向量数据库
        record_id = f"{machine_type}_{anomaly_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # 为每个片段创建ID和元数据
        ids = [f"{record_id}_seg_{i}" for i in range(len(segments))]
        metadatas = []
        documents = []
        
        for i in range(len(segments)):
            seg_metadata = base_metadata.copy()
            seg_metadata["segment_id"] = i
            seg_metadata["record_id"] = record_id
            metadatas.append(seg_metadata)
            
            # 创建文档（用于全文检索）
            doc = f"{machine_type} {anomaly_type} {severity} {description}"
            documents.append(doc)
        
        # 添加到集合
        self.collection.add(
            embeddings=features.tolist(),
            metadatas=metadatas,
            documents=documents,
            ids=ids
        )
        
        print(f"成功添加记录: {record_id}")
        return record_id
    
    def search_by_audio(self, 
                       query_audio_path: str,
                       top_k: int = 5,
                       similarity_threshold: float = 0.7) -> List[Dict]:
        """
        通过音频查询相似异常
        
        Args:
            query_audio_path: 查询音频路径
            top_k: 返回结果数量
            similarity_threshold: 相似度阈值
            
        Returns:
            相似结果列表
        """
        print(f"音频查询: {query_audio_path}")
        
        # 预处理查询音频
        segments = self.preprocess_audio(query_audio_path)
        features = self.extract_audio_features(segments)
        
        # 使用平均特征进行查询
        query_feature = features.mean(axis=0)
        
        # 检索
        results = self.collection.query(
            query_embeddings=[query_feature.tolist()],
            n_results=top_k
        )
        
        return self._format_results(results, similarity_threshold)
    
    def search_by_text(self, 
                      query_text: str,
                      top_k: int = 5,
                      similarity_threshold: float = 0.6) -> List[Dict]:
        """
        通过文本查询相似异常
        
        Args:
            query_text: 查询文本（如："电机轴承磨损的声音"）
            top_k: 返回结果数量
            similarity_threshold: 相似度阈值
            
        Returns:
            相似结果列表
        """
        print(f"文本查询: {query_text}")
        
        # 提取文本特征
        text_features = self.extract_text_features(query_text)
        
        # 检索
        results = self.collection.query(
            query_embeddings=text_features.tolist(),
            n_results=top_k
        )
        
        return self._format_results(results, similarity_threshold)
    
    def search_by_filters(self,
                         machine_type: Optional[str] = None,
                         anomaly_type: Optional[str] = None,
                         severity: Optional[str] = None) -> List[Dict]:
        """
        通过过滤条件查询
        
        Args:
            machine_type: 机器类型
            anomaly_type: 异常类型
            severity: 严重程度
            
        Returns:
            过滤结果列表
        """
        where_clause = {}
        
        if machine_type:
            where_clause["machine_type"] = machine_type
        if anomaly_type:
            where_clause["anomaly_type"] = anomaly_type
        if severity:
            where_clause["severity"] = severity
        
        results = self.collection.get(
            where=where_clause,
            include=["metadatas", "documents"]
        )
        
        return self._format_filter_results(results)
    
    def _format_results(self, results: Dict, threshold: float) -> List[Dict]:
        """格式化检索结果"""
        formatted_results = []
        
        if not results['ids'] or not results['ids'][0]:
            return formatted_results
        
        for i, (id_, metadata, document, distance) in enumerate(zip(
            results['ids'][0],
            results['metadatas'][0],
            results['documents'][0],
            results['distances'][0]
        )):
            similarity = 1 - distance  # 转换为相似度
            
            if similarity >= threshold:
                formatted_results.append({
                    'id': id_,
                    'similarity': similarity,
                    'machine_type': metadata.get('machine_type'),
                    'anomaly_type': metadata.get('anomaly_type'),
                    'severity': metadata.get('severity'),
                    'description': metadata.get('description'),
                    'audio_path': metadata.get('audio_path'),
                    'timestamp': metadata.get('timestamp'),
                    'metadata': metadata
                })
        
        return formatted_results
    
    def _format_filter_results(self, results: Dict) -> List[Dict]:
        """格式化过滤结果"""
        formatted_results = []
        
        if not results['ids']:
            return formatted_results
        
        for i, (id_, metadata, document) in enumerate(zip(
            results['ids'],
            results['metadatas'],
            results['documents']
        )):
            formatted_results.append({
                'id': id_,
                'machine_type': metadata.get('machine_type'),
                'anomaly_type': metadata.get('anomaly_type'),
                'severity': metadata.get('severity'),
                'description': metadata.get('description'),
                'audio_path': metadata.get('audio_path'),
                'timestamp': metadata.get('timestamp'),
                'metadata': metadata
            })
        
        return formatted_results
    
    def diagnose_anomaly(self, audio_path: str) -> Dict:
        """
        异常诊断：综合音频和文本检索结果
        
        Args:
            audio_path: 待诊断音频路径
            
        Returns:
            诊断结果
        """
        print(f"开始异常诊断: {audio_path}")
        
        # 音频相似性检索
        audio_results = self.search_by_audio(audio_path, top_k=10)
        
        if not audio_results:
            return {
                'diagnosis': '未找到相似异常',
                'confidence': 0.0,
                'recommendations': ['建议人工检查', '可能是新型异常']
            }
        
        # 统计分析
        anomaly_counts = {}
        severity_counts = {}
        machine_counts = {}
        
        for result in audio_results:
            anomaly = result['anomaly_type']
            severity = result['severity']
            machine = result['machine_type']
            similarity = result['similarity']
            
            # 加权计数
            anomaly_counts[anomaly] = anomaly_counts.get(anomaly, 0) + similarity
            severity_counts[severity] = severity_counts.get(severity, 0) + similarity
            machine_counts[machine] = machine_counts.get(machine, 0) + similarity
        
        # 最可能的异常类型
        most_likely_anomaly = max(anomaly_counts.items(), key=lambda x: x[1])
        most_likely_severity = max(severity_counts.items(), key=lambda x: x[1])
        most_likely_machine = max(machine_counts.items(), key=lambda x: x[1])
        
        # 计算置信度
        confidence = most_likely_anomaly[1] / len(audio_results)
        
        # 生成建议
        recommendations = self._generate_recommendations(
            most_likely_anomaly[0], 
            most_likely_severity[0],
            confidence
        )
        
        return {
            'diagnosis': f"{most_likely_machine[0]} - {most_likely_anomaly[0]}",
            'severity': most_likely_severity[0],
            'confidence': confidence,
            'similar_cases': len(audio_results),
            'top_matches': audio_results[:3],
            'recommendations': recommendations,
            'anomaly_distribution': dict(anomaly_counts),
            'severity_distribution': dict(severity_counts)
        }
    
    def _generate_recommendations(self, anomaly_type: str, severity: str, confidence: float) -> List[str]:
        """生成维护建议"""
        recommendations = []
        
        # 基于异常类型的建议
        anomaly_recommendations = {
            '轴承磨损': ['检查轴承润滑', '考虑更换轴承', '检查轴承安装'],
            '不平衡': ['检查转子平衡', '检查安装基础', '检查联轴器对中'],
            '松动': ['检查螺栓紧固', '检查基础稳定性', '检查连接件'],
            '齿轮磨损': ['检查齿轮润滑', '检查齿轮啮合', '考虑齿轮更换'],
            '电机故障': ['检查电机绕组', '检查电机轴承', '检查电机冷却']
        }
        
        if anomaly_type in anomaly_recommendations:
            recommendations.extend(anomaly_recommendations[anomaly_type])
        
        # 基于严重程度的建议
        if severity == '严重':
            recommendations.insert(0, '立即停机检查')
            recommendations.append('联系专业维修人员')
        elif severity == '中等':
            recommendations.append('安排近期维护')
            recommendations.append('增加监测频率')
        else:
            recommendations.append('继续监测')
            recommendations.append('记录异常发展趋势')
        
        # 基于置信度的建议
        if confidence < 0.5:
            recommendations.append('建议人工二次确认')
            recommendations.append('可能需要更多样本训练')
        
        return recommendations
    
    def get_statistics(self) -> Dict:
        """获取数据库统计信息"""
        all_data = self.collection.get(include=["metadatas"])
        
        if not all_data['metadatas']:
            return {'total_records': 0}
        
        # 统计各类信息
        machine_types = {}
        anomaly_types = {}
        severities = {}
        
        for metadata in all_data['metadatas']:
            machine = metadata.get('machine_type', 'Unknown')
            anomaly = metadata.get('anomaly_type', 'Unknown')
            severity = metadata.get('severity', 'Unknown')
            
            machine_types[machine] = machine_types.get(machine, 0) + 1
            anomaly_types[anomaly] = anomaly_types.get(anomaly, 0) + 1
            severities[severity] = severities.get(severity, 0) + 1
        
        return {
            'total_records': len(all_data['metadatas']),
            'machine_types': dict(machine_types),
            'anomaly_types': dict(anomaly_types),
            'severities': dict(severities)
        }
    
    def export_database(self, output_path: str):
        """导出数据库为JSON格式"""
        all_data = self.collection.get(include=["metadatas", "documents"])
        
        export_data = {
            'metadata': {
                'export_time': datetime.now().isoformat(),
                'total_records': len(all_data['ids']),
                'collection_name': self.collection.name
            },
            'records': []
        }
        
        for i, (id_, metadata, document) in enumerate(zip(
            all_data['ids'],
            all_data['metadatas'],
            all_data['documents']
        )):
            export_data['records'].append({
                'id': id_,
                'metadata': metadata,
                'document': document
            })
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, ensure_ascii=False, indent=2)
        
        print(f"数据库已导出到: {output_path}")


# 使用示例和测试函数
def demo_usage():
    """演示系统使用方法"""
    
    # 初始化系统
    rag_system = MachineAudioRAG()
    
    # 示例：添加异常音频数据
    print("\n=== 添加异常音频数据 ===")
    
    # 这里需要替换为实际的音频文件路径
    sample_data = [
        {
            'audio_path': 'samples/motor_bearing_wear.wav',
            'machine_type': '电机',
            'anomaly_type': '轴承磨损',
            'severity': '中等',
            'description': '电机轴承出现磨损，运行时有明显的摩擦声音',
            'metadata': {'rpm': 1500, 'power': '5kW', 'location': '车间A'}
        },
        {
            'audio_path': 'samples/pump_cavitation.wav',
            'machine_type': '水泵',
            'anomaly_type': '气蚀',
            'severity': '严重',
            'description': '水泵出现气蚀现象，有明显的爆裂声',
            'metadata': {'flow_rate': '100L/min', 'pressure': '2.5bar', 'location': '车间B'}
        }
    ]
    
    # 注意：实际使用时需要有真实的音频文件
    # for data in sample_data:
    #     try:
    #         record_id = rag_system.add_machine_audio(**data)
    #         print(f"添加成功: {record_id}")
    #     except Exception as e:
    #         print(f"添加失败: {e}")
    
    # 示例：文本查询
    print("\n=== 文本查询示例 ===")
    text_queries = [
        "电机轴承磨损的声音",
        "水泵异常噪音",
        "严重的机械故障声音"
    ]
    
    for query in text_queries:
        print(f"\n查询: {query}")
        results = rag_system.search_by_text(query, top_k=3)
        for i, result in enumerate(results, 1):
            print(f"  {i}. {result['machine_type']} - {result['anomaly_type']} "
                  f"(相似度: {result['similarity']:.3f})")
    
    # 示例：过滤查询
    print("\n=== 过滤查询示例 ===")
    filter_results = rag_system.search_by_filters(
        machine_type="电机",
        severity="严重"
    )
    print(f"找到 {len(filter_results)} 条严重电机异常记录")
    
    # 示例：异常诊断
    print("\n=== 异常诊断示例 ===")
    # diagnosis = rag_system.diagnose_anomaly('test_audio.wav')
    # print(f"诊断结果: {diagnosis['diagnosis']}")
    # print(f"置信度: {diagnosis['confidence']:.3f}")
    # print("建议措施:")
    # for rec in diagnosis['recommendations']:
    #     print(f"  - {rec}")
    
    # 统计信息
    print("\n=== 数据库统计 ===")
    stats = rag_system.get_statistics()
    print(f"总记录数: {stats['total_records']}")
    if stats['total_records'] > 0:
        print("机器类型分布:", stats['machine_types'])
        print("异常类型分布:", stats['anomaly_types'])
        print("严重程度分布:", stats['severities'])


if __name__ == "__main__":
    demo_usage()