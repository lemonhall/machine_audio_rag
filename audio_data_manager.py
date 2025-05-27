"""
机器异常音频数据收集和管理工具
支持批量导入、数据验证、标注管理等功能
"""

import os
import json
import pandas as pd
from pathlib import Path
import torchaudio
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional
import librosa
import numpy as np
from datetime import datetime
import shutil

class AudioDataManager:
    def __init__(self, data_root: str = "./machine_audio_data"):
        """
        初始化音频数据管理器
        
        Args:
            data_root: 数据根目录
        """
        self.data_root = Path(data_root)
        self.data_root.mkdir(exist_ok=True)
        
        # 创建目录结构
        self.raw_dir = self.data_root / "raw"
        self.processed_dir = self.data_root / "processed"
        self.metadata_dir = self.data_root / "metadata"
        
        for dir_path in [self.raw_dir, self.processed_dir, self.metadata_dir]:
            dir_path.mkdir(exist_ok=True)
        
        # 元数据文件
        self.metadata_file = self.metadata_dir / "audio_metadata.json"
        self.load_metadata()
    
    def load_metadata(self):
        """加载元数据"""
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r', encoding='utf-8') as f:
                self.metadata = json.load(f)
        else:
            self.metadata = {
                'files': {},
                'statistics': {},
                'last_updated': None
            }
    
    def save_metadata(self):
        """保存元数据"""
        self.metadata['last_updated'] = datetime.now().isoformat()
        with open(self.metadata_file, 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)
    
    def add_audio_file(self, 
                      audio_path: str,
                      machine_type: str,
                      anomaly_type: str,
                      severity: str,
                      description: str,
                      copy_file: bool = True,
                      **kwargs) -> str:
        """
        添加音频文件到数据库
        
        Args:
            audio_path: 原始音频文件路径
            machine_type: 机器类型
            anomaly_type: 异常类型
            severity: 严重程度
            description: 描述
            copy_file: 是否复制文件到数据目录
            **kwargs: 其他元数据
            
        Returns:
            文件ID
        """
        audio_path = Path(audio_path)
        
        if not audio_path.exists():
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")
        
        # 生成文件ID
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        file_id = f"{machine_type}_{anomaly_type}_{timestamp}"
        
        # 目标路径
        target_dir = self.raw_dir / machine_type / anomaly_type
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / f"{file_id}{audio_path.suffix}"
        
        # 复制文件
        if copy_file:
            shutil.copy2(audio_path, target_path)
            stored_path = str(target_path.relative_to(self.data_root))
        else:
            stored_path = str(audio_path)
        
        # 分析音频特征
        audio_info = self.analyze_audio(target_path if copy_file else audio_path)
        
        # 保存元数据
        self.metadata['files'][file_id] = {
            'file_path': stored_path,
            'original_path': str(audio_path),
            'machine_type': machine_type,
            'anomaly_type': anomaly_type,
            'severity': severity,
            'description': description,
            'timestamp': datetime.now().isoformat(),
            'audio_info': audio_info,
            **kwargs
        }
        
        self.save_metadata()
        print(f"成功添加音频文件: {file_id}")
        return file_id
    
    def analyze_audio(self, audio_path: Path) -> Dict:
        """
        分析音频文件基本信息
        
        Args:
            audio_path: 音频文件路径
            
        Returns:
            音频信息字典
        """
        try:
            # 使用torchaudio加载
            waveform, sample_rate = torchaudio.load(audio_path)
            
            # 基本信息
            duration = waveform.shape[1] / sample_rate
            channels = waveform.shape[0]
            
            # 转为numpy进行分析
            audio_np = waveform.numpy()
            if channels > 1:
                audio_np = audio_np.mean(axis=0)
            else:
                audio_np = audio_np[0]
            
            # 统计特征
            rms_energy = np.sqrt(np.mean(audio_np**2))
            zero_crossing_rate = np.mean(librosa.feature.zero_crossing_rate(audio_np))
            
            # 频谱特征
            spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=audio_np, sr=sample_rate))
            spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=audio_np, sr=sample_rate))
            
            return {
                'duration': float(duration),
                'sample_rate': int(sample_rate),
                'channels': int(channels),
                'file_size': int(audio_path.stat().st_size),
                'rms_energy': float(rms_energy),
                'zero_crossing_rate': float(zero_crossing_rate),
                'spectral_centroid': float(spectral_centroid),
                'spectral_bandwidth': float(spectral_bandwidth)
            }
            
        except Exception as e:
            print(f"音频分析失败: {e}")
            return {'error': str(e)}
    
    def batch_import(self, import_config: str):
        """
        批量导入音频文件
        
        Args:
            import_config: 导入配置文件路径（CSV或JSON）
        """
        config_path = Path(import_config)
        
        if config_path.suffix.lower() == '.csv':
            df = pd.read_csv(config_path)
            
            required_columns = ['audio_path', 'machine_type', 'anomaly_type', 'severity', 'description']
            if not all(col in df.columns for col in required_columns):
                raise ValueError(f"CSV文件必须包含列: {required_columns}")
            
            for _, row in df.iterrows():
                try:
                    # 提取其他列作为额外元数据
                    extra_metadata = {k: v for k, v in row.items() 
                                    if k not in required_columns and pd.notna(v)}
                    
                    self.add_audio_file(
                        audio_path=row['audio_path'],
                        machine_type=row['machine_type'],
                        anomaly_type=row['anomaly_type'],
                        severity=row['severity'],
                        description=row['description'],
                        **extra_metadata
                    )
                except Exception as e:
                    print(f"导入失败 {row['audio_path']}: {e}")
        
        elif config_path.suffix.lower() == '.json':
            with open(config_path, 'r', encoding='utf-8') as f:
                config_data = json.load(f)
            
            for item in config_data:
                try:
                    self.add_audio_file(**item)
                except Exception as e:
                    print(f"导入失败 {item.get('audio_path', 'Unknown')}: {e}")
    
    def get_statistics(self) -> Dict:
        """获取数据统计信息"""
        if not self.metadata['files']:
            return {'total_files': 0}
        
        files = self.metadata['files']
        
        # 基本统计
        total_files = len(files)
        total_duration = sum(f['audio_info'].get('duration', 0) for f in files.values())
        total_size = sum(f['audio_info'].get('file_size', 0) for f in files.values())
        
        # 分类统计
        machine_types = {}
        anomaly_types = {}
        severities = {}
        
        for file_info in files.values():
            machine = file_info['machine_type']
            anomaly = file_info['anomaly_type']
            severity = file_info['severity']
            
            machine_types[machine] = machine_types.get(machine, 0) + 1
            anomaly_types[anomaly] = anomaly_types.get(anomaly, 0) + 1
            severities[severity] = severities.get(severity, 0) + 1
        
        # 音频特征统计
        durations = [f['audio_info'].get('duration', 0) for f in files.values()]
        sample_rates = [f['audio_info'].get('sample_rate', 0) for f in files.values()]
        
        return {
            'total_files': total_files,
            'total_duration_hours': total_duration / 3600,
            'total_size_mb': total_size / (1024 * 1024),
            'avg_duration': np.mean(durations),
            'machine_types': dict(machine_types),
            'anomaly_types': dict(anomaly_types),
            'severities': dict(severities),
            'sample_rates': list(set(sample_rates)),
            'duration_range': [min(durations), max(durations)] if durations else [0, 0]
        }
    
    def visualize_statistics(self, save_path: Optional[str] = None):
        """可视化数据统计"""
        stats = self.get_statistics()
        
        if stats['total_files'] == 0:
            print("没有数据可视化")
            return
        
        # 创建子图
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('机器异常音频数据统计', fontsize=16, fontweight='bold')
        
        # 机器类型分布
        machine_data = stats['machine_types']
        axes[0, 0].pie(machine_data.values(), labels=machine_data.keys(), autopct='%1.1f%%')
        axes[0, 0].set_title('机器类型分布')
        
        # 异常类型分布
        anomaly_data = stats['anomaly_types']
        axes[0, 1].bar(anomaly_data.keys(), anomaly_data.values())
        axes[0, 1].set_title('异常类型分布')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 严重程度分布
        severity_data = stats['severities']
        colors = {'轻微': 'green', '中等': 'orange', '严重': 'red'}
        bar_colors = [colors.get(k, 'blue') for k in severity_data.keys()]
        axes[1, 0].bar(severity_data.keys(), severity_data.values(), color=bar_colors)
        axes[1, 0].set_title('严重程度分布')
        
        # 音频时长分布
        files = self.metadata['files']
        durations = [f['audio_info'].get('duration', 0) for f in files.values()]
        axes[1, 1].hist(durations, bins=20, alpha=0.7, edgecolor='black')
        axes[1, 1].set_title('音频时长分布')
        axes[1, 1].set_xlabel('时长 (秒)')
        axes[1, 1].set_ylabel('文件数量')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"统计图表已保存到: {save_path}")
        else:
            plt.show()
    
    def export_for_rag(self, output_file: str):
        """
        导出数据用于RAG系统训练
        
        Args:
            output_file: 输出文件路径
        """
        export_data = []
        
        for file_id, file_info in self.metadata['files'].items():
            # 构建完整路径
            if Path(file_info['file_path']).is_absolute():
                audio_path = file_info['file_path']
            else:
                audio_path = str(self.data_root / file_info['file_path'])
            
            export_data.append({
                'audio_path': audio_path,
                'machine_type': file_info['machine_type'],
                'anomaly_type': file_info['anomaly_type'],
                'severity': file_info['severity'],
                'description': file_info['description'],
                'metadata': {
                    'file_id': file_id,
                    'timestamp': file_info['timestamp'],
                    'audio_info': file_info['audio_info'],
                    **{k: v for k, v in file_info.items() 
                       if k not in ['file_path', 'machine_type', 'anomaly_type', 
                                   'severity', 'description', 'timestamp', 'audio_info']}
                }
            })
        
        # 保存为JSON
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, ensure_ascii=False, indent=2)
        
        print(f"已导出 {len(export_data)} 条记录到: {output_file}")
    
    def validate_data(self) -> Dict:
        """验证数据完整性"""
        issues = {
            'missing_files': [],
            'corrupted_files': [],
            'invalid_metadata': [],
            'duplicate_files': []
        }
        
        file_paths = set()
        
        for file_id, file_info in self.metadata['files'].items():
            # 检查文件是否存在
            if Path(file_info['file_path']).is_absolute():
                file_path = Path(file_info['file_path'])
            else:
                file_path = self.data_root / file_info['file_path']
            
            if not file_path.exists():
                issues['missing_files'].append(file_id)
                continue
            
            # 检查重复文件
            if str(file_path) in file_paths:
                issues['duplicate_files'].append(file_id)
            file_paths.add(str(file_path))
            
            # 检查音频文件是否可读
            try:
                waveform, sample_rate = torchaudio.load(file_path)
            except Exception as e:
                issues['corrupted_files'].append((file_id, str(e)))
            
            # 检查必要元数据
            required_fields = ['machine_type', 'anomaly_type', 'severity', 'description']
            for field in required_fields:
                if not file_info.get(field):
                    issues['invalid_metadata'].append((file_id, f"缺少字段: {field}"))
        
        return issues
    
    def create_sample_config(self, output_path: str):
        """创建示例配置文件"""
        sample_data = [
            {
                'audio_path': '/path/to/motor_bearing_wear_001.wav',
                'machine_type': '电机',
                'anomaly_type': '轴承磨损',
                'severity': '中等',
                'description': '电机轴承出现磨损，运行时有明显的摩擦声音',
                'rpm': 1500,
                'power_kw': 5,
                'location': '车间A',
                'operator': '张三',
                'maintenance_date': '2024-01-15'
            },
            {
                'audio_path': '/path/to/pump_cavitation_001.wav',
                'machine_type': '水泵',
                'anomaly_type': '气蚀',
                'severity': '严重',
                'description': '水泵出现气蚀现象，有明显的爆裂声',
                'flow_rate_lpm': 100,
                'pressure_bar': 2.5,
                'location': '车间B',
                'operator': '李四',
                'maintenance_date': '2024-01-16'
            }
        ]
        
        if output_path.endswith('.json'):
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(sample_data, f, ensure_ascii=False, indent=2)
        elif output_path.endswith('.csv'):
            df = pd.DataFrame(sample_data)
            df.to_csv(output_path, index=False, encoding='utf-8')
        
        print(f"示例配置文件已创建: {output_path}")


def demo_data_management():
    """演示数据管理功能"""
    
    # 初始化数据管理器
    data_manager = AudioDataManager("./demo_machine_audio_data")
    
    print("=== 机器异常音频数据管理演示 ===")
    
    # 创建示例配置文件
    print("\n1. 创建示例配置文件")
    data_manager.create_sample_config("sample_import_config.json")
    data_manager.create_sample_config("sample_import_config.csv")
    
    # 显示统计信息
    print("\n2. 当前数据统计")
    stats = data_manager.get_statistics()
    print(f"总文件数: {stats['total_files']}")
    
    if stats['total_files'] > 0:
        print(f"总时长: {stats['total_duration_hours']:.2f} 小时")
        print(f"总大小: {stats['total_size_mb']:.2f} MB")
        print("机器类型:", stats['machine_types'])
        print("异常类型:", stats['anomaly_types'])
        
        # 可视化统计
        print("\n3. 生成统计图表")
        data_manager.visualize_statistics("data_statistics.png")
        
        # 数据验证
        print("\n4. 数据验证")
        issues = data_manager.validate_data()
        print(f"缺失文件: {len(issues['missing_files'])}")
        print(f"损坏文件: {len(issues['corrupted_files'])}")
        print(f"无效元数据: {len(issues['invalid_metadata'])}")
        print(f"重复文件: {len(issues['duplicate_files'])}")
        
        # 导出RAG训练数据
        print("\n5. 导出RAG训练数据")
        data_manager.export_for_rag("rag_training_data.json")
    
    print("\n演示完成！")


if __name__ == "__main__":
    demo_data_management() 