#!/usr/bin/env python3
"""
环境测试脚本 - 验证机器异常音频RAG系统的依赖是否正确安装
"""

import sys
import importlib
from typing import Dict, List, Tuple

def test_import(module_name: str, package_name: str = None) -> Tuple[bool, str]:
    """测试模块导入"""
    try:
        if package_name:
            module = importlib.import_module(module_name, package_name)
        else:
            module = importlib.import_module(module_name)
        
        # 获取版本信息
        version = getattr(module, '__version__', 'Unknown')
        return True, version
    except ImportError as e:
        return False, str(e)

def main():
    """主测试函数"""
    print("🔧 机器异常音频RAG系统 - 环境依赖检查")
    print("=" * 60)
    
    # 核心依赖列表
    dependencies = {
        "深度学习框架": [
            ("torch", "PyTorch"),
            ("torchaudio", "TorchAudio"),
            ("transformers", "Transformers"),
        ],
        "音频处理": [
            ("librosa", "Librosa"),
            ("soundfile", "SoundFile"),
        ],
        "向量数据库": [
            ("chromadb", "ChromaDB"),
        ],
        "数据处理": [
            ("pandas", "Pandas"),
            ("numpy", "NumPy"),
            ("scipy", "SciPy"),
        ],
        "机器学习": [
            ("sklearn", "Scikit-learn"),
        ],
        "可视化": [
            ("matplotlib", "Matplotlib"),
            ("seaborn", "Seaborn"),
        ],
        "API服务": [
            ("fastapi", "FastAPI"),
            ("uvicorn", "Uvicorn"),
        ],
        "工具库": [
            ("pydantic", "Pydantic"),
            ("tqdm", "TQDM"),
            ("requests", "Requests"),
        ]
    }
    
    all_passed = True
    results = {}
    
    for category, modules in dependencies.items():
        print(f"\n📦 {category}:")
        category_results = []
        
        for module_name, display_name in modules:
            success, info = test_import(module_name)
            
            if success:
                print(f"  ✅ {display_name}: v{info}")
                category_results.append((display_name, True, info))
            else:
                print(f"  ❌ {display_name}: {info}")
                category_results.append((display_name, False, info))
                all_passed = False
        
        results[category] = category_results
    
    # 系统信息
    print(f"\n🖥️  系统信息:")
    print(f"  Python版本: {sys.version}")
    print(f"  Python路径: {sys.executable}")
    
    # GPU检查
    print(f"\n🚀 GPU支持检查:")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"  ✅ CUDA可用: {torch.cuda.get_device_name(0)}")
            print(f"  GPU数量: {torch.cuda.device_count()}")
        else:
            print(f"  ⚠️  CUDA不可用，将使用CPU")
    except:
        print(f"  ❌ 无法检查CUDA状态")
    
    # 总结
    print(f"\n📊 检查总结:")
    if all_passed:
        print("  🎉 所有依赖都已正确安装！")
        print("  ✨ 环境配置完成，可以开始使用机器异常音频RAG系统")
    else:
        print("  ⚠️  部分依赖安装失败，请检查上述错误信息")
        print("  💡 建议重新运行: uv sync")
    
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 