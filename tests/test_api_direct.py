#!/usr/bin/env python3
"""
直接测试API函数
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

async def test_api_direct():
    """直接测试API函数"""
    try:
        from backend.core.stock_data_provider import stock_provider
        from backend.core.analyzer import TechnicalAnalyzer
        from backend.core.mapper import MusicMapper
        
        print("🧪 直接测试API函数")
        print("=" * 40)
        
        # 测试数据获取
        print("📊 测试数据获取...")
        data = stock_provider.get_stock_data("000001", "1y")
        print(f"   ✅ 数据获取成功: {len(data)} 条记录")
        
        # 测试技术分析
        print("🔍 测试技术分析...")
        analyzer = TechnicalAnalyzer()
        analysis_result = analyzer.analyze_stock_data(data)
        print(f"   ✅ 分析成功: {len(analysis_result['sections'])} 个段落")
        
        # 测试音乐映射
        print("🎼 测试音乐映射...")
        mapper = MusicMapper()
        music_plan = mapper.generate_music_plan(analysis_result)
        print(f"   ✅ 映射成功: {music_plan['overall_mood']} 情绪")
        
        # 构建API响应
        api_response = {
            "symbol": "000001",
            "analysis": analysis_result,
            "timestamp": "2026-05-13T11:07:00"
        }
        
        print("\n🎉 API函数测试成功!")
        print(f"   响应结构: {list(api_response.keys())}")
        print(f"   分析结果: {list(analysis_result.keys())}")
        
        return True
        
    except Exception as e:
        print(f"\n❌ 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    import asyncio
    success = asyncio.run(test_api_direct())
    sys.exit(0 if success else 1)
