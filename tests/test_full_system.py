#!/usr/bin/env python3
"""
完整系统测试 - 从数据获取到音乐创作
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from backend.core.stock_data_provider import stock_provider
from backend.core.analyzer import TechnicalAnalyzer
from backend.core.mapper import MusicMapper

def test_full_system():
    """完整系统测试"""
    print("🎵 股票数据声化音乐创作系统 - 完整测试")
    print("=" * 60)
    
    try:
        # 1. 获取股票数据
        print("📊 步骤1: 获取股票数据")
        symbol = "600519"  # 贵州茅台
        data = stock_provider.get_stock_data(symbol, "1y")
        print(f"   ✅ 成功获取 {symbol} 数据: {len(data)} 条记录")
        print(f"   📈 价格范围: ¥{data['Close'].min():.2f} - ¥{data['Close'].max():.2f}")
        
        # 2. 技术分析
        print("\n🔍 步骤2: 技术分析")
        analyzer = TechnicalAnalyzer()
        analysis_result = analyzer.analyze_stock_data(data)
        print(f"   ✅ 分析完成")
        print(f"   🎼 识别音乐段落: {len(analysis_result['sections'])} 个")
        print(f"   🎵 检测音乐动机: {len(analysis_result['motifs'])} 个")
        print(f"   🎯 关键价位: {len(analysis_result['key_levels']['resistance'])} 个阻力位, {len(analysis_result['key_levels']['support'])} 个支撑位")
        
        # 3. 音乐映射
        print("\n🎼 步骤3: 音乐映射")
        mapper = MusicMapper()
        music_plan = mapper.generate_music_plan(analysis_result)
        print(f"   ✅ 音乐创作计划完成")
        print(f"   🎵 标题: {music_plan['title']}")
        print(f"   🎼 整体情绪: {music_plan['overall_mood']}")
        print(f"   ⏱️ 预计时长: {music_plan['estimated_duration']:.1f} 分钟")
        print(f"   🎭 复杂度: {music_plan['complexity']}")
        
        # 4. 详细展示
        print("\n📋 详细分析结果:")
        print("=" * 40)
        
        # 音乐段落
        print("🎼 音乐结构:")
        for i, section in enumerate(analysis_result['sections'][:5], 1):  # 只显示前5个
            mood_text = {
                'bright': '明亮',
                'tense': '紧张', 
                'melancholy': '忧郁'
            }.get(section.mood, section.mood)
            print(f"   段落{i}: {section.section_type}")
            print(f"          情绪: {mood_text}, 置信度: {section.confidence:.2f}")
        
        # 音乐动机
        if analysis_result['motifs']:
            print("\n🎵 音乐动机:")
            for i, motif in enumerate(analysis_result['motifs'][:3], 1):  # 只显示前3个
                motif_type = {
                    'bullish_motif': '看涨动机',
                    'bearish_motif': '看跌动机'
                }.get(motif.pattern_type, motif.pattern_type)
                print(f"   动机{i}: {motif_type}")
                print(f"          时间: {motif.start_date} 到 {motif.end_date}")
                print(f"          音符: {motif.notes[:5]}{'...' if len(motif.notes) > 5 else ''}")
        
        # 市场情绪
        sentiment = analysis_result['sentiment']
        print(f"\n💭 市场情绪:")
        print(f"   整体情绪: {'积极' if sentiment['overall_sentiment'] > 0 else '消极'} ({sentiment['overall_sentiment']:.3f})")
        print(f"   上涨天数: {sentiment['positive_days']}, 下跌天数: {sentiment['negative_days']}")
        print(f"   趋势一致性: {sentiment['trend_consistency']:.3f}")
        
        # 音乐创作计划详情
        print(f"\n🎼 音乐创作计划详情:")
        for i, section in enumerate(music_plan['structure']['sections'], 1):
            print(f"   段落{i}: {section['type']} - {section['description']}")
            print(f"          音阶: {section['musical_elements']['scale']}")
            print(f"          速度: {section['musical_elements']['tempo']}")
            print(f"          乐器: {', '.join(section['musical_elements']['instruments'])}")
            print(f"          和弦进行: {', '.join(section['musical_elements']['chord_progression'])}")
        
        print("\n🎉 完整系统测试成功!")
        print("=" * 60)
        print("✅ 数据获取: baostock")
        print("✅ 技术分析: TechnicalAnalyzer") 
        print("✅ 音乐映射: MusicMapper")
        print("✅ 整体流程: 完整通过")
        
        return True
        
    except Exception as e:
        print(f"\n❌ 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_full_system()
    sys.exit(0 if success else 1)
