#!/usr/bin/env python3
"""
测试baostock数据提供者
"""

import sys
import os

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from backend.core.stock_data_provider import stock_provider

def test_stock_provider():
    """测试股票数据提供者"""
    print("🧪 测试baostock数据提供者")
    print("=" * 50)
    
    try:
        # 测试获取贵州茅台数据
        print("📊 获取贵州茅台(600519)数据...")
        data = stock_provider.get_stock_data("600519", "1y")
        
        print(f"✅ 成功获取数据:")
        print(f"   数据点数: {len(data)}")
        print(f"   时间范围: {data.index[0]} 到 {data.index[-1]}")
        print(f"   价格范围: {data['Close'].min():.2f} - {data['Close'].max():.2f}")
        print(f"   成交量范围: {data['Volume'].min()} - {data['Volume'].max()}")
        
        # 显示前5行数据
        print("\n📈 前5行数据:")
        print(data.head())
        
        # 测试验证功能
        print("\n🔍 测试股票代码验证...")
        valid = stock_provider.validate_symbol("600519")
        print(f"   600519 验证结果: {'✅ 有效' if valid else '❌ 无效'}")
        
        invalid = stock_provider.validate_symbol("INVALID")
        print(f"   INVALID 验证结果: {'✅ 有效' if invalid else '❌ 无效'}")
        
        # 显示可用股票
        print("\n📋 可用股票列表:")
        available = stock_provider.get_available_stocks()
        for category, stocks in available.items():
            print(f"   {category}:")
            for stock in stocks:
                if isinstance(stock, dict):
                    print(f"     {stock['code']} - {stock['name']}")
                else:
                    print(f"     {stock}")
        
        print("\n🎉 baostock测试成功!")
        return True
        
    except Exception as e:
        print(f"\n❌ 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_stock_provider()
    sys.exit(0 if success else 1)
