"""
股票数据提供者 - 支持多种数据源
主要使用baostock获取A股数据，yfinance作为备选
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, Dict, Any
import logging

# 尝试导入baostock
try:
    import baostock as bs
    BAOSTOCK_AVAILABLE = True
    logging.info("baostock导入成功")
except ImportError as e:
    BAOSTOCK_AVAILABLE = False
    logging.warning(f"baostock未安装，导入错误: {e}，将使用yfinance作为数据源")

# 尝试导入yfinance
try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
    logging.info("yfinance导入成功")
except ImportError as e:
    YFINANCE_AVAILABLE = False
    logging.warning(f"yfinance未安装，导入错误: {e}")


class StockDataProvider:
    """股票数据提供者"""
    
    def __init__(self):
        self.baostock_available = BAOSTOCK_AVAILABLE
        self.yfinance_available = YFINANCE_AVAILABLE
        
        # 如果baostock可用，初始化连接
        if self.baostock_available:
            try:
                login_result = bs.login()
                if login_result.error_code != '0':
                    logging.warning(f"baostock登录失败: {login_result.error_msg}")
                    self.baostock_available = False
                else:
                    logging.info("baostock登录成功")
            except Exception as e:
                logging.warning(f"baostock初始化失败: {str(e)}")
                self.baostock_available = False
    
    def get_stock_data(self, symbol: str, period: str = "1y") -> pd.DataFrame:
        """
        获取股票数据
        
        Args:
            symbol: 股票代码
            period: 数据周期
            
        Returns:
            股票数据DataFrame
        """
        # 优先使用baostock
        if self.baostock_available:
            try:
                return self._get_baostock_data(symbol, period)
            except Exception as e:
                logging.warning(f"baostock获取数据失败: {str(e)}，尝试使用yfinance")
        
        # 备选使用yfinance
        if self.yfinance_available:
            try:
                return self._get_yfinance_data(symbol, period)
            except Exception as e:
                logging.error(f"yfinance获取数据失败: {str(e)}")
        
        raise Exception("无法获取股票数据，请检查网络连接和数据源配置")
    
    def _get_baostock_data(self, symbol: str, period: str) -> pd.DataFrame:
        """使用baostock获取A股数据"""
        # 转换股票代码格式
        baostock_symbol = self._convert_to_baostock_symbol(symbol)
        
        # 计算日期范围
        end_date = datetime.now()
        start_date = self._calculate_start_date(period, end_date)
        
        # 获取股票数据
        fields = "date,open,high,low,close,volume,amount"
        
        # 尝试获取数据，如果失败则重新登录
        max_attempts = 2
        for attempt in range(max_attempts):
            try:
                rs = bs.query_history_k_data_plus(
                    code=baostock_symbol,
                    start_date=start_date.strftime('%Y-%m-%d'),
                    end_date=end_date.strftime('%Y-%m-%d'),
                    frequency="d",  # 日线数据
                    fields=fields
                )
                
                if rs.error_code != '0':
                    raise Exception(f"baostock查询失败: {rs.error_msg}")
                
                break  # 成功，跳出重试循环
                
            except Exception as e:
                if attempt < max_attempts - 1:
                    logging.warning(f"baostock查询失败，尝试重新登录: {str(e)}")
                    try:
                        bs.logout()
                        login_result = bs.login()
                        if login_result.error_code != '0':
                            raise Exception(f"baostock重新登录失败: {login_result.error_msg}")
                        logging.info("baostock重新登录成功")
                    except Exception as login_error:
                        logging.error(f"baostock重新登录异常: {str(login_error)}")
                        raise
                else:
                    raise
        
        # 转换为DataFrame
        data_list = []
        while (rs.error_code == '0') & rs.next():
            data_list.append(rs.get_row_data())
        
        if not data_list:
            raise Exception("未找到股票数据")
        
        df = pd.DataFrame(data_list, columns=rs.fields)
        
        # 数据类型转换
        df['date'] = pd.to_datetime(df['date'])
        df.set_index('date', inplace=True)
        
        # 转换数据类型
        for col in ['open', 'high', 'low', 'close']:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        df['volume'] = pd.to_numeric(df['volume'], errors='coerce')
        df['amount'] = pd.to_numeric(df['amount'], errors='coerce')
        
        # 重命名列名以匹配标准格式
        df.rename(columns={
            'open': 'Open',
            'high': 'High', 
            'low': 'Low',
            'close': 'Close',
            'volume': 'Volume',
            'amount': 'Amount'
        }, inplace=True)
        
        # 按日期排序
        df.sort_index(inplace=True)
        
        return df
    
    def _get_yfinance_data(self, symbol: str, period: str) -> pd.DataFrame:
        """使用yfinance获取股票数据"""
        ticker = yf.Ticker(symbol)
        data = ticker.history(period=period)
        
        if data.empty:
            raise Exception(f"未找到股票 {symbol} 的数据")
        
        # 确保列名格式一致
        data.columns = [col.capitalize() for col in data.columns]
        
        return data
    
    def _convert_to_baostock_symbol(self, symbol: str) -> str:
        """转换股票代码为baostock格式"""
        # 如果已经是baostock格式，直接返回
        if '.' in symbol:
            return symbol
        
        # 常见A股代码映射
        symbol_mapping = {
            '000001': 'sz.000001',  # 平安银行
            '000002': 'sz.000002',  # 万科A
            '000858': 'sz.000858',  # 五粮液
            '002415': 'sz.002415',  # 海康威视
            '300750': 'sz.300750',  # 宁德时代
            '600000': 'sh.600000',  # 浦发银行
            '600036': 'sh.600036',  # 招商银行
            '600519': 'sh.600519',  # 贵州茅台
            '600887': 'sh.600887',  # 伊利股份
            '601318': 'sh.601318',  # 中国平安
        }
        
        # 如果是6位数字，尝试映射
        if len(symbol) == 6 and symbol.isdigit():
            return symbol_mapping.get(symbol, f"sh.{symbol}" if symbol.startswith('6') else f"sz.{symbol}")
        
        # 如果是常见美股代码，返回原样（虽然baostock不支持）
        us_stocks = ['AAPL', 'TSLA', 'MSFT', 'GOOGL', 'AMZN', 'META', 'NVDA', 'NFLX']
        if symbol in us_stocks:
            raise Exception(f"baostock不支持美股 {symbol}，请使用A股代码")
        
        # 默认假设为沪市
        return f"sh.{symbol}"
    
    def _calculate_start_date(self, period: str, end_date: datetime) -> datetime:
        """计算开始日期"""
        period_mapping = {
            '1d': timedelta(days=1),
            '5d': timedelta(days=5),
            '1mo': timedelta(days=30),
            '3mo': timedelta(days=90),
            '6mo': timedelta(days=180),
            '1y': timedelta(days=365),
            '2y': timedelta(days=730),
            '5y': timedelta(days=1825),
            'max': timedelta(days=3650)  # 10年
        }
        
        delta = period_mapping.get(period, timedelta(days=365))
        return end_date - delta
    
    def get_available_stocks(self) -> Dict[str, list]:
        """获取可用的股票列表"""
        if self.baostock_available:
            return {
                'A股热门': [
                    {'code': '000001', 'name': '平安银行'},
                    {'code': '000002', 'name': '万科A'},
                    {'code': '000858', 'name': '五粮液'},
                    {'code': '002415', 'name': '海康威视'},
                    {'code': '300750', 'name': '宁德时代'},
                    {'code': '600000', 'name': '浦发银行'},
                    {'code': '600036', 'name': '招商银行'},
                    {'code': '600519', 'name': '贵州茅台'},
                    {'code': '600887', 'name': '伊利股份'},
                    {'code': '601318', 'name': '中国平安'}
                ]
            }
        elif self.yfinance_available:
            return {
                '美股热门': [
                    {'code': 'AAPL', 'name': 'Apple Inc.'},
                    {'code': 'MSFT', 'name': 'Microsoft Corporation'},
                    {'code': 'GOOGL', 'name': 'Alphabet Inc.'},
                    {'code': 'AMZN', 'name': 'Amazon.com Inc.'},
                    {'code': 'TSLA', 'name': 'Tesla Inc.'},
                    {'code': 'META', 'name': 'Meta Platforms Inc.'},
                    {'code': 'NVDA', 'name': 'NVIDIA Corporation'},
                    {'code': 'NFLX', 'name': 'Netflix Inc.'}
                ]
            }
        else:
            return {'error': ['没有可用的数据源']}
    
    def validate_symbol(self, symbol: str) -> bool:
        """验证股票代码是否有效"""
        try:
            # 尝试获取少量数据来验证
            data = self.get_stock_data(symbol, "5d")
            return not data.empty
        except:
            return False
    
    def __del__(self):
        """析构函数，清理资源"""
        if self.baostock_available:
            try:
                bs.logout()
            except:
                pass


# 全局实例
stock_provider = StockDataProvider()
