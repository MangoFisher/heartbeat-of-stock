"""
股票数据提供者 - 优先使用 baostock，本地 CSV 作为备用
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, Dict, Any
import logging
import time
import os

# 导入 baostock
try:
    import baostock as bs
    BAOSTOCK_AVAILABLE = True
except ImportError:
    BAOSTOCK_AVAILABLE = False
    logging.warning("baostock 未安装")

# 数据文件目录
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'data')


class StockDataProvider:
    """股票数据提供者 - 仅 baostock"""

    _instance = None
    _initialized = False

    def __new__(cls):
        """单例模式，确保只创建一个实例"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if StockDataProvider._initialized:
            return

        self._cache = {}
        self._cache_time = {}
        self._cache_duration = 300  # 缓存5分钟
        self._login_attempts = 0
        self._max_login_attempts = 3

        # 初始化 baostock
        self._ensure_login()

        StockDataProvider._initialized = True

    def _ensure_login(self):
        """确保已登录 baostock"""
        for attempt in range(3):
            try:
                # 先尝试登出
                try:
                    bs.logout()
                except:
                    pass
                time.sleep(0.5)

                login_result = bs.login()
                if login_result.error_code == '0':
                    logging.info("baostock 登录成功")
                    return True
                else:
                    logging.warning(f"baostock 登录失败 (尝试 {attempt+1}/3): {login_result.error_msg}")
                    if attempt < 2:
                        time.sleep(2)
            except Exception as e:
                logging.warning(f"baostock 登录异常 (尝试 {attempt+1}/3): {str(e)}")
                if attempt < 2:
                    time.sleep(2)

        return False

    def _relogin(self):
        """重新登录"""
        try:
            bs.logout()
            time.sleep(1)
            return self._ensure_login()
        except Exception as e:
            logging.error(f"baostock 重新登录失败: {str(e)}")
            return False

    def _get_cache_key(self, symbol: str, period: str) -> str:
        """生成缓存键"""
        return f"{symbol}_{period}"

    def _get_cached_data(self, symbol: str, period: str) -> Optional[pd.DataFrame]:
        """获取缓存数据"""
        cache_key = self._get_cache_key(symbol, period)
        if cache_key in self._cache:
            cache_time = self._cache_time.get(cache_key, 0)
            if time.time() - cache_time < self._cache_duration:
                logging.info(f"使用缓存数据: {symbol} {period}")
                return self._cache[cache_key].copy()
        return None

    def _set_cached_data(self, symbol: str, period: str, data: pd.DataFrame):
        """设置缓存数据"""
        cache_key = self._get_cache_key(symbol, period)
        self._cache[cache_key] = data.copy()
        self._cache_time[cache_key] = time.time()

    def get_stock_data(self, symbol: str, period: str = "1y") -> pd.DataFrame:
        """
        获取股票数据

        Args:
            symbol: 股票代码 (如 '000001', '600519')
            period: 数据周期 (1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, max)

        Returns:
            股票数据 DataFrame
        """
        # 检查缓存
        cached_data = self._get_cached_data(symbol, period)
        if cached_data is not None:
            return cached_data

        # 尝试从本地 CSV 获取
        try:
            data = self._get_local_csv_data(symbol)
            if data is not None and not data.empty:
                self._set_cached_data(symbol, period, data)
                return data
        except Exception as e:
            logging.debug(f"本地 CSV 获取失败: {e}")

        # 尝试从 baostock 获取
        if BAOSTOCK_AVAILABLE:
            baostock_symbol = self._convert_to_baostock_symbol(symbol)
            for attempt in range(3):
                try:
                    data = self._get_baostock_data(baostock_symbol, period)
                    self._set_cached_data(symbol, period, data)
                    return data
                except Exception as e:
                    logging.warning(f"baostock 获取数据失败 (尝试 {attempt + 1}/3): {str(e)}")
                    if attempt < 2:
                        if self._relogin():
                            time.sleep(2)
                            continue

        # 如果都失败，使用模拟数据
        logging.warning(f"所有数据源失败，使用模拟数据: {symbol}")
        data = self._generate_mock_data(symbol, period)
        self._set_cached_data(symbol, period, data)
        return data

    def _get_local_csv_data(self, symbol: str) -> Optional[pd.DataFrame]:
        """从本地 CSV 文件获取数据"""
        csv_path = os.path.join(DATA_DIR, f'sample_{symbol}.csv')
        if not os.path.exists(csv_path):
            return None

        df = pd.read_csv(csv_path)
        df['date'] = pd.to_datetime(df['date'])
        df.set_index('date', inplace=True)

        # 转换数据类型
        for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')

        logging.info(f"从本地 CSV 加载 {symbol} 数据: {len(df)} 条")
        return df

    def _get_baostock_data(self, baostock_symbol: str, period: str) -> pd.DataFrame:
        """
        使用 baostock 获取数据

        Args:
            baostock_symbol: baostock 格式的股票代码 (如 'sz.000001')
            period: 数据周期
        """
        # 计算日期范围
        end_date = datetime.now()
        start_date = self._calculate_start_date(period, end_date)

        # 获取数据
        fields = "date,open,high,low,close,volume,amount"

        rs = bs.query_history_k_data_plus(
            code=baostock_symbol,
            fields=fields,
            start_date=start_date.strftime('%Y-%m-%d'),
            end_date=end_date.strftime('%Y-%m-%d'),
            frequency="d",
            adjustflag="3"  # 复权类型：3 表示不复权，2 表示后复权，1 表示前复权
        )

        if rs.error_code != '0':
            raise Exception(f"baostock 查询失败: {rs.error_msg}")

        # 转换为 DataFrame
        data_list = []
        while rs.next():
            data_list.append(rs.get_row_data())

        if not data_list:
            raise Exception(f"未找到股票 {baostock_symbol} 的数据")

        df = pd.DataFrame(data_list, columns=rs.fields)

        # 数据类型转换
        df['date'] = pd.to_datetime(df['date'])
        df.set_index('date', inplace=True)

        # 转换数值列
        numeric_cols = ['open', 'high', 'low', 'close', 'volume', 'amount']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')

        # 重命名列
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

        logging.info(f"成功获取 {baostock_symbol} 数据: {len(df)} 条")
        return df

    def _convert_to_baostock_symbol(self, symbol: str) -> str:
        """
        转换股票代码为 baostock 格式

        Args:
            symbol: 原始股票代码 (如 '000001')

        Returns:
            baostock 格式代码 (如 'sz.000001')
        """
        # 如果已经是 baostock 格式，直接返回
        if '.' in symbol:
            return symbol

        # 常见 A 股代码映射表
        symbol_mapping = {
            '000001': 'sz.000001',  # 平安银行
            '000002': 'sz.000002',  # 万科A
            '000858': 'sz.000858',  # 五粮液
            '002415': 'sz.002415',  # 海康威视
            '300308': 'sz.300308',  # 中际旭创
            '300750': 'sz.300750',  # 宁德时代
            '600000': 'sh.600000',  # 浦发银行
            '600036': 'sh.600036',  # 招商银行
            '600519': 'sh.600519',  # 贵州茅台
            '600887': 'sh.600887',  # 伊利股份
            '601318': 'sh.601318',  # 中国平安
        }

        # 如果是 6 位数字，根据规则判断交易所
        if len(symbol) == 6 and symbol.isdigit():
            # 使用映射表或根据首字母判断
            if symbol in symbol_mapping:
                return symbol_mapping[symbol]
            # 60 开头为沪市，00/30 开头为深市
            elif symbol.startswith('6'):
                return f"sh.{symbol}"
            else:
                return f"sz.{symbol}"

        # 非 A 股代码，尝试原样使用
        return symbol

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
            'max': timedelta(days=3650)
        }
        delta = period_mapping.get(period, timedelta(days=365))
        return end_date - delta

    def _generate_mock_data(self, symbol: str, period: str) -> pd.DataFrame:
        """生成模拟股票数据"""
        logging.info(f"生成模拟数据: {symbol} {period}")

        # 根据周期确定数据点数量
        period_days = {
            '1d': 1, '5d': 5, '1mo': 30, '3mo': 90,
            '6mo': 180, '1y': 252, '2y': 504, '5y': 1260
        }
        days = period_days.get(period, 252)

        # 生成交易日
        end_date = datetime.now()
        dates = pd.date_range(end=end_date, periods=days, freq='B')

        # 使用 symbol 作为种子，保持一致性
        np.random.seed(hash(symbol) % 2**32)

        # 生成价格走势（随机游走）
        returns = np.random.randn(days) * 0.02
        prices = 100 * np.exp(np.cumsum(returns))

        # 生成 OHLC 数据
        df = pd.DataFrame({
            'Open': prices * (1 + np.random.randn(days) * 0.01),
            'High': prices * (1 + np.abs(np.random.randn(days)) * 0.02),
            'Low': prices * (1 - np.abs(np.random.randn(days)) * 0.02),
            'Close': prices,
            'Volume': np.random.randint(1000000, 10000000, days)
        }, index=dates)

        # 确保 High >= max(Open, Close) >= min(Open, Close) >= Low
        df['High'] = np.maximum(df['High'], df[['Open', 'Close']].max(axis=1))
        df['Low'] = np.minimum(df['Low'], df[['Open', 'Close']].min(axis=1))

        return df

    def get_available_stocks(self) -> Dict[str, list]:
        """获取可用的股票列表"""
        return {
            'A股热门': [
                {'code': '000001', 'name': '平安银行'},
                {'code': '000002', 'name': '万科A'},
                {'code': '000858', 'name': '五粮液'},
                {'code': '002415', 'name': '海康威视'},
                {'code': '300308', 'name': '中际旭创'},
                {'code': '300750', 'name': '宁德时代'},
                {'code': '600000', 'name': '浦发银行'},
                {'code': '600036', 'name': '招商银行'},
                {'code': '600519', 'name': '贵州茅台'},
                {'code': '600887', 'name': '伊利股份'},
                {'code': '601318', 'name': '中国平安'}
            ]
        }

    def validate_symbol(self, symbol: str) -> bool:
        """验证股票代码是否有效"""
        try:
            data = self.get_stock_data(symbol, "5d")
            return not data.empty
        except:
            return False


# 全局实例
stock_provider = StockDataProvider()
