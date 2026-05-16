"""
股票数据提供者 - 使用 baostock 获取数据，本地CSV作为二级缓存
数据获取优先级：内存缓存(5分钟) > 本地CSV文件 > baostock查询
获取成功后同时更新内存缓存和本地CSV文件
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
    """股票数据提供者 - 缓存(5分钟) > 本地CSV > baostock，同时写入缓存和CSV"""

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

    def _get_csv_filename(self, symbol: str, period: str) -> str:
        """生成CSV文件名，格式: 股票代码_日期_周期"""
        today = datetime.now().strftime('%Y-%m-%d')
        return f'{symbol}_{today}_{period}.csv'

    def _get_cached_data(self, symbol: str, period: str) -> Optional[pd.DataFrame]:
        """获取内存缓存数据（5分钟有效）"""
        cache_key = self._get_cache_key(symbol, period)
        if cache_key in self._cache:
            cache_time = self._cache_time.get(cache_key, 0)
            if time.time() - cache_time < self._cache_duration:
                logging.info(f"使用内存缓存数据: {symbol} {period}")
                return self._cache[cache_key].copy()
        return None

    def _set_cached_data(self, symbol: str, period: str, data: pd.DataFrame):
        """设置内存缓存"""
        cache_key = self._get_cache_key(symbol, period)
        self._cache[cache_key] = data.copy()
        self._cache_time[cache_key] = time.time()

    def _save_to_csv(self, symbol: str, period: str, data: pd.DataFrame):
        """保存数据到本地CSV文件"""
        try:
            csv_path = os.path.join(DATA_DIR, self._get_csv_filename(symbol, period))
            data.to_csv(csv_path)
            logging.info(f"数据已保存到本地CSV: {csv_path}")
        except Exception as e:
            logging.warning(f"保存本地CSV失败: {e}")

    def _get_local_csv_data(self, symbol: str, period: str) -> Optional[pd.DataFrame]:
        """
        从本地CSV文件获取数据
        文件名格式: {symbol}_{YYYYMMDD}_{period}.csv
        """
        # 首先尝试新格式文件名
        csv_filename = self._get_csv_filename(symbol, period)
        csv_path = os.path.join(DATA_DIR, csv_filename)

        if not os.path.exists(csv_path):
            # 检查是否存在旧格式的文件（向后兼容）
            old_csv_path = os.path.join(DATA_DIR, f'{symbol}_{period}.csv')
            if os.path.exists(old_csv_path):
                csv_path = old_csv_path
            else:
                return None

        try:
            df = pd.read_csv(csv_path)
            df['date'] = pd.to_datetime(df['date'])
            df.set_index('date', inplace=True)

            # 转换数据类型
            for col in ['Open', 'High', 'Low', 'Close', 'Volume', 'Amount']:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')

            logging.info(f"从本地CSV加载 {symbol} {period} 数据: {len(df)} 条")
            return df
        except Exception as e:
            logging.warning(f"读取本地CSV失败: {e}")
            return None

    def _is_csv_valid_today(self, symbol: str, period: str) -> bool:
        """
        检查本地CSV文件是否有效（同一只股票、同一天、同一时间跨度）
        CSV文件名格式: {symbol}_{YYYY-MM-DD}_{period}.csv
        """
        # 生成今天应有的文件名
        today = datetime.now().strftime('%Y-%m-%d')
        expected_filename = f'{symbol}_{today}_{period}.csv'
        csv_path = os.path.join(DATA_DIR, expected_filename)

        if os.path.exists(csv_path):
            return True

        # 检查是否存在旧格式的文件（向后兼容）
        old_csv_path = os.path.join(DATA_DIR, f'{symbol}_{period}.csv')
        if os.path.exists(old_csv_path):
            # 检查旧文件是否是今天的数据（通过修改时间）
            file_mtime = datetime.fromtimestamp(os.path.getmtime(old_csv_path))
            if file_mtime.strftime('%Y-%m-%d') == today:
                return True

        return False

    def get_stock_data(self, symbol: str, period: str = "1y") -> pd.DataFrame:
        """
        获取股票数据
        优先级: 内存缓存(5分钟) > 本地CSV(同一天) > baostock查询

        Args:
            symbol: 股票代码 (如 '000001', '600519')
            period: 数据周期 (1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, max)

        Returns:
            股票数据 DataFrame

        Raises:
            Exception: 当所有数据源都失败时抛出异常
        """
        # 1. 检查内存缓存（5分钟）
        cached_data = self._get_cached_data(symbol, period)
        if cached_data is not None:
            return cached_data

        # 2. 检查本地CSV（同一天的数据）
        try:
            if self._is_csv_valid_today(symbol, period):
                data = self._get_local_csv_data(symbol, period)
                if data is not None and not data.empty:
                    logging.info(f"使用本地CSV数据(今天): {symbol} {period}")
                    # 更新内存缓存
                    self._set_cached_data(symbol, period, data)
                    return data
        except Exception as e:
            logging.debug(f"本地CSV获取失败: {e}")

        # 3. 从baostock获取（如果本地CSV不是今天的数据或不存在）
        if not BAOSTOCK_AVAILABLE:
            raise Exception("baostock 未安装，无法获取数据")

        baostock_symbol = self._convert_to_baostock_symbol(symbol)
        last_error = None

        for attempt in range(3):
            try:
                data = self._get_baostock_data(baostock_symbol, period)
                if data is not None and not data.empty:
                    # 更新内存缓存和本地CSV
                    self._set_cached_data(symbol, period, data)
                    self._save_to_csv(symbol, period, data)
                    return data
            except Exception as e:
                last_error = e
                logging.warning(f"baostock 获取数据失败 (尝试 {attempt + 1}/3): {str(e)}")
                if attempt < 2:
                    if self._relogin():
                        time.sleep(2)
                        continue

        # 所有数据源都失败，抛出异常
        raise Exception(f"无法获取股票 {symbol} ({period}) 的数据: {last_error}")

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
