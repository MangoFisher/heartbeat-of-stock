"""
技术分析模块 - 负责股票数据的音乐结构分析
识别乐章化分段、动机、关键支撑阻力位等
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import logging

@dataclass
class MusicSection:
    """音乐段落数据结构"""
    section_type: str  # 'A', 'B', 'A_prime'
    mood: str         # 'bright', 'tense', 'melancholy'
    start_date: datetime
    end_date: datetime
    confidence: float  # 识别置信度
    characteristics: Dict[str, Any]


@dataclass
class Motif:
    """音乐动机数据结构"""
    pattern_type: str  # 'bullish_motif', 'bearish_motif', 'consolidation'
    start_date: datetime
    end_date: datetime
    notes: List[int]   # MIDI音符序列
    confidence: float


@dataclass
class MusicEvent:
    """音乐事件 - 在作曲时触发特定音乐效果"""
    event_type: str  # 'golden_cross', 'death_cross', 'breakout', 'breakdown',
                     # 'volume_spike', 'new_high', 'new_low'
    date: datetime
    price: float
    intensity: float  # 0-1，事件强度
    description: str


class TechnicalAnalyzer:
    """技术分析器 - 识别股票数据中的音乐结构"""
    
    def __init__(self):
        self.trend_threshold = 0.02  # 2%趋势阈值
        self.volatility_window = 20  # 波动率计算窗口
        self.volume_spike_threshold = 2.0  # 成交量异常倍数
        
    def analyze_stock_data(self, df: pd.DataFrame, sanitize: bool = True) -> Dict[str, any]:
        """
        分析股票数据，返回完整的音乐结构分析
        
        Args:
            df: 股票数据DataFrame，必须包含OHLCV字段
            sanitize: 是否清理NaN值（默认True，用于API返回；False用于内部作曲）
            
        Returns:
            包含乐章分段、动机、关键点等的分析结果
        """
        # 数据预处理
        df = self._preprocess_data(df)

        # 识别乐章分段
        sections = self._identify_sections(df)

        # 检测音乐动机
        motifs = self._detect_motifs(df)

        # 计算关键支撑阻力位
        key_levels = self._calculate_key_levels(df)

        # 检测关键事件
        events = self._detect_events(df, key_levels)

        # 分析市场情绪
        sentiment_analysis = self._analyze_sentiment(df)

        result = {
            'sections': sections,
            'motifs': motifs,
            'key_levels': key_levels,
            'events': events,
            'sentiment': sentiment_analysis,
            'technical_indicators': self._calculate_indicators(df)
        }
        
        # 递归清理所有NaN值（仅用于API返回）
        if sanitize:
            return self._sanitize_result(result)
        return result
    
    def _sanitize_result(self, obj):
        """递归清理结果中的NaN值，转换日期时间为字符串"""
        if isinstance(obj, dict):
            return {k: self._sanitize_result(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._sanitize_result(item) for item in obj]
        elif isinstance(obj, float):
            return None if pd.isna(obj) or obj == float('inf') or obj == float('-inf') else obj
        elif isinstance(obj, datetime):
            return obj.strftime('%Y-%m-%d')
        elif hasattr(obj, '__dict__') and not isinstance(obj, (str, int, bool)):
            # 处理dataclass，但跳过基本类型和pandas/numpy类型
            return self._sanitize_result(obj.__dict__)
        else:
            return obj
    
    def _preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """数据预处理"""
        # 确保数据按日期排序
        df = df.sort_index()
        
        # 计算基础指标
        df['returns'] = df['Close'].pct_change()
        df['ma5'] = df['Close'].rolling(window=5).mean()
        df['ma20'] = df['Close'].rolling(window=20).mean()
        df['ma120'] = df['Close'].rolling(window=120).mean()
        
        # 计算波动率
        df['volatility'] = df['returns'].rolling(window=self.volatility_window).std()
        
        # 计算成交量相对水平
        df['volume_ma'] = df['Volume'].rolling(window=20).mean()
        df['volume_ratio'] = df['Volume'] / df['volume_ma']
        
        return df
    
    def _identify_sections(self, df: pd.DataFrame) -> List[MusicSection]:
        """
        识别音乐段落 (A段、B段、A'段)
        使用三部分结构（呈示部-发展部-再现部），基于趋势变化识别边界
        """
        sections = []

        if len(df) < 15:  # 数据不足（考虑rolling窗口预热需求）
            return sections

        # 计算趋势强度
        df['trend_strength'] = self._calculate_trend_strength(df)

        # 计算波动率水平
        volatility_avg = df['volatility'].mean()
        df['volatility_regime'] = df['volatility'] > volatility_avg * 1.5

        # 对趋势强度进行长窗口平滑（30日），获得稳定的趋势信号
        df['trend_smooth'] = df['trend_strength'].rolling(window=30, center=True, min_periods=1).mean()
        df['trend_smooth'] = df['trend_smooth'].ffill().bfill()

        # 找到趋势方向发生显著变化的位置作为段落边界
        boundary_indices = self._find_trend_boundaries(df)
        boundary_indices = [0] + boundary_indices + [len(df) - 1]

        # 确保至少有3个段落（如果自然边界不足，按时间均分）
        forced_split = len(boundary_indices) < 4
        if forced_split:
            n = len(df)
            boundary_indices = sorted(set([0, n // 3, 2 * n // 3, n - 1]))

        # 使用边界创建段落
        raw_sections = []
        for k in range(len(boundary_indices) - 1):
            start_idx = boundary_indices[k]
            end_idx = boundary_indices[k + 1]

            section_data = df.iloc[start_idx:end_idx + 1]
            if len(section_data) < 5:
                continue

            start_date = df.index[start_idx]
            end_date = df.index[end_idx]

            if forced_split:
                # 强制分配 A-B-A' 结构
                if k == 0:
                    section_type = 'A'
                elif k == len(boundary_indices) - 2:
                    section_type = 'A_prime'
                else:
                    section_type = 'B'
            else:
                # 基于段内数据的特征分配 section_type
                avg_trend = section_data['trend_smooth'].mean()
                avg_vol = section_data['volatility_regime'].mean()

                if avg_vol > 0.5:
                    section_type = 'B'
                elif avg_trend > 0.2:
                    section_type = 'A'
                elif avg_trend < -0.2:
                    section_type = 'A_prime'
                else:
                    section_type = 'B'

            section = self._create_section_by_type(
                section_type, start_date, end_date, df
            )
            if section:
                raw_sections.append(section)

        # 智能合并：保留至少3个不同类型段落
        sections = self._merge_into_sonata_structure(raw_sections, df)

        return sections

    def _find_trend_boundaries(self, df: pd.DataFrame) -> List[int]:
        """找到趋势方向发生显著变化的索引位置"""
        boundaries = []
        trend = df['trend_smooth'].values
        n = len(trend)

        if n < 30:
            return boundaries

        # 1. 找到趋势穿越零轴的位置（主要方向变化）
        zero_cross = []
        for i in range(1, n):
            if (trend[i-1] < 0 and trend[i] >= 0) or (trend[i-1] >= 0 and trend[i] < 0):
                zero_cross.append(i)

        # 2. 找到波动率突然升高的位置（B段候选）
        vol = df['volatility'].fillna(0).values
        vol_spike = []
        for i in range(5, n - 5):
            local_vol = vol[i-5:i+5].mean()
            global_vol = vol.mean()
            if local_vol > global_vol * 1.8:
                vol_spike.append(i)

        # 合并两种边界
        all_candidates = list(set(zero_cross + vol_spike))
        all_candidates.sort()

        # 过滤：只保留间隔足够大的边界（至少25天）
        filtered = []
        last_boundary = -25
        for idx in all_candidates:
            if idx - last_boundary >= 25:
                filtered.append(idx)
                last_boundary = idx

        # 如果边界太少（少于1个），按时间均分
        if len(filtered) < 1:
            filtered = [n // 3, 2 * n // 3]
        elif len(filtered) < 2:
            # 补充分割点
            mid = n // 2
            if abs(mid - filtered[0]) > 25:
                filtered.append(mid)
            filtered.sort()

        # 限制最多4个边界（产生最多5个段落）
        if len(filtered) > 4:
            filtered = sorted(filtered[:4])

        return sorted(filtered)

    def _create_section_by_type(self, section_type: str, start_date, end_date, df) -> Optional[MusicSection]:
        """根据类型创建音乐段落"""
        section_data = df.loc[start_date:end_date]

        if len(section_data) < 5:
            return None

        mood = self._determine_mood(section_type, section_data)
        confidence = self._calculate_section_confidence(section_type, section_data)
        characteristics = self._extract_section_characteristics(section_data)

        return MusicSection(
            section_type=section_type,
            mood=mood,
            start_date=start_date,
            end_date=end_date,
            confidence=confidence,
            characteristics=characteristics
        )

    def _merge_adjacent_similar(self, sections: List[MusicSection], df: pd.DataFrame) -> List[MusicSection]:
        """合并相同类型的相邻段落"""
        if len(sections) <= 1:
            return sections

        merged = [sections[0]]
        for i in range(1, len(sections)):
            prev = merged[-1]
            curr = sections[i]

            # 同一类型合并
            if prev.section_type == curr.section_type:
                merged[-1] = MusicSection(
                    section_type=prev.section_type,
                    mood=prev.mood if prev.confidence > curr.confidence else curr.mood,
                    start_date=prev.start_date,
                    end_date=curr.end_date,
                    confidence=(prev.confidence + curr.confidence) / 2,
                    characteristics={**prev.characteristics, **curr.characteristics}
                )
            else:
                merged.append(curr)

        return merged

    def _merge_into_sonata_structure(self, sections: List[MusicSection], df: pd.DataFrame) -> List[MusicSection]:
        """将段落合并为奏鸣曲式结构（A-B-A'），确保3-5个有意义的段落"""
        if not sections:
            return sections

        # 第一步：合并相邻同类段落
        sections = self._merge_adjacent_similar(sections, df)

        # 如果只有1-2个段落，需要拆分以确保3段结构
        if len(sections) == 1:
            s = sections[0]
            total_days = (s.end_date - s.start_date).days
            third = max(total_days // 3, 1)
            s1_end = s.start_date + pd.Timedelta(days=third)
            s2_end = s.start_date + pd.Timedelta(days=2 * third)
            sections = [
                MusicSection('A', s.mood, s.start_date, s1_end, s.confidence, s.characteristics),
                MusicSection('B', 'tense', s1_end + pd.Timedelta(days=1), s2_end, 0.5, s.characteristics),
                MusicSection('A_prime', s.mood, s2_end + pd.Timedelta(days=1), s.end_date, s.confidence, s.characteristics)
            ]
            return sections

        if len(sections) == 2:
            s0_days = (sections[0].end_date - sections[0].start_date).days
            s1_days = (sections[1].end_date - sections[1].start_date).days

            # 拆分较长段以获得3段结构，确保 A-B-A' 类型不重复
            if s0_days >= s1_days * 1.5:
                split_day = s0_days * 2 // 5
                mid_date = sections[0].start_date + pd.Timedelta(days=split_day)
                # 第二段类型需与相邻段不同
                mid_type = 'B'
                last_type = sections[1].section_type if sections[1].section_type != 'B' else 'A_prime'
                sections = [
                    MusicSection('A', sections[0].mood, sections[0].start_date, mid_date,
                                 sections[0].confidence, sections[0].characteristics),
                    MusicSection(mid_type, 'tense', mid_date + pd.Timedelta(days=1), sections[0].end_date,
                                 0.5, sections[0].characteristics),
                    MusicSection(last_type, sections[1].mood, sections[1].start_date, sections[1].end_date,
                                 sections[1].confidence, sections[1].characteristics)
                ]
            elif s1_days >= s0_days * 1.5:
                split_day = s1_days * 3 // 5
                mid_date = sections[1].start_date + pd.Timedelta(days=split_day)
                mid_type = 'B'
                first_type = sections[0].section_type if sections[0].section_type != 'B' else 'A'
                sections = [
                    MusicSection(first_type, sections[0].mood, sections[0].start_date, sections[0].end_date,
                                 sections[0].confidence, sections[0].characteristics),
                    MusicSection(mid_type, 'tense', sections[1].start_date, mid_date,
                                 0.5, sections[1].characteristics),
                    MusicSection('A_prime', sections[1].mood, mid_date + pd.Timedelta(days=1),
                                 sections[1].end_date, sections[1].confidence, sections[1].characteristics)
                ]
            else:
                # 长度相差不大，从第一段末尾取1/3作为B段
                mid_date = sections[0].end_date - pd.Timedelta(days=s0_days // 3)
                mid_type = 'B'
                last_type = sections[1].section_type if sections[1].section_type != 'B' else 'A_prime'
                sections = [
                    MusicSection('A', sections[0].mood, sections[0].start_date, mid_date,
                                 sections[0].confidence, sections[0].characteristics),
                    MusicSection(mid_type, 'tense', mid_date + pd.Timedelta(days=1), sections[0].end_date,
                                 0.5, sections[0].characteristics),
                    MusicSection(last_type, sections[1].mood, sections[1].start_date, sections[1].end_date,
                                 sections[1].confidence, sections[1].characteristics)
                ]

            return sections

        # 已有3个或以上段落
        # 确保类型多样性：如果全是同一类型，将中间段落改为B
        types = set(s.section_type for s in sections)
        if len(types) == 1 or 'B' not in types:
            mid_idx = len(sections) // 2
            sections[mid_idx].section_type = 'B'
            sections[mid_idx].mood = 'tense'

        return self._merge_adjacent_similar(sections, df)
    
    def _calculate_trend_strength(self, df: pd.DataFrame) -> pd.Series:
        """计算趋势强度"""
        # 使用多条均线的排列情况判断趋势强度
        ma5_above_ma20 = df['ma5'] > df['ma20']
        ma20_above_ma120 = df['ma20'] > df['ma120']
        
        # 趋势强度评分
        strength = pd.Series(0.0, index=df.index)
        
        # 上升趋势
        strength[ma5_above_ma20 & ma20_above_ma120] = 1.0
        strength[ma5_above_ma20 & ~ma20_above_ma120] = 0.5
        
        # 下降趋势
        strength[~ma5_above_ma20 & ~ma20_above_ma120] = -1.0
        strength[~ma5_above_ma20 & ma20_above_ma120] = -0.5
        
        return strength
    
    def _determine_regime(self, data) -> str:
        """确定当前市场状态（单行数据）"""
        trend_strength = data.get('trend_strength', 0)
        volatility_regime = data.get('volatility_regime', False)
        volume_ratio = data.get('volume_ratio', 1.0)

        # 强趋势 + 低波动 = A段 (呈示部)
        if abs(trend_strength) > 0.7 and not volatility_regime:
            return 'A' if trend_strength > 0 else 'A_prime'

        # 高波动或趋势混乱 = B段 (发展部)
        elif volatility_regime or abs(trend_strength) < 0.3:
            return 'B'

        # 其他情况根据趋势方向判断
        else:
            return 'A' if trend_strength > 0 else 'A_prime'

    def _determine_regime_series_smoothed(self, df: pd.DataFrame) -> pd.Series:
        """基于平滑趋势确定市场状态序列"""
        regime = pd.Series('B', index=df.index)

        trend = df['trend_smooth']
        high_vol = df['volatility_regime']

        # 上升趋势 + 低波动 = A段
        regime[(trend > 0.3) & ~high_vol] = 'A'
        # 下降趋势 + 低波动 = A'段
        regime[(trend < -0.3) & ~high_vol] = 'A_prime'
        # 中性趋势或高波动 = B段
        regime[high_vol | ((trend >= -0.3) & (trend <= 0.3))] = 'B'

        return regime
    
    def _create_section(self, regime: str, start_date, end_date, df: pd.DataFrame) -> Optional[MusicSection]:
        """创建音乐段落对象"""
        section_data = df.loc[start_date:end_date]
        
        if len(section_data) < 5:  # 段落太短
            return None
        
        # 确定段落情绪
        mood = self._determine_mood(regime, section_data)
        
        # 计算置信度
        confidence = self._calculate_section_confidence(regime, section_data)
        
        # 提取特征
        characteristics = self._extract_section_characteristics(section_data)
        
        return MusicSection(
            section_type=regime,
            mood=mood,
            start_date=start_date,
            end_date=end_date,
            confidence=confidence,
            characteristics=characteristics
        )
    
    def _determine_mood(self, regime: str, section_data: pd.DataFrame) -> str:
        """确定段落情绪"""
        avg_return = section_data['returns'].mean()
        volatility = section_data['volatility'].mean()
        
        if regime == 'A':
            return 'bright' if avg_return > 0 else 'melancholy'
        elif regime == 'B':
            return 'tense' if volatility > section_data['volatility'].quantile(0.7) else 'melancholy'
        else:  # A_prime
            return 'bright' if avg_return > 0 else 'melancholy'
    
    def _calculate_section_confidence(self, regime: str, section_data: pd.DataFrame) -> float:
        """计算段落识别置信度"""
        # 基于趋势一致性、波动率稳定性等计算置信度
        trend_consistency = abs(section_data['trend_strength'].mean())
        volume_stability = 1.0 - section_data['volume_ratio'].std()
        
        confidence = min(1.0, (trend_consistency + volume_stability) / 2)
        return None if pd.isna(confidence) else float(confidence)
    
    def _extract_section_characteristics(self, section_data: pd.DataFrame) -> Dict[str, any]:
        """提取段落特征"""
        def safe_mean(series):
            val = series.mean()
            return None if pd.isna(val) else float(val)
        
        def safe_div(numerator, denominator):
            if pd.isna(denominator) or denominator == 0:
                return None
            val = numerator / denominator
            return None if pd.isna(val) else float(val)
        
        return {
            'avg_return': safe_mean(section_data['returns']),
            'volatility': safe_mean(section_data['volatility']),
            'volume_ratio': safe_mean(section_data['volume_ratio']),
            'trend_strength': safe_mean(section_data['trend_strength']),
            'price_range': safe_div(
                section_data['High'].max() - section_data['Low'].min(),
                section_data['Close'].mean()
            )
        }
    
    def _optimize_sections(self, sections: List[MusicSection], df: pd.DataFrame) -> List[MusicSection]:
        """优化段落划分，合并过短段落"""
        if len(sections) <= 1:
            return sections
        
        optimized = []
        i = 0
        
        while i < len(sections):
            current = sections[i]
            
            # 如果段落太短（少于10天），尝试与相邻段落合并
            if (current.end_date - current.start_date).days < 10:
                if i > 0 and len(optimized) > 0:
                    # 与前一个段落合并
                    prev = optimized[-1]
                    if prev.section_type == current.section_type:
                        # 合并段落
                        merged = MusicSection(
                            section_type=prev.section_type,
                            mood=prev.mood,
                            start_date=prev.start_date,
                            end_date=current.end_date,
                            confidence=(prev.confidence + current.confidence) / 2,
                            characteristics={**prev.characteristics, **current.characteristics}
                        )
                        optimized[-1] = merged
                        i += 1
                        continue
            
            optimized.append(current)
            i += 1
        
        return optimized
    
    def _detect_motifs(self, df: pd.DataFrame) -> List[Motif]:
        """检测音乐动机 - 识别代表性的K线组合"""
        motifs = []
        
        # 寻找连续3天以上的强趋势
        for i in range(len(df) - 2):
            window = df.iloc[i:i+3]
            
            # 检测看涨动机（连续三阳线）
            if all(window['Close'] > window['Open']):
                motif = self._create_motif('bullish_motif', window.index[0], window.index[-1], window, 'up')
                if motif:
                    motifs.append(motif)
            
            # 检测看跌动机（连续三阴线）
            elif all(window['Close'] < window['Open']):
                motif = self._create_motif('bearish_motif', window.index[0], window.index[-1], window, 'down')
                if motif:
                    motifs.append(motif)
        
        return motifs
    
    def _create_motif(self, pattern_type: str, start_date, end_date, window: pd.DataFrame, direction: str) -> Optional[Motif]:
        """创建音乐动机"""
        # 将价格变化转换为音符序列
        price_changes = window['Close'].pct_change().fillna(0)
        
        # 标准化到MIDI音高范围 (60-72, C4-C5)
        min_change, max_change = price_changes.min(), price_changes.max()
        if max_change == min_change:
            return None
        
        normalized_changes = (price_changes - min_change) / (max_change - min_change)
        notes = [int(60 + change * 12) for change in normalized_changes]
        
        confidence = abs(window['Close'].iloc[-1] - window['Close'].iloc[0]) / window['Close'].iloc[0]
        
        return Motif(
            pattern_type=pattern_type,
            start_date=start_date,
            end_date=end_date,
            notes=notes,
            confidence=min(1.0, confidence * 10)  # 放大置信度
        )
    
    def _calculate_key_levels(self, df: pd.DataFrame) -> Dict[str, List[float]]:
        """计算关键支撑阻力位"""
        # 使用局部极值点识别支撑阻力位
        highs = df['High']
        lows = df['Low']
        
        # 寻找局部最高点和最低点
        resistance_levels = []
        support_levels = []
        
        for i in range(2, len(df) - 2):
            # 局部最高点（阻力位）
            if (highs.iloc[i] > highs.iloc[i-1] and highs.iloc[i] > highs.iloc[i-2] and
                highs.iloc[i] > highs.iloc[i+1] and highs.iloc[i] > highs.iloc[i+2]):
                val = highs.iloc[i]
                if not pd.isna(val):
                    resistance_levels.append(float(val))
            
            # 局部最低点（支撑位）
            if (lows.iloc[i] < lows.iloc[i-1] and lows.iloc[i] < lows.iloc[i-2] and
                lows.iloc[i] < lows.iloc[i+1] and lows.iloc[i] < lows.iloc[i+2]):
                val = lows.iloc[i]
                if not pd.isna(val):
                    support_levels.append(float(val))
        
        # 合并相近的价格水平
        resistance_levels = self._merge_similar_levels(resistance_levels)
        support_levels = self._merge_similar_levels(support_levels)
        
        return {
            'resistance': resistance_levels[:5],  # 取前5个主要阻力位
            'support': support_levels[:5]        # 取前5个主要支撑位
        }
    
    def _merge_similar_levels(self, levels: List[float], tolerance: float = 0.02) -> List[float]:
        """合并相近的价格水平"""
        if not levels:
            return []
        
        levels.sort(reverse=True)
        merged = [levels[0]]
        
        for level in levels[1:]:
            if not any(abs(level - existing) / existing < tolerance for existing in merged):
                merged.append(level)
        
        return merged
    
    def _calculate_indicators(self, df: pd.DataFrame) -> Dict[str, Any]:
        """计算技术指标"""
        indicators = {}
        
        try:
            # 使用pandas-ta计算指标
            import pandas_ta as ta
            
            # 移动平均线
            df.ta.sma(length=20, append=True)
            df.ta.sma(length=50, append=True)
            df.ta.sma(length=200, append=True)
            df.ta.ema(length=12, append=True)
            df.ta.ema(length=26, append=True)
            
            # MACD
            df.ta.macd(fast=12, slow=26, signal=9, append=True)
            
            # RSI
            df.ta.rsi(length=14, append=True)
            
            # 布林带
            df.ta.bbands(length=20, std=2, append=True)
            
            # 提取指标值 - 安全访问列名，并处理nan值
            def safe_get_value(col_name):
                if col_name in df.columns:
                    val = df[col_name].iloc[-1]
                    return None if pd.isna(val) else float(val)
                return None
            
            indicators['sma_20'] = safe_get_value('SMA_20')
            indicators['sma_50'] = safe_get_value('SMA_50')
            indicators['sma_200'] = safe_get_value('SMA_200')
            indicators['ema_12'] = safe_get_value('EMA_12')
            indicators['ema_26'] = safe_get_value('EMA_26')
            indicators['macd'] = safe_get_value('MACD_12_26_9')
            indicators['macd_signal'] = safe_get_value('MACDs_12_26_9')
            indicators['rsi'] = safe_get_value('RSI_14')
            
            # 布林带 - 安全访问
            bb_cols = [col for col in df.columns if 'BBU' in col]
            if bb_cols:
                val = df[bb_cols[0]].iloc[-1]
                indicators['bb_upper'] = None if pd.isna(val) else float(val)
            else:
                indicators['bb_upper'] = None
                
            bbm_cols = [col for col in df.columns if 'BBM' in col]
            if bbm_cols:
                val = df[bbm_cols[0]].iloc[-1]
                indicators['bb_middle'] = None if pd.isna(val) else float(val)
            else:
                indicators['bb_middle'] = None
                
            bbl_cols = [col for col in df.columns if 'BBL' in col]
            if bbl_cols:
                val = df[bbl_cols[0]].iloc[-1]
                indicators['bb_lower'] = None if pd.isna(val) else float(val)
            else:
                indicators['bb_lower'] = None
            
        except Exception as e:
            logging.warning(f"计算技术指标失败: {str(e)}")
            # 使用基础计算
            indicators = self._calculate_basic_indicators(df)
        
        return indicators
    
    def _calculate_basic_indicators(self, df: pd.DataFrame) -> Dict[str, Any]:
        """基础技术指标计算（当pandas-ta不可用时使用）"""
        indicators = {}
        
        try:
            # 简单移动平均线
            indicators['sma_20'] = df['Close'].rolling(window=20).mean().iloc[-1] if len(df) >= 20 else None
            indicators['sma_50'] = df['Close'].rolling(window=50).mean().iloc[-1] if len(df) >= 50 else None
            indicators['sma_200'] = df['Close'].rolling(window=200).mean().iloc[-1] if len(df) >= 200 else None
            
            # 指数移动平均线
            indicators['ema_12'] = df['Close'].ewm(span=12).mean().iloc[-1] if len(df) >= 12 else None
            indicators['ema_26'] = df['Close'].ewm(span=26).mean().iloc[-1] if len(df) >= 26 else None
            
            # MACD (简单计算)
            ema_12 = indicators['ema_12']
            ema_26 = indicators['ema_26']
            if ema_12 is not None and ema_26 is not None:
                indicators['macd'] = ema_12 - ema_26
                indicators['macd_signal'] = indicators['macd'] * 0.9  # 简化的信号线
            else:
                indicators['macd'] = None
                indicators['macd_signal'] = None
            
            # RSI (简化计算)
            if len(df) >= 14:
                delta = df['Close'].diff()
                gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
                loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
                rs = gain / loss
                rsi = 100 - (100 / (1 + rs))
                indicators['rsi'] = rsi.iloc[-1] if not pd.isna(rsi.iloc[-1]) else None
            else:
                indicators['rsi'] = None
            
            # 布林带 (简化计算)
            if len(df) >= 20:
                sma_20 = df['Close'].rolling(window=20).mean()
                std_20 = df['Close'].rolling(window=20).std()
                indicators['bb_upper'] = sma_20.iloc[-1] + 2 * std_20.iloc[-1]
                indicators['bb_middle'] = sma_20.iloc[-1]
                indicators['bb_lower'] = sma_20.iloc[-1] - 2 * std_20.iloc[-1]
            else:
                indicators['bb_upper'] = None
                indicators['bb_middle'] = None
                indicators['bb_lower'] = None
            
            # 清理NaN值
            for key, value in indicators.items():
                if value is not None and pd.isna(value):
                    indicators[key] = None
                elif value is not None:
                    indicators[key] = float(value)
                    
        except Exception as e:
            logging.warning(f"基础指标计算失败: {str(e)}")
            indicators = {
                'sma_20': None, 'sma_50': None, 'sma_200': None,
                'ema_12': None, 'ema_26': None,
                'macd': None, 'macd_signal': None, 'rsi': None,
                'bb_upper': None, 'bb_middle': None, 'bb_lower': None
            }
        
        return indicators
    
    def _analyze_sentiment(self, df: pd.DataFrame) -> Dict[str, Any]:
        """分析市场情绪"""
        try:
            # 计算涨跌天数
            returns = df['returns'].dropna()
            positive_days = (returns > 0).sum()
            negative_days = (returns < 0).sum()
            total_days = len(returns)
            
            if total_days == 0:
                return {
                    'overall_sentiment': 0.0,
                    'volatility_sentiment': 1.0,
                    'positive_days': 0,
                    'negative_days': 0,
                    'trend_consistency': 0.0
                }
            
            # 计算整体情绪分数
            sentiment_score = (positive_days - negative_days) / total_days
            
            # 计算波动率情绪
            volatility_std = df['volatility'].std()
            volatility_mean = df['volatility'].mean()
            if volatility_std > 0 and not pd.isna(volatility_std) and not pd.isna(volatility_mean):
                volatility_sentiment = volatility_mean / volatility_std
            else:
                volatility_sentiment = 1.0
            
            # 计算趋势一致性
            trend_consistency = abs(sentiment_score)
            
            # 清理NaN值
            sentiment_score = 0.0 if pd.isna(sentiment_score) else float(sentiment_score)
            volatility_sentiment = 1.0 if pd.isna(volatility_sentiment) else float(volatility_sentiment)
            trend_consistency = 0.0 if pd.isna(trend_consistency) else float(trend_consistency)
            
            return {
                'overall_sentiment': sentiment_score,
                'volatility_sentiment': volatility_sentiment,
                'positive_days': int(positive_days),
                'negative_days': int(negative_days),
                'trend_consistency': trend_consistency
            }
        except Exception as e:
            logging.warning(f"分析市场情绪失败: {str(e)}")
            return {
                'overall_sentiment': 0.0,
                'volatility_sentiment': 1.0,
                'positive_days': 0,
                'negative_days': 0,
                'trend_consistency': 0.0
            }

    def _detect_events(self, df: pd.DataFrame, key_levels: Dict) -> List[MusicEvent]:
        """
        检测关键音乐事件

        事件类型：
        - golden_cross: 金叉（短期均线上穿长期均线）
        - death_cross: 死叉（短期均线下穿长期均线）
        - breakout: 突破阻力位
        - breakdown: 跌破支撑位
        - volume_spike: 成交量激增
        - new_high: 创阶段新高
        - new_low: 创阶段新低
        """
        events = []

        # 需要计算的指标
        closes = df['Close'].values
        highs = df['High'].values
        lows = df['Low'].values
        volumes = df['Volume'].values

        # 1. 检测金叉/死叉
        if 'ma20' in df.columns and 'ma120' in df.columns:
            ma20 = df['ma20'].values
            ma120 = df['ma120'].values

            for i in range(1, len(df)):
                if pd.isna(ma20[i]) or pd.isna(ma120[i]):
                    continue

                # 金叉：前一天MA20<MA120，当天MA20>MA120
                if ma20[i-1] < ma120[i-1] and ma20[i] > ma120[i]:
                    intensity = min(1.0, (ma20[i] - ma120[i]) / ma120[i] * 10)
                    events.append(MusicEvent(
                        event_type='golden_cross',
                        date=df.index[i],
                        price=closes[i],
                        intensity=intensity,
                        description=f"金叉信号，MA20上穿MA120，强度{intensity:.2f}"
                    ))

                # 死叉：前一天MA20>MA120，当天MA20<MA120
                elif ma20[i-1] > ma120[i-1] and ma20[i] < ma120[i]:
                    intensity = min(1.0, (ma120[i] - ma20[i]) / ma120[i] * 10)
                    events.append(MusicEvent(
                        event_type='death_cross',
                        date=df.index[i],
                        price=closes[i],
                        intensity=intensity,
                        description=f"死叉信号，MA20下穿MA120，强度{intensity:.2f}"
                    ))

        # 2. 检测突破/跌破
        if 'resistance_levels' in key_levels and 'support_levels' in key_levels:
            resistances = key_levels['resistance_levels']
            supports = key_levels['support_levels']

            for i in range(1, len(df)):
                # 突破阻力位
                for level in resistances[:3]:  # 只检测前3个重要阻力位
                    if closes[i-1] < level and closes[i] > level:
                        intensity = min(1.0, (closes[i] - level) / level * 20)
                        events.append(MusicEvent(
                            event_type='breakout',
                            date=df.index[i],
                            price=closes[i],
                            intensity=intensity,
                            description=f"突破阻力位{level:.2f}，强度{intensity:.2f}"
                        ))

                # 跌破支撑位
                for level in supports[:3]:
                    if closes[i-1] > level and closes[i] < level:
                        intensity = min(1.0, (level - closes[i]) / level * 20)
                        events.append(MusicEvent(
                            event_type='breakdown',
                            date=df.index[i],
                            price=closes[i],
                            intensity=intensity,
                            description=f"跌破支撑位{level:.2f}，强度{intensity:.2f}"
                        ))

        # 3. 检测成交量激增
        if 'volume_ma' in df.columns:
            vol_ma = df['volume_ma'].values
            for i in range(len(df)):
                if vol_ma[i] > 0 and volumes[i] > vol_ma[i] * 2:
                    intensity = min(1.0, (volumes[i] / vol_ma[i] - 1) / 2)
                    events.append(MusicEvent(
                        event_type='volume_spike',
                        date=df.index[i],
                        price=closes[i],
                        intensity=intensity,
                        description=f"成交量激增{intensity:.0%}"
                    ))

        # 4. 检测新高/新低（20日窗口）
        window = 20
        for i in range(window, len(df)):
            window_high = highs[i-window:i].max()
            window_low = lows[i-window:i].min()

            if highs[i] > window_high:
                events.append(MusicEvent(
                    event_type='new_high',
                    date=df.index[i],
                    price=closes[i],
                    intensity=0.7,
                    description=f"创{window}日新高"
                ))

            if lows[i] < window_low:
                events.append(MusicEvent(
                    event_type='new_low',
                    date=df.index[i],
                    price=closes[i],
                    intensity=0.7,
                    description=f"创{window}日新低"
                ))

        # 按日期排序
        events.sort(key=lambda x: x.date)

        logging.getLogger(__name__).info(f"检测到 {len(events)} 个关键事件")
        return events
