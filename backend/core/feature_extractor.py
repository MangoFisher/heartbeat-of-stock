"""
音乐特征提取器 - 从股票数据提取高层音乐特征
不再是1:1映射，而是提取趋势、节奏、情绪等抽象特征
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from enum import Enum


class TrendDirection(Enum):
    """趋势方向"""
    STRONG_UP = "strong_up"      # 强劲上涨
    UP = "up"                      # 上涨
    FLAT = "flat"                  # 横盘
    DOWN = "down"                  # 下跌
    STRONG_DOWN = "strong_down"    # 强劲下跌


class VolatilityLevel(Enum):
    """波动率等级"""
    LOW = "low"           # 低波动 - 长音符
    MEDIUM = "medium"     # 中波动 - 适中音符
    HIGH = "high"         # 高波动 - 短音符，切分


class VolumeIntensity(Enum):
    """成交量强度"""
    QUIET = "quiet"       # 安静 - 稀疏节奏
    NORMAL = "normal"     # 正常 - 标准节奏
    ACTIVE = "active"     # 活跃 - 密集节奏
    INTENSE = "intense"   # 激烈 - 快速填充


@dataclass
class MusicalFeatures:
    """音乐特征数据类"""
    # 趋势特征
    trend_direction: TrendDirection
    trend_strength: float  # 0-1

    # 波动率特征
    volatility: VolatilityLevel
    volatility_value: float  # 原始波动率值

    # 成交量特征
    volume: VolumeIntensity
    volume_change: float  # 成交量变化率

    # 情绪特征
    sentiment: str  # 'bright', 'tense', 'melancholy'
    sentiment_score: float  # -1 到 1

    # 结构特征
    is_phrase_start: bool   # 乐句开始
    is_phrase_end: bool     # 乐句结束
    is_cadence: bool        # 终止式位置

    # 价格特征（用于音高）
    price_relative: float   # 相对位置 (0-1)
    price_change: float     # 变化率


def extract_features(df: pd.DataFrame, phrase_length: int = 8) -> List[MusicalFeatures]:
    """
    从股票数据提取音乐特征序列

    Args:
        df: 股票数据
        phrase_length: 每个乐句的数据点数量

    Returns:
        音乐特征列表
    """
    features = []
    n = len(df)

    if n < 5:
        return features

    # 计算基础指标 - 确保数值类型
    closes = df['Close'].astype(float).values
    volumes = df['Volume'].astype(float).values
    highs = df['High'].astype(float).values
    lows = df['Low'].astype(float).values

    # 计算变化率
    returns = np.diff(closes) / closes[:-1]
    returns = np.append(returns, returns[-1] if len(returns) > 0 else 0)

    # 计算成交量变化 - 处理零值
    vol_changes = np.diff(volumes) / np.where(volumes[:-1] == 0, 1, volumes[:-1])
    vol_changes = np.append(vol_changes, 0)

    # 计算均线
    ma20 = df['ma20'].values if 'ma20' in df.columns else pd.Series(closes).rolling(20, min_periods=1).mean().values
    ma60 = df['ma60'].values if 'ma60' in df.columns else pd.Series(closes).rolling(60, min_periods=1).mean().values

    # 整体统计
    overall_mean_vol = np.mean(volumes)
    overall_std_return = np.std(returns) if len(returns) > 0 else 0.001

    for i in range(n):
        # === 趋势分析 ===
        trend_score = 0
        if i > 0:
            # 短期 vs 长期均线
            if closes[i] > ma20[i]:
                trend_score += 0.3
            if ma20[i] > ma60[i]:
                trend_score += 0.3
            # 当日涨跌
            if returns[i] > 0:
                trend_score += 0.2
            if returns[i] > 0.02:  # 大涨
                trend_score += 0.2

        trend_direction, trend_strength = _classify_trend(trend_score)

        # === 波动率分析 ===
        vol_window = returns[max(0, i-10):i+1]
        current_vol = np.std(vol_window) if len(vol_window) > 0 else 0
        volatility = _classify_volatility(current_vol, overall_std_return)

        # === 成交量分析 ===
        current_vol_ratio = volumes[i] / overall_mean_vol if overall_mean_vol > 0 else 1
        volume = _classify_volume(current_vol_ratio, vol_changes[i] if i < len(vol_changes) else 0)

        # === 情绪分析 ===
        sentiment, sentiment_score = _determine_sentiment(trend_direction, trend_strength, volatility)

        # === 结构分析 ===
        is_phrase_start = (i % phrase_length == 0)
        is_phrase_end = ((i + 1) % phrase_length == 0)
        is_cadence = is_phrase_end and (trend_direction in [TrendDirection.STRONG_UP, TrendDirection.STRONG_DOWN])

        # === 价格特征 ===
        price_min, price_max = np.min(closes), np.max(closes)
        price_range = price_max - price_min if price_max > price_min else 1
        price_relative = (closes[i] - price_min) / price_range

        feature = MusicalFeatures(
            trend_direction=trend_direction,
            trend_strength=trend_strength,
            volatility=volatility,
            volatility_value=current_vol,
            volume=volume,
            volume_change=vol_changes[i] if i < len(vol_changes) else 0,
            sentiment=sentiment,
            sentiment_score=sentiment_score,
            is_phrase_start=is_phrase_start,
            is_phrase_end=is_phrase_end,
            is_cadence=is_cadence,
            price_relative=price_relative,
            price_change=returns[i]
        )

        features.append(feature)

    return features


def _classify_trend(trend_score: float) -> Tuple[TrendDirection, float]:
    """分类趋势方向和强度"""
    if trend_score > 0.8:
        return TrendDirection.STRONG_UP, trend_score
    elif trend_score > 0.5:
        return TrendDirection.UP, trend_score
    elif trend_score < 0.2:
        return TrendDirection.STRONG_DOWN, 1 - trend_score
    elif trend_score < 0.5:
        return TrendDirection.DOWN, 0.5 - trend_score
    else:
        return TrendDirection.FLAT, 0.3


def _classify_volatility(current_vol: float, baseline_vol: float) -> VolatilityLevel:
    """分类波动率等级"""
    if baseline_vol <= 0:
        return VolatilityLevel.MEDIUM

    ratio = current_vol / baseline_vol
    if ratio > 2.0:
        return VolatilityLevel.HIGH
    elif ratio > 0.8:
        return VolatilityLevel.MEDIUM
    else:
        return VolatilityLevel.LOW


def _classify_volume(vol_ratio: float, vol_change: float) -> VolumeIntensity:
    """分类成交量强度"""
    if vol_ratio > 2.5 or vol_change > 1.0:
        return VolumeIntensity.INTENSE
    elif vol_ratio > 1.5 or vol_change > 0.5:
        return VolumeIntensity.ACTIVE
    elif vol_ratio < 0.5:
        return VolumeIntensity.QUIET
    else:
        return VolumeIntensity.NORMAL


def _determine_sentiment(trend: TrendDirection, strength: float, vol: VolatilityLevel) -> Tuple[str, float]:
    """确定情绪"""
    if trend == TrendDirection.STRONG_UP:
        return 'bright', 0.5 + strength * 0.5
    elif trend == TrendDirection.UP:
        return 'bright', 0.3 + strength * 0.3
    elif trend == TrendDirection.STRONG_DOWN:
        return 'tense', -(0.5 + strength * 0.5)
    elif trend == TrendDirection.DOWN:
        return 'melancholy', -(0.3 + strength * 0.3)
    else:
        # 横盘看波动率
        if vol == VolatilityLevel.HIGH:
            return 'tense', 0.0
        else:
            return 'melancholy', 0.0
