"""
电子音乐风格作曲器 - 四层结构
1. 电子主音（旋律）- 跟价格
2. 白噪音 Pad（背景）- 填补声场
3. 电子鼓点（节奏）- 波动率触发
4. 正弦波贝斯（低音）- 跟价格
"""

import numpy as np
from typing import List, Dict
from music21 import note, chord, stream, instrument, articulations, tempo
from music21.key import Key
import pandas as pd

from .feature_extractor import MusicalFeatures, extract_features, VolatilityLevel, VolumeIntensity


class ElectronicComposer:
    """电子音乐风格作曲器"""

    def __init__(self, key: str = 'C'):
        self.key = key
        self.sample_rate = 8  # 每8个数据点一个小节

    def compose(self, stock_data: pd.DataFrame, stock_symbol: str = "STOCK"):
        """
        创作电子音乐风格的股票音乐

        四层结构：
        - Lead: 电子主音（合成器音色，跟价格）
        - Pad: 白噪音质感（背景氛围）
        - Drums: 电子鼓点（波动率触发）
        - Bass: 正弦波贝斯（低沉，跟价格）
        """
        import logging
        logger = logging.getLogger(__name__)
        logger.info(f"开始创作电子风格音乐 {stock_symbol}")

        # 准备数据
        df = stock_data.copy()
        for col in ['Close', 'Volume', 'High', 'Low']:
            if col in df.columns:
                df[col] = df[col].astype(float)

        closes = df['Close'].values
        highs = df['High'].values
        lows = df['Low'].values
        volumes = df['Volume'].values

        # 计算变化
        price_changes = np.diff(closes) / closes[:-1]
        price_changes = np.append(price_changes, 0)

        # 提取音乐特征
        features = extract_features(df, phrase_length=self.sample_rate)
        logger.info(f"提取了 {len(features)} 个特征")

        if not features:
            return stream.Stream()

        # 创建四个声部
        lead_part = stream.Part()      # 电子主音
        pad_part = stream.Part()       # 白噪音背景
        drum_part = stream.Part()      # 电子鼓
        bass_part = stream.Part()      # 正弦波贝斯

        # 设置乐器
        lead_part.insert(0, instrument.ElectricGuitar())  # 合成器主音
        pad_part.insert(0, instrument.Violin())          # Pad用弦乐模拟
        drum_part.insert(0, instrument.Percussion())      # 电子鼓
        bass_part.insert(0, instrument.ElectricBass())   # 电贝司

        # 设置速度
        sentiment = features[0].sentiment
        bpm = {'bright': 128, 'tense': 140, 'melancholy': 100}.get(sentiment, 120)
        lead_part.insert(0, tempo.MetronomeMark(number=bpm))

        # 生成音乐
        current_time = 0.0

        for i in range(0, min(len(features), len(closes)), self.sample_rate):
            end_idx = min(i + self.sample_rate, len(features))
            segment_features = features[i:end_idx]
            segment_closes = closes[i:end_idx]
            segment_changes = price_changes[i:end_idx]

            # 1. 电子主音 - 跟价格
            lead_notes = self._build_lead(
                segment_features, segment_closes, segment_changes
            )

            # 2. 白噪音 Pad - 背景氛围
            pad_notes = self._build_pad(
                segment_features, segment_closes
            )

            # 3. 电子鼓点 - 波动率触发
            drum_notes = self._build_drums(
                segment_features, segment_closes
            )

            # 4. 正弦波贝斯 - 低沉跟价格
            bass_notes = self._build_bass(
                segment_features, segment_closes
            )

            # 计算小节时长
            bar_duration = 2.0  # 2拍一个小节

            # 添加音符
            for n in lead_notes:
                n.offset = current_time + getattr(n, 'offset', 0)
                lead_part.append(n)

            for n in pad_notes:
                n.offset = current_time + getattr(n, 'offset', 0)
                pad_part.append(n)

            for n in drum_notes:
                n.offset = current_time + getattr(n, 'offset', 0)
                drum_part.append(n)

            for n in bass_notes:
                n.offset = current_time + getattr(n, 'offset', 0)
                bass_part.append(n)

            current_time += bar_duration

        # 合并所有声部
        full_score = stream.Score()
        full_score.insert(0, Key(self.key))

        full_score.insert(0, lead_part)
        full_score.insert(0, pad_part)
        full_score.insert(0, drum_part)
        full_score.insert(0, bass_part)

        logger.info(f"电子音乐创作完成，总时长 {current_time:.1f} 拍")
        return full_score

    def _build_lead(self, features: List[MusicalFeatures],
                   closes: np.ndarray, changes: np.ndarray) -> List[note.Note]:
        """
        电子主音 - 合成器风格，跟价格

        特点：
        - 价格上涨 → 音高上行，明亮音色
        - 价格下跌 → 音高下行，暗淡音色
        - 大波动 → 快速琶音效果
        """
        notes = []
        sentiment = features[0].sentiment if features else 'bright'

        # 获取调式音阶
        scale = self._get_scale(sentiment)
        extended_scale = []
        for octave in range(4, 7):
            for pitch in scale:
                extended_scale.append(pitch + (octave - 4) * 12)
        extended_scale = sorted(set(extended_scale))

        # 价格映射到音高
        min_price, max_price = np.min(closes), np.max(closes)
        price_range = max_price - min_price if max_price > min_price else 1

        # 只生成前4个音符作为代表，避免时间戳过大
        max_notes = min(4, len(features))
        for i in range(max_notes):
            feature = features[i]
            close = closes[i]
            change = changes[i] if i < len(changes) else 0

            # 价格映射到音阶位置
            normalized = (close - min_price) / price_range
            pitch_idx = int(normalized * (len(extended_scale) - 1))
            pitch_idx = max(0, min(len(extended_scale) - 1, pitch_idx))

            base_pitch = extended_scale[pitch_idx]

            # 涨跌调整
            if change > 0.02:
                base_pitch += 2  # 上涨音高提升
            elif change < -0.02:
                base_pitch -= 2  # 下跌音高降低

            # 波动率影响音符密度
            if feature.volatility == VolatilityLevel.HIGH:
                # 高波动：琶音效果（快速三连音）
                for j in range(3):
                    n = note.Note()
                    n.pitch.midi = base_pitch + j * 2
                    n.duration.quarterLength = 0.25
                    n.volume.velocity = 100 if change > 0 else 70
                    n.offset = i * 0.5 + j * 0.08  # 限制offset
                    notes.append(n)
            else:
                # 低波动：单音长音符
                n = note.Note()
                n.pitch.midi = base_pitch
                n.duration.quarterLength = 0.5
                n.volume.velocity = 90 if change > 0 else 75

                # 演奏法
                if change > 0.03:
                    n.articulations.append(articulations.Accent())

                notes.append(n)

        return notes

    def _build_pad(self, features: List[MusicalFeatures],
                  closes: np.ndarray) -> List[note.Note]:
        """
        白噪音质感 Pad - 背景氛围

        特点：
        - 持续长音
        - 填补声场
        - 音量较柔和
        """
        notes = []
        sentiment = features[0].sentiment if features else 'bright'

        # Pad音使用根音+五度，持续整个小节
        if sentiment == 'bright':
            chord_pitches = [60, 64, 67]  # C大三和弦
        elif sentiment == 'tense':
            chord_pitches = [60, 63, 67]  # C小三和弦
        else:
            chord_pitches = [57, 60, 64]  # Am和弦

        # 每个小节一个Pad和弦（只生成一次，不是每个feature都生成）
        if features:
            for pitch in chord_pitches:
                n = note.Note()
                n.pitch.midi = pitch
                n.duration.quarterLength = 2.0  # 长音，覆盖整个小节
                n.volume.velocity = 40  # 柔和
                n.articulations.append(articulations.DetachedLegato())
                notes.append(n)

        return notes

    def _build_drums(self, features: List[MusicalFeatures],
                    closes: np.ndarray) -> List[note.Note]:
        """
        电子鼓点 - 波动率触发

        特点：
        - 高波动率 → 密集鼓点
        - 低波动率 → 稀疏鼓点
        - 成交量大 → 强调重拍
        """
        notes = []

        # 获取特征统计
        vols = [f.volatility for f in features]
        has_high_vol = VolatilityLevel.HIGH in vols
        has_intense_vol = VolumeIntensity.INTENSE in [f.volume for f in features]

        # 基础电子节奏
        base_pattern = [
            ('kick', 0, 100, 0.5),      # 底鼓在第1拍
            ('snare', 0.5, 80, 0.25),   # 军鼓在反拍
            ('kick', 1, 90, 0.5),       # 第2拍
            ('hihat', 1.5, 70, 0.25),   # 踩镲
            ('snare', 1.75, 100, 0.25) if has_high_vol else None,  # 加花
        ]

        # 根据波动率添加额外鼓点
        if has_high_vol:
            # 高波动：更多鼓点
            extra = [
                ('kick', 0.25, 60, 0.125),
                ('hihat', 0.75, 50, 0.125),
                ('kick', 1.25, 60, 0.125),
                ('hihat', 1.75, 50, 0.125),
            ]
        else:
            extra = []

        # 根据成交量调整力度
        velocity_boost = 20 if has_intense_vol else 0

        drum_pitches = {
            'kick': 36,
            'snare': 38,
            'hihat': 42
        }

        for pattern in base_pattern + extra:
            if pattern is None:
                continue

            drum_type, pos, vel, dur = pattern
            n = note.Note()
            n.pitch.midi = drum_pitches[drum_type]
            n.duration.quarterLength = dur
            n.volume.velocity = min(127, vel + velocity_boost)
            n.articulations.append(articulations.Staccato())
            n.offset = pos

            notes.append(n)

        return notes

    def _build_bass(self, features: List[MusicalFeatures],
                   closes: np.ndarray) -> List[note.Note]:
        """
        正弦波贝斯 - 低沉跟价格

        特点：
        - 深沉的低音
        - 跟价格变化
        - 每个小节一个音，稳定
        """
        notes = []

        if len(closes) == 0:
            return notes

        # 取当前小节的平均价格作为低音
        avg_close = np.mean(closes)
        min_price, max_price = np.min(closes), np.max(closes)
        price_range = max_price - min_price if max_price > min_price else 1

        # 价格映射到低音区 (C2-C3: 36-48)
        normalized = (avg_close - min_price) / price_range
        bass_pitch = int(36 + normalized * 12)  # C2到C3
        bass_pitch = max(36, min(48, bass_pitch))

        # 正弦波贝斯：长音，深沉
        n = note.Note()
        n.pitch.midi = bass_pitch
        n.duration.quarterLength = 2.0  # 覆盖整个小节
        n.volume.velocity = 80
        n.articulations.append(articulations.DetachedLegato())
        notes.append(n)

        return notes

    def _get_scale(self, sentiment: str) -> List[int]:
        """获取调式音阶"""
        if sentiment == 'bright':
            return [60, 62, 64, 65, 67, 69, 71]  # C大调
        elif sentiment == 'tense':
            return [60, 61, 63, 65, 67, 68, 70]  # C弗里吉亚
        else:  # melancholy
            return [60, 62, 63, 65, 67, 68, 70]  # C小调
