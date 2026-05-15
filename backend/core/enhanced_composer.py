"""
增强版音乐生成器 - 带层次、平滑过渡和情绪表现
"""

import numpy as np
from typing import List, Dict, Tuple
from music21 import note, chord, stream, instrument, articulations, tempo, spanner
from music21.key import Key
import pandas as pd

from .feature_extractor import MusicalFeatures, extract_features, TrendDirection, VolatilityLevel, VolumeIntensity
from .music_patterns import (
    get_melodic_contour, get_chord_progression, get_scale, resolve_chord_symbol,
    PhrasePosition, RhythmPattern, get_rhythm_pattern
)


class EnhancedComposer:
    """增强版音乐作曲器 - 带层次、平滑、情绪"""

    def __init__(self, key: str = 'C'):
        self.key = key
        self.phrase_length = 8
        self.slide_duration = 0.1  # 滑音持续时间（秒）

    def compose(self, stock_data: pd.DataFrame, stock_symbol: str = "STOCK"):
        """
        创作增强版音乐

        特点：
        1. 双层结构：旋律 + 低音（收盘价/4）
        2. 滑音过渡：每个音符有0.1秒渐变
        3. 情绪映射：涨跌力度 → 音色亮度 + 音量
        """
        import logging
        logger = logging.getLogger(__name__)
        logger.info(f"开始创作增强版音乐 {stock_symbol}")

        # 确保数据是数值类型
        df = stock_data.copy()
        for col in ['Close', 'Volume', 'High', 'Low']:
            if col in df.columns:
                df[col] = df[col].astype(float)

        # 计算价格变化用于情绪映射
        closes = df['Close'].values
        price_changes = np.diff(closes) / closes[:-1]
        price_changes = np.append(price_changes, 0)

        # 1. 提取特征
        features = extract_features(df, phrase_length=self.phrase_length)
        logger.info(f"提取了 {len(features)} 个音乐特征")

        if not features:
            return stream.Stream()

        # 2. 分割为乐句
        phrases = [features[i:i+self.phrase_length]
                   for i in range(0, len(features), self.phrase_length)]

        # 3. 创建声部
        lead_part = stream.Part()
        bass_part = stream.Part()
        rhythm_kick = stream.Part()
        rhythm_snare = stream.Part()
        rhythm_hihat = stream.Part()

        # 设置乐器
        lead_part.insert(0, instrument.Piano())
        bass_part.insert(0, instrument.ElectricBass())  # 电贝司做低音
        rhythm_kick.insert(0, instrument.Percussion())
        rhythm_snare.insert(0, instrument.Percussion())
        rhythm_hihat.insert(0, instrument.Percussion())

        # 设置速度
        tempo_bpm = self._determine_tempo(features)
        lead_part.insert(0, tempo.MetronomeMark(number=tempo_bpm))

        # 4. 生成音乐
        current_time = 0.0
        data_idx = 0

        for phrase_idx, phrase_features in enumerate(phrases):
            # 确定乐句位置
            if phrase_idx == 0:
                position = PhrasePosition.BEGINNING
            elif phrase_idx == len(phrases) - 1:
                position = PhrasePosition.ENDING
            else:
                position = PhrasePosition.MIDDLE

            # 获取该乐句的数据
            start_idx = phrase_idx * self.phrase_length
            end_idx = min(start_idx + self.phrase_length, len(closes))
            phrase_closes = closes[start_idx:end_idx]
            phrase_changes = price_changes[start_idx:end_idx]

            # 生成旋律（带情绪映射）
            melody_notes = self._build_melody(
                phrase_features, phrase_changes, position
            )

            # 生成低音（收盘价/4）
            bass_notes = self._build_bass(phrase_closes)

            # 生成节奏
            rhythm_notes = self._build_rhythm(phrase_features)

            # 计算乐句时长
            phrase_duration = sum(n.duration.quarterLength for n in melody_notes) if melody_notes else 4.0

            # 添加音符（带时间偏移）
            for n in melody_notes:
                n.offset = current_time + getattr(n, 'offset', 0)
                lead_part.append(n)

            for n in bass_notes:
                n.offset = current_time + getattr(n, 'offset', 0)
                bass_part.append(n)

            # 节奏声部
            for n in rhythm_notes.get('kick', []):
                n.offset = current_time + getattr(n, 'offset', 0)
                rhythm_kick.append(n)

            for n in rhythm_notes.get('snare', []):
                n.offset = current_time + getattr(n, 'offset', 0)
                rhythm_snare.append(n)

            for n in rhythm_notes.get('hihat', []):
                n.offset = current_time + getattr(n, 'offset', 0)
                rhythm_hihat.append(n)

            current_time += phrase_duration
            data_idx += len(phrase_features)

        # 5. 合并所有声部
        full_score = stream.Score()
        full_score.insert(0, Key(self.key))

        full_score.insert(0, lead_part)
        full_score.insert(0, bass_part)
        full_score.insert(0, rhythm_kick)
        full_score.insert(0, rhythm_snare)
        full_score.insert(0, rhythm_hihat)

        logger.info(f"增强版作曲完成，总时长 {current_time:.1f} 拍")
        return full_score

    def _build_melody(self, features: List[MusicalFeatures],
                     price_changes: np.ndarray,
                     position: PhrasePosition) -> List[note.Note]:
        """
        构建旋律 - 带情绪映射和滑音
        """
        if not features:
            return []

        sentiment = features[0].sentiment
        contour = get_melodic_contour(sentiment, position)

        # 获取调式音阶
        mode = 'major' if sentiment == 'bright' else ('minor' if sentiment == 'melancholy' else 'phrygian')
        scale = get_scale(self.key, mode)

        # 扩展音阶
        extended_scale = []
        for octave in range(4, 6):  # C4-C6
            for p in scale:
                extended_scale.append(p + (octave - 4) * 12)
        extended_scale = sorted(set(extended_scale))

        notes = []
        current_idx = len(extended_scale) // 2

        for i, (interval, feature) in enumerate(zip(contour.intervals, features)):
            # 根据涨跌力度调整音高和音量
            price_change = price_changes[i] if i < len(price_changes) else 0

            # 目标音高
            target_idx = current_idx + interval
            target_idx = max(2, min(len(extended_scale) - 3, target_idx))

            # 根据涨跌调整：涨→音高上移，跌→音高下移
            if price_change > 0.02:
                target_idx += 1  # 上涨音高提升
            elif price_change < -0.02:
                target_idx -= 1  # 下跌音高降低

            target_pitch = extended_scale[target_idx]

            # 创建主音符
            n = note.Note()
            n.pitch.midi = target_pitch

            # 根据情绪设置音色亮度（通过八度）
            if sentiment == 'bright' and price_change > 0:
                n.pitch.midi = min(target_pitch + 12, extended_scale[-1])  # 更亮
            elif sentiment == 'melancholy' and price_change < 0:
                n.pitch.midi = max(target_pitch - 12, extended_scale[0])  # 更暗

            # 设置时值
            base_duration = 0.5  # 八分音符基础
            if feature.volatility == VolatilityLevel.HIGH:
                base_duration = 0.25
            elif feature.volatility == VolatilityLevel.LOW:
                base_duration = 0.75

            n.duration.quarterLength = base_duration

            # 根据涨跌力度设置音量
            base_velocity = 70
            if price_change > 0.05:  # 大涨
                velocity = min(127, base_velocity + 40)
            elif price_change > 0.02:  # 小涨
                velocity = min(127, base_velocity + 20)
            elif price_change < -0.05:  # 大跌
                velocity = max(30, base_velocity - 30)
            elif price_change < -0.02:  # 小跌
                velocity = max(30, base_velocity - 15)
            else:
                velocity = base_velocity

            n.volume.velocity = velocity

            # 添加滑音效果（通过多个微分音符模拟）
            if i > 0 and notes:
                prev_pitch = notes[-1].pitch.midi
                if abs(target_pitch - prev_pitch) > 2:  # 音程大于2度时添加滑音
                    slide_notes = self._create_slide(prev_pitch, target_pitch, base_duration)
                    notes.extend(slide_notes)

            # 添加演奏法
            if price_change > 0.03:
                n.articulations.append(articulations.Accent())  # 大涨重音
            elif price_change < -0.03:
                n.articulations.append(articulations.Staccato())  # 大跌断音

            notes.append(n)
            current_idx = target_idx

        return notes

    def _create_slide(self, from_pitch: int, to_pitch: int, duration: float) -> List[note.Note]:
        """
        创建滑音效果 - 使用快速音符模拟

        模拟0.1秒的渐变过渡
        """
        slide_notes = []
        steps = 4  # 滑音步数
        step_duration = 0.1 / steps  # 每步时长（拍）

        pitch_diff = to_pitch - from_pitch

        for i in range(1, steps):
            # 中间音高
            intermediate_pitch = from_pitch + (pitch_diff * i / steps)
            intermediate_pitch = int(intermediate_pitch)

            # 创建过渡音符
            n = note.Note()
            n.pitch.midi = max(0, min(127, intermediate_pitch))
            n.duration.quarterLength = step_duration
            n.volume.velocity = 40  # 滑音较轻

            slide_notes.append(n)

        return slide_notes

    def _build_bass(self, closes: np.ndarray) -> List[note.Note]:
        """
        构建低音 - 收盘价/4

        用低沉的正弦波音色（电贝司）打底
        """
        bass_notes = []

        for close_price in closes:
            # 收盘价/4 作为低音频率基础
            base_freq = close_price / 4

            # 转换为MIDI音高（C2范围）
            # MIDI公式: pitch = 69 + 12*log2(freq/440)
            # 简化: 使用对数映射到C2-C3范围 (36-48)
            import math
            if base_freq > 0:
                midi_pitch = int(36 + math.log2(base_freq / 30) * 6) if base_freq > 30 else 36
                midi_pitch = max(24, min(48, midi_pitch))  # C1-C3
            else:
                midi_pitch = 36  # C2

            n = note.Note()
            n.pitch.midi = midi_pitch
            n.duration.quarterLength = 1.0  # 四分音符，稳定
            n.volume.velocity = 60  # 低音沉稳

            bass_notes.append(n)

        return bass_notes

    def _build_rhythm(self, features: List[MusicalFeatures]) -> Dict[str, List[note.Note]]:
        """构建节奏"""
        if not features:
            return {}

        sentiment = features[0].sentiment

        # 根据成交量确定强度
        vol_levels = [f.volume for f in features]
        if VolumeIntensity.INTENSE in vol_levels:
            intensity = 'intense'
        elif VolumeIntensity.ACTIVE in vol_levels:
            intensity = 'busy'
        elif VolumeIntensity.QUIET in vol_levels:
            intensity = 'sparse'
        else:
            intensity = 'normal'

        # 获取节奏型
        kick_pattern = get_rhythm_pattern(sentiment, 'kick', intensity)
        snare_pattern = get_rhythm_pattern(sentiment, 'snare', intensity)
        hihat_pattern = get_rhythm_pattern(sentiment, 'hihat', intensity)

        result = {}
        result['kick'] = self._realize_rhythm_pattern(kick_pattern, 36)
        result['snare'] = self._realize_rhythm_pattern(snare_pattern, 38)
        result['hihat'] = self._realize_rhythm_pattern(hihat_pattern, 42)

        return result

    def _realize_rhythm_pattern(self, pattern: RhythmPattern, base_pitch: int) -> List[note.Note]:
        """将节奏型实现为音符"""
        notes = []

        for position, velocity, duration_ratio in pattern.pattern:
            n = note.Note()
            n.pitch.midi = base_pitch
            n.duration.quarterLength = duration_ratio
            n.volume.velocity = velocity
            n.articulations.append(articulations.Staccato())

            beat_offset = position / pattern.subdivision * 4
            n.offset = beat_offset

            notes.append(n)

        return notes

    def _determine_tempo(self, features: List[MusicalFeatures]) -> int:
        """确定速度"""
        if not features:
            return 120

        sentiment = features[0].sentiment

        base_tempo = {'bright': 130, 'tense': 140, 'melancholy': 90}.get(sentiment, 120)

        vol_levels = [f.volume for f in features]
        if VolumeIntensity.INTENSE in vol_levels:
            base_tempo += 15
        elif VolumeIntensity.QUIET in vol_levels:
            base_tempo -= 10

        return max(60, min(200, base_tempo))
