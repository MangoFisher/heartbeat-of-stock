"""
新的音乐生成器 - 基于特征和预定义模式
使用"乐句 → 小节 → 音符"的分层生成策略
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from music21 import note, chord, stream, instrument, articulations, tempo
from music21.key import Key
import pandas as pd

from .feature_extractor import MusicalFeatures, extract_features, TrendDirection, VolatilityLevel, VolumeIntensity
from .music_patterns import (
    RhythmPattern, MelodicContour, ChordProgression,
    get_rhythm_pattern, get_melodic_contour, get_chord_progression,
    get_scale, resolve_chord_symbol, PhrasePosition
)


class PhraseBuilder:
    """乐句构建器 - 构建一个完整的音乐乐句"""

    def __init__(self, features: List[MusicalFeatures], key: str = 'C'):
        self.features = features
        self.key = key
        self.notes = []

    def build_phrase(self, position: PhrasePosition = PhrasePosition.MIDDLE) -> List[note.Note]:
        """
        构建一个乐句

        Args:
            position: 乐句在段落中的位置

        Returns:
            音符列表
        """
        if not self.features:
            return []

        # 确定乐句的情绪
        sentiment = self.features[0].sentiment

        # 1. 选择旋律轮廓
        contour = get_melodic_contour(sentiment, position)

        # 2. 选择起始音
        start_pitch = self._get_start_pitch(sentiment, position)

        # 3. 根据轮廓和特征生成音符
        notes = self._realize_contour(contour, start_pitch)

        # 4. 添加和声（如果合适）
        if position in [PhrasePosition.ENDING, PhrasePosition.BEGINNING]:
            notes = self._add_harmonic_emphasis(notes, position)

        return notes

    def _get_start_pitch(self, sentiment: str, position: PhrasePosition) -> int:
        """确定起始音"""
        # 根据情绪和位置选择
        if sentiment == 'bright':
            base = 72  # C5
        elif sentiment == 'tense':
            base = 69  # A4
        else:
            base = 67  # G4

        if position == PhrasePosition.BEGINNING:
            # 开头从调性主音开始
            return 60 if self.key == 'C' else base  # C4
        elif position == PhrasePosition.ENDING:
            # 结尾准备解决
            return base - 12  # 低八度
        else:
            return base

    def _realize_contour(self, contour: MelodicContour, start_pitch: int) -> List[note.Note]:
        """
        将旋律轮廓实现为具体音符

        关键：使用调式音阶，级进为主，轮廓指导大方向
        """
        notes = []
        current_pitch = start_pitch

        # 获取调式音阶
        sentiment = self.features[0].sentiment if self.features else 'bright'
        mode = 'major' if sentiment == 'bright' else ('minor' if sentiment == 'melancholy' else 'phrygian')
        scale = get_scale(self.key, mode)

        # 扩展音阶到可用范围
        extended_scale = []
        for octave in range(3, 7):
            for pitch in scale:
                extended_scale.append(pitch + (octave - 4) * 12)
        extended_scale = sorted(set(extended_scale))

        # 找到起始音在音阶中的位置
        try:
            current_idx = min(range(len(extended_scale)),
                             key=lambda i: abs(extended_scale[i] - start_pitch))
        except:
            current_idx = len(extended_scale) // 2

        for i, (interval, feature) in enumerate(zip(contour.intervals, self.features)):
            # 根据特征调整实现

            # 1. 音高选择：遵循轮廓但限制在调式内
            target_idx = current_idx + interval
            target_idx = max(2, min(len(extended_scale) - 3, target_idx))

            # 2. 根据波动率决定是否使用经过音
            if feature.volatility == VolatilityLevel.HIGH and abs(interval) >= 2:
                # 高波动：使用大跳
                actual_idx = target_idx
            else:
                # 低波动：使用级进接近目标
                if target_idx > current_idx:
                    actual_idx = min(current_idx + 1, target_idx)
                elif target_idx < current_idx:
                    actual_idx = max(current_idx - 1, target_idx)
                else:
                    actual_idx = current_idx

            pitch = extended_scale[actual_idx]

            # 3. 确定时值
            duration = self._get_note_duration(feature)

            # 4. 确定力度
            velocity = self._get_velocity(feature)

            # 5. 创建音符
            n = note.Note()
            n.pitch.midi = pitch
            n.duration.quarterLength = duration
            n.volume.velocity = velocity

            # 6. 添加演奏法
            if feature.volatility == VolatilityLevel.HIGH:
                n.articulations.append(articulations.Accent())
            elif feature.is_phrase_end:
                n.articulations.append(articulations.Tenuto())

            notes.append(n)

            # 更新当前位置
            current_idx = actual_idx

        return notes

    def _get_note_duration(self, feature: MusicalFeatures) -> float:
        """根据特征确定音符时值"""
        # 基础时值
        if feature.volatility == VolatilityLevel.HIGH:
            base = 0.25  # 十六分音符
        elif feature.volatility == VolatilityLevel.MEDIUM:
            base = 0.5   # 八分音符
        else:
            base = 1.0   # 四分音符

        # 根据成交量调整
        if feature.volume == VolumeIntensity.INTENSE:
            base *= 0.5  # 更短
        elif feature.volume == VolumeIntensity.QUIET:
            base *= 1.5  # 更长

        return base

    def _get_velocity(self, feature: MusicalFeatures) -> int:
        """根据特征确定力度"""
        base = 70

        # 趋势影响
        if feature.trend_direction == TrendDirection.STRONG_UP:
            base += 15
        elif feature.trend_direction == TrendDirection.STRONG_DOWN:
            base += 10

        # 成交量影响
        if feature.volume == VolumeIntensity.INTENSE:
            base += 20
        elif feature.volume == VolumeIntensity.ACTIVE:
            base += 10

        return max(40, min(127, base))

    def _add_harmonic_emphasis(self, notes: List[note.Note], position: PhrasePosition) -> List[note.Note]:
        """在乐句关键位置添加和声支持"""
        if not notes:
            return notes

        if position == PhrasePosition.ENDING:
            # 结尾加强
            for n in notes[-2:]:
                n.volume.velocity = min(127, n.volume.velocity + 15)

        return notes


class RhythmBuilder:
    """节奏构建器"""

    def __init__(self, features: List[MusicalFeatures]):
        self.features = features

    def build_rhythm(self) -> Dict[str, List[note.Note]]:
        """构建完整的节奏部分"""
        if not self.features:
            return {}

        sentiment = self.features[0].sentiment
        intensity = self._determine_intensity()

        # 获取各乐器的节奏型
        kick_pattern = get_rhythm_pattern(sentiment, 'kick', intensity)
        snare_pattern = get_rhythm_pattern(sentiment, 'snare', intensity)
        hihat_pattern = get_rhythm_pattern(sentiment, 'hihat', intensity)

        # 实现为音符
        result = {}
        result['kick'] = self._realize_pattern(kick_pattern, 36)   # C2 - 底鼓
        result['snare'] = self._realize_pattern(snare_pattern, 38) # D2 - 军鼓
        result['hihat'] = self._realize_pattern(hihat_pattern, 42) # F#2 - 踩镲

        return result

    def _determine_intensity(self) -> str:
        """确定节奏强度"""
        if not self.features:
            return 'normal'

        vol_intensities = [f.volume for f in self.features]

        if VolumeIntensity.INTENSE in vol_intensities:
            return 'intense'
        elif VolumeIntensity.ACTIVE in vol_intensities:
            return 'busy'
        elif VolumeIntensity.QUIET in vol_intensities:
            return 'sparse'
        else:
            return 'normal'

    def _realize_pattern(self, pattern: RhythmPattern, base_pitch: int) -> List[note.Note]:
        """将节奏型实现为音符"""
        notes = []

        for position, velocity, duration_ratio in pattern.pattern:
            n = note.Note()
            n.pitch.midi = base_pitch
            n.duration.quarterLength = duration_ratio
            n.volume.velocity = velocity
            n.articulations.append(articulations.Staccato())

            # 设置偏移
            beat_offset = position / pattern.subdivision * 4  # 4拍一个小节
            n.offset = beat_offset

            notes.append(n)

        return notes


class HarmonyBuilder:
    """和声构建器"""

    def __init__(self, features: List[MusicalFeatures], key: str = 'C'):
        self.features = features
        self.key = key

    def build_harmony(self, position: PhrasePosition = PhrasePosition.MIDDLE) -> List[chord.Chord]:
        """构建和声"""
        if not self.features:
            return []

        sentiment = self.features[0].sentiment

        # 选择和弦进行
        progression = get_chord_progression(sentiment)

        # 根据位置调整（如果是结尾，使用终止式）
        if position == PhrasePosition.ENDING:
            chords = [('V', 2), ('I', 2)]  # 完全终止
        else:
            chords = progression.chords

        # 实现为和弦
        mode = 'major' if sentiment == 'bright' else ('minor' if sentiment == 'melancholy' else 'phrygian')
        harmony_chords = []

        for symbol, duration in chords:
            chord_pitches = resolve_chord_symbol(symbol, self.key, mode)
            c = chord.Chord(chord_pitches)
            c.duration.quarterLength = duration

            # 设置力度
            volume_map = {'quiet': 50, 'normal': 70, 'active': 90, 'intense': 110}
            avg_velocity = int(np.mean([volume_map.get(f.volume.value, 70) for f in self.features]))
            for n in c.notes:
                n.volume.velocity = avg_velocity

            harmony_chords.append(c)

        return harmony_chords


class BassBuilder:
    """低音构建器"""

    def __init__(self, features: List[MusicalFeatures], key: str = 'C'):
        self.features = features
        self.key = key

    def build_bass(self, harmony: List[chord.Chord]) -> List[note.Note]:
        """构建低音线，遵循和声"""
        if not self.features or not harmony:
            return []

        bass_notes = []

        for chord_obj in harmony:
            if not chord_obj.notes:
                continue

            # 低音 = 和弦根音低八度
            root_pitch = min(n.pitch.midi for n in chord_obj.notes)
            bass_pitch = root_pitch - 24  # 低两个八度

            n = note.Note()
            n.pitch.midi = max(36, bass_pitch)  # 不低于C2
            n.duration.quarterLength = chord_obj.duration.quarterLength
            n.volume.velocity = 80

            bass_notes.append(n)

        return bass_notes


class NewMusicComposer:
    """新音乐作曲器 - 主要入口"""

    def __init__(self):
        self.key = 'C'
        self.phrase_length = 8  # 8个特征点一个乐句

    def compose(self, stock_data: pd.DataFrame, stock_symbol: str = "STOCK"):
        """
        创作音乐

        Args:
            stock_data: 股票数据
            stock_symbol: 股票代码

        Returns:
            music21 Stream 对象
        """
        import logging
        logger = logging.getLogger(__name__)
        logger.info(f"开始创作 {stock_symbol} 的音乐")

        # 1. 提取特征
        features = extract_features(stock_data, phrase_length=self.phrase_length)
        logger.info(f"提取了 {len(features)} 个音乐特征")

        if not features:
            return stream.Stream()

        # 2. 分割为乐句
        phrases = [features[i:i+self.phrase_length]
                   for i in range(0, len(features), self.phrase_length)]

        # 3. 为每个乐句构建音乐
        all_parts = {
            'lead': stream.Part(),
            'harmony': stream.Part(),
            'rhythm_kick': stream.Part(),
            'rhythm_snare': stream.Part(),
            'rhythm_hihat': stream.Part(),
            'bass': stream.Part()
        }

        # 设置乐器
        all_parts['lead'].insert(0, instrument.Piano())
        all_parts['harmony'].insert(0, instrument.Piano())
        all_parts['rhythm_kick'].insert(0, instrument.Percussion())
        all_parts['rhythm_snare'].insert(0, instrument.Percussion())
        all_parts['rhythm_hihat'].insert(0, instrument.Percussion())
        all_parts['bass'].insert(0, instrument.ElectricBass())

        # 设置速度和调性
        tempo_bpm = self._determine_tempo(features)
        all_parts['lead'].insert(0, tempo.MetronomeMark(number=tempo_bpm))

        current_offset = 0.0

        for i, phrase_features in enumerate(phrases):
            # 确定乐句位置
            if i == 0:
                position = PhrasePosition.BEGINNING
            elif i == len(phrases) - 1:
                position = PhrasePosition.ENDING
            else:
                position = PhrasePosition.MIDDLE

            # 构建乐句
            phrase_builder = PhraseBuilder(phrase_features, self.key)
            lead_notes = phrase_builder.build_phrase(position)

            # 构建和声
            harmony_builder = HarmonyBuilder(phrase_features, self.key)
            harmony_chords = harmony_builder.build_harmony(position)

            # 构建低音
            bass_builder = BassBuilder(phrase_features, self.key)
            bass_notes = bass_builder.build_bass(harmony_chords)

            # 构建节奏
            rhythm_builder = RhythmBuilder(phrase_features)
            rhythm_parts = rhythm_builder.build_rhythm()

            # 计算乐句时长
            phrase_duration = sum(n.duration.quarterLength for n in lead_notes) if lead_notes else 4.0

            # 添加音符到对应声部
            for n in lead_notes:
                n.offset = current_offset + getattr(n, 'offset', 0)
                all_parts['lead'].append(n)

            for c in harmony_chords:
                c.offset = current_offset
                all_parts['harmony'].append(c)

            for n in bass_notes:
                n.offset = current_offset
                all_parts['bass'].append(n)

            # 节奏
            for n in rhythm_parts.get('kick', []):
                n.offset = current_offset + getattr(n, 'offset', 0)
                all_parts['rhythm_kick'].append(n)

            for n in rhythm_parts.get('snare', []):
                n.offset = current_offset + getattr(n, 'offset', 0)
                all_parts['rhythm_snare'].append(n)

            for n in rhythm_parts.get('hihat', []):
                n.offset = current_offset + getattr(n, 'offset', 0)
                all_parts['rhythm_hihat'].append(n)

            current_offset += phrase_duration

        # 4. 合并所有声部
        full_score = stream.Score()
        full_score.insert(0, Key(self.key))

        for part in all_parts.values():
            full_score.insert(0, part)

        logger.info(f"作曲完成，总时长 {current_offset:.1f} 拍")
        return full_score

    def _determine_tempo(self, features: List[MusicalFeatures]) -> int:
        """确定速度"""
        if not features:
            return 120

        sentiment = features[0].sentiment
        vol_levels = [f.volume for f in features]

        base_tempo = {'bright': 130, 'tense': 140, 'melancholy': 90}.get(sentiment, 120)

        # 根据平均成交量调整
        if VolumeIntensity.INTENSE in vol_levels:
            base_tempo += 15
        elif VolumeIntensity.QUIET in vol_levels:
            base_tempo -= 10

        return max(60, min(200, base_tempo))
