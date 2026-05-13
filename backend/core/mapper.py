"""
音乐映射引擎 - 将股票数据特征映射为音乐元素
基于情感化映射规则，根据乐段动态调整映射策略
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from music21 import note, chord, scale, meter, tempo, articulations
from music21.key import Key, KeySignature
import math


@dataclass
class MusicMapping:
    """音乐映射配置"""
    scale_type: str           # 音阶类型
    key_signature: str        # 调号
    tempo_range: Tuple[int, int]  # 速度范围
    time_signature: str       # 拍号
    chord_progression: List[str]  # 和弦进行
    mood_characteristics: Dict[str, any]  # 情感特征


class MusicMapper:
    """音乐映射器 - 实现情感化数据映射"""
    
    def __init__(self):
        # 定义不同情绪的音乐映射配置
        self.mood_mappings = {
            'bright': MusicMapping(
                scale_type='major_pentatonic',
                key_signature='C',
                tempo_range=(120, 140),
                time_signature='4/4',
                chord_progression=['I', 'IV', 'V', 'I'],
                mood_characteristics={
                    'interval_range': (3, 8),  # 音程范围（三度到八度）
                    'rhythm_complexity': 0.3,
                    'dynamic_range': (0.6, 1.0),
                    'articulation': 'legato'
                }
            ),
            'tense': MusicMapping(
                scale_type='phrygian',
                key_signature='A',
                tempo_range=(140, 180),
                time_signature='4/4',
                chord_progression=['i', 'dim', 'VI', 'V'],
                mood_characteristics={
                    'interval_range': (1, 12),  # 更大音程跳跃
                    'rhythm_complexity': 0.8,
                    'dynamic_range': (0.3, 1.0),
                    'articulation': 'staccato'
                }
            ),
            'melancholy': MusicMapping(
                scale_type='natural_minor',
                key_signature='C',
                tempo_range=(60, 90),
                time_signature='3/4',
                chord_progression=['i', 'VI', 'III', 'VII'],
                mood_characteristics={
                    'interval_range': (2, 6),
                    'rhythm_complexity': 0.5,
                    'dynamic_range': (0.2, 0.7),
                    'articulation': 'legato'
                }
            )
        }
        
        # 音色映射
        self.timbre_mapping = {
            'bright': {
                'lead': 'piano',
                'harmony': 'strings',
                'rhythm': 'acoustic_drum',
                'bass': 'acoustic_bass'
            },
            'tense': {
                'lead': 'synth_lead',
                'harmony': 'brass',
                'rhythm': 'electronic_drum',
                'bass': 'synth_bass'
            },
            'melancholy': {
                'lead': 'violin',
                'harmony': 'cello_section',
                'rhythm': 'soft_percussion',
                'bass': 'contrabass'
            }
        }
    
    def map_price_to_melody(self, price_data: pd.Series, section_mood: str,
                           motif_notes: Optional[List[int]] = None) -> List[note.Note]:
        """
        将价格数据映射为主旋律 - 改进版：使用趋势而非绝对价格

        改进点：
        1. 价格变化率 -> 音高变化方向（不是绝对价格）
        2. 波动率 -> 音程大小（波动大=大跳音程）
        3. 添加和弦进行和经过音

        Args:
            price_data: 价格序列（建议使用移动均线）
            section_mood: 段落情绪
            motif_notes: 可选的动机音符序列

        Returns:
            音乐音符列表
        """
        mapping_config = self.mood_mappings[section_mood]

        # 获取音阶
        music_scale = self._get_scale(mapping_config.scale_type, mapping_config.key_signature)
        scale_pitches = [p.midi for p in music_scale.pitches]
        # 扩展音阶到多个八度
        extended_scale = []
        for octave in range(3, 6):  # C3到C6
            for pitch in scale_pitches[:7]:
                extended_scale.append(pitch + (octave - 4) * 12)
        extended_scale = sorted(set(extended_scale))  # 去重排序

        # 计算关键特征
        price_changes = price_data.pct_change().fillna(0)  # 价格变化率
        price_ma5 = price_data.rolling(5, min_periods=1).mean()
        volatility = price_data.rolling(10, min_periods=1).std().fillna(price_data.std())

        # 计算趋势方向（价格与均线的关系）
        trend = np.where(price_data > price_ma5, 1, -1)  # 1=上涨, -1=下跌

        melody_notes = []
        current_pitch_idx = len(extended_scale) // 2  # 从中间音开始

        # 和弦进行模式 - 每4个音符一个和弦变化
        chord_progression = mapping_config.chord_progression

        for i in range(len(price_data)):
            # === 1. 根据趋势确定方向 ===
            if trend[i] > 0:
                # 上涨趋势：向上移动
                direction = 1
            else:
                # 下跌趋势：向下移动
                direction = -1

            # === 2. 根据波动率确定音程大小 ===
            vol = volatility.iloc[i] / price_data.iloc[i] if price_data.iloc[i] != 0 else 0
            if vol > 0.03:  # 高波动：大跳
                interval = np.random.choice([2, 3, 4]) * direction
            elif vol > 0.015:  # 中等波动：三度或二度
                interval = np.random.choice([1, 2]) * direction
            else:  # 低波动：小步移动或保持
                interval = np.random.choice([0, 1]) * direction

            # === 3. 应用动机变形 ===
            if motif_notes and i % len(motif_notes) < len(motif_notes):
                motif_influence = motif_notes[i % len(motif_notes)] - 60
                # 动机影响音高选择
                motif_interval = int(motif_influence / 12)  # 限制在八度内
                interval = (interval + motif_interval) // 2

            # === 4. 更新音高索引 ===
            current_pitch_idx += interval
            # 边界限制
            current_pitch_idx = max(2, min(len(extended_scale) - 3, current_pitch_idx))

            # === 5. 添加经过音（如果波动小且连续同方向）===
            if abs(interval) >= 2 and i > 0 and abs(price_changes.iloc[i]) < 0.01:
                # 添加经过音
                for step in range(1, abs(interval)):
                    passing_idx = current_pitch_idx - interval + (step * (1 if interval > 0 else -1))
                    if 0 <= passing_idx < len(extended_scale):
                        passing_note = note.Note()
                        passing_note.pitch.midi = extended_scale[int(passing_idx)]
                        passing_note.duration.quarterLength = 0.25  # 短音符
                        passing_note.volume.velocity = self._calculate_velocity(i, len(price_data), mapping_config) - 20
                        melody_notes.append(passing_note)

            # === 6. 创建主音符 ===
            music_note = note.Note()
            music_note.pitch.midi = extended_scale[int(current_pitch_idx)]

            # 设置时值 - 基于成交量/活跃度
            duration = self._calculate_note_duration(price_changes.iloc[i], mapping_config)
            music_note.duration = duration

            # 设置力度 - 基于成交量
            velocity = self._calculate_velocity(i, len(price_data), mapping_config)
            music_note.volume.velocity = velocity

            # 设置 articulation
            if mapping_config.mood_characteristics['articulation'] == 'staccato':
                music_note.articulations.append(articulations.Staccato())
            elif vol > 0.02:  # 高波动使用重音
                music_note.articulations.append(articulations.Accent())

            melody_notes.append(music_note)

            # === 7. 添加和弦音（每4个音符）===
            if i % 4 == 0:
                chord_idx = (i // 4) % len(chord_progression)
                chord_note = self._add_chord_tone(
                    extended_scale[int(current_pitch_idx)],
                    chord_progression[chord_idx],
                    section_mood
                )
                if chord_note:
                    chord_note.duration.quarterLength = duration.quarterLength
                    chord_note.volume.velocity = velocity - 15
                    melody_notes.append(chord_note)

        return melody_notes

    def _add_chord_tone(self, base_pitch: int, chord_symbol: str, mood: str) -> Optional[note.Note]:
        """添加和弦音"""
        from music21.key import Key

        key_sig = self.mood_mappings[mood].key_signature
        key_obj = Key(key_sig)
        key_pitches = [p.midi % 12 for p in key_obj.pitches]
        base_degree = base_pitch % 12

        # 和弦音程
        chord_intervals = {
            'I': [0, 4, 7], 'II': [2, 5, 9], 'III': [4, 7, 11], 'IV': [5, 9, 0],
            'V': [7, 11, 2], 'VI': [9, 0, 4], 'VII': [11, 2, 5],
            'i': [0, 3, 7], 'dim': [0, 3, 6], 'VI': [9, 0, 4]
        }

        intervals = chord_intervals.get(chord_symbol, [0, 4, 7])

        # 找到最接近的和弦音
        for interval in intervals:
            target_degree = (key_pitches[0] + interval) % 12
            if abs(target_degree - base_degree) <= 2:
                chord_pitch = base_pitch + (target_degree - base_degree)
                if 48 <= chord_pitch <= 84:  # 音域限制
                    n = note.Note()
                    n.pitch.midi = chord_pitch
                    return n
        return None
    
    def map_volume_to_rhythm(self, volume_data: pd.Series, section_mood: str) -> Dict[str, List]:
        """
        将成交量映射为节奏模式 - 改进版：更有律动感和音乐性

        改进点：
        1. 成交量变化 -> 节奏密度（不是简单的对应）
        2. 添加切分音和Swing感觉
        3. 根据情绪使用不同的节奏型

        Args:
            volume_data: 成交量数据
            section_mood: 段落情绪

        Returns:
            包含不同鼓声的节奏字典
        """
        mapping_config = self.mood_mappings[section_mood]

        # 标准化成交量
        vol_min, vol_max = volume_data.min(), volume_data.max()
        if vol_max == vol_min:
            normalized_volume = pd.Series(0.5, index=volume_data.index)
        else:
            normalized_volume = (volume_data - vol_min) / (vol_max - vol_min)

        # 计算成交量变化（活跃度）
        volume_change = normalized_volume.diff().abs().fillna(0)
        activity = normalized_volume + volume_change

        rhythm_pattern = {
            'kick': [],      # 底鼓
            'snare': [],     # 军鼓
            'hihat': [],     # 踩镲
            'crash': [],     # 镲片
            'tom': []        # 桶鼓（新增）
        }

        # 根据情绪选择基础节奏型
        base_patterns = self._get_base_rhythm_patterns(section_mood)

        # 根据活跃度动态调整
        total_beats = len(volume_data) * 4  # 每数据点4个子节拍

        for i in range(total_beats):
            data_idx = min(i // 4, len(normalized_volume) - 1)
            beat_in_measure = i % 16  # 每16拍一个小节

            vol = normalized_volume.iloc[data_idx]
            act = activity.iloc[data_idx]

            # === 底鼓：基础律动 ===
            # 每小节第1, 3, 5, 7, 9, 11, 13, 15拍（八分音符）
            if beat_in_measure % 2 == 0:
                # 强拍位置
                velocity = int(70 + vol * 35)
                rhythm_pattern['kick'].append({
                    'position': i,
                    'velocity': min(127, velocity),
                    'duration': 0.5
                })
            elif act > 0.3 and beat_in_measure % 4 == 1:
                # 活跃时加花
                rhythm_pattern['kick'].append({
                    'position': i,
                    'velocity': int(50 + vol * 25),
                    'duration': 0.25
                })

            # === 军鼓：反拍 + 加花 ===
            # 标准摇滚反拍（第5, 13拍）
            if beat_in_measure in [4, 12]:
                velocity = int(75 + vol * 30)
                rhythm_pattern['snare'].append({
                    'position': i,
                    'velocity': min(127, velocity),
                    'duration': 0.25
                })
            elif act > 0.4 and beat_in_measure % 4 == 2:
                # 活跃时的幽灵音
                rhythm_pattern['snare'].append({
                    'position': i,
                    'velocity': int(40 + vol * 20),
                    'duration': 0.125
                })

            # === 踩镲：持续律动 + Swing ===
            # 每拍都有，但使用Swing感觉（强弱交替）
            if beat_in_measure % 2 == 0:
                # 强拍
                velocity = int(50 + vol * 30)
            else:
                # 弱拍（Swing feel）
                velocity = int(30 + vol * 25)

            rhythm_pattern['hihat'].append({
                'position': i,
                'velocity': min(127, velocity),
                'duration': 0.125 if act > 0.3 else 0.25
            })

            # === 镲片：高峰或突变 ===
            if data_idx > 0:
                prev_vol = normalized_volume.iloc[data_idx - 1]
                vol_change = abs(vol - prev_vol)

                if vol_change > 0.4 or (vol > 0.8 and beat_in_measure == 0):
                    # 成交量突变或高峰
                    rhythm_pattern['crash'].append({
                        'position': i,
                        'velocity': min(127, int(90 + vol * 20)),
                        'duration': 2.0
                    })

            # === 桶鼓：填充 ===
            if act > 0.5 and beat_in_measure % 8 in [6, 7]:
                rhythm_pattern['tom'].append({
                    'position': i,
                    'velocity': int(60 + act * 30),
                    'duration': 0.25
                })

        return rhythm_pattern

    def _get_base_rhythm_patterns(self, mood: str) -> Dict:
        """获取基础节奏型"""
        patterns = {
            'bright': {
                'kick': [0, 4, 8, 12],  # 4/4拍标准
                'snare': [4, 12],
                'hihat': [0, 2, 4, 6, 8, 10, 12, 14]
            },
            'tense': {
                'kick': [0, 3, 6, 9, 12, 15],  # 切分
                'snare': [4, 10, 14],
                'hihat': list(range(16))  # 十六分音符
            },
            'melancholy': {
                'kick': [0, 8],  # 慢节奏
                'snare': [4, 12],
                'hihat': [0, 4, 8, 12]
            }
        }
        return patterns.get(mood, patterns['bright'])
    
    def map_trend_to_harmony(self, trend_data: pd.Series, ma120_data: pd.Series,
                           section_mood: str) -> List[chord.Chord]:
        """
        将趋势映射为和声进行 - 改进版

        改进点：
        1. 添加完整的和弦进行模式
        2. 根据趋势强度变化和弦复杂度
        3. 添加转位和声变化

        Args:
            trend_data: 短期趋势数据（如20日均线）
            ma120_data: 长期趋势数据（120日均线）
            section_mood: 段落情绪

        Returns:
            和弦序列
        """
        mapping_config = self.mood_mappings[section_mood]

        # 获取调性和弦
        key_obj = Key(mapping_config.key_signature)
        chord_progression = mapping_config.chord_progression

        # 计算趋势特征
        trend_strength = []
        for i in range(len(trend_data)):
            if i < len(ma120_data):
                short = trend_data.iloc[i]
                long = ma120_data.iloc[i]
                # 趋势强度：短期与长期的差距
                strength = (short - long) / long if long != 0 else 0
                trend_strength.append(strength)
            else:
                trend_strength.append(0)

        harmony_chords = []
        chord_duration_beats = 0.5  # 每个和弦0.5拍（更短更快）

        # 生成和弦进行（每0.5拍一个和弦）
        num_chords = int(len(trend_data) / 2)

        for i in range(num_chords):
            data_idx = min(i * 2, len(trend_data) - 1)
            strength = trend_strength[data_idx] if data_idx < len(trend_strength) else 0

            # 选择和弦
            chord_symbol = chord_progression[i % len(chord_progression)]

            # 根据趋势强度确定和弦类型
            chord_type = self._determine_chord_type_by_strength(strength, section_mood)

            # 创建基础和弦
            base_chord = self._create_chord(chord_symbol, chord_type, key_obj, section_mood)

            # 根据强度添加扩展音（七音、九音）
            if abs(strength) > 0.1:  # 强趋势
                self._add_extensions(base_chord, strength)

            # 设置和弦时长
            base_chord.duration.quarterLength = chord_duration_beats

            # 添加力度变化
            velocity = 60 + int(abs(strength) * 40)  # 50-100
            for n in base_chord.notes:
                n.volume.velocity = velocity

            harmony_chords.append(base_chord)

            # 添加经过和弦（如果趋势变化大）
            if i > 0 and abs(trend_strength[data_idx] - trend_strength[data_idx-1]) > 0.05:
                passing_chord = self._create_passing_chord(
                    harmony_chords[-2], base_chord, key_obj
                )
                if passing_chord:
                    passing_chord.duration.quarterLength = 1.0  # 短一些
                    harmony_chords.append(passing_chord)

        return harmony_chords

    def _determine_chord_type_by_strength(self, strength: float, mood: str) -> str:
        """根据趋势强度确定和弦类型"""
        if mood == 'bright':
            if strength > 0.05:
                return 'major7'  # 强上涨：大七和弦
            elif strength > 0:
                return 'major'   # 弱上涨：大三和弦
            else:
                return 'major'   # 下跌：大三和弦
        elif mood == 'tense':
            if strength < -0.05:
                return 'diminished'  # 强下跌：减和弦
            elif strength > 0.05:
                return 'augmented'   # 强上涨：增和弦
            else:
                return 'minor'       # 平稳：小三和弦
        else:  # melancholy
            if strength < -0.03:
                return 'minor7'  # 下跌：小七和弦
            else:
                return 'minor'   # 其他：小三和弦

    def _add_extensions(self, music_chord: chord.Chord, strength: float):
        """添加和弦扩展音"""
        if not music_chord.notes:
            return

        root = music_chord.notes[0].pitch.midi

        # 添七音
        if abs(strength) > 0.15:
            # 大七或小七
            if 'major' in str(music_chord).lower():
                seventh = root + 11  # 大七度
            else:
                seventh = root + 10  # 小七度
            music_chord.add(seventh)

    def _create_passing_chord(self, prev_chord: chord.Chord, next_chord: chord.Chord,
                              key_obj: Key) -> Optional[chord.Chord]:
        """创建经过和弦"""
        if not prev_chord.notes or not next_chord.notes:
            return None

        # 简单取中间音
        prev_root = prev_chord.notes[0].pitch.midi
        next_root = next_chord.notes[0].pitch.midi

        # 如果跨度太大，不创建经过和弦
        if abs(next_root - prev_root) > 7:
            return None

        passing_root = (prev_root + next_root) // 2

        c = chord.Chord([passing_root, passing_root + 3, passing_root + 7])
        return c
    
    def map_support_resistance_to_bass(self, price_data: pd.Series, 
                                     support_levels: List[float], 
                                     resistance_levels: List[float],
                                     section_mood: str) -> List[note.Note]:
        """
        将支撑阻力位映射为低音线
        
        Args:
            price_data: 价格数据
            support_levels: 支撑位列表
            resistance_levels: 阻力位列表
            section_mood: 段落情绪
            
        Returns:
            低音音符序列
        """
        mapping_config = self.mood_mappings[section_mood]
        
        bass_notes = []
        
        for i, (date, price) in enumerate(price_data.items()):
            # 检查是否接近支撑位或阻力位
            near_support = self._is_near_level(price, support_levels, tolerance=0.02)
            near_resistance = self._is_near_level(price, resistance_levels, tolerance=0.02)
            
            if near_support:
                # 支撑位：稳定深沉的低音
                bass_note = note.Note()
                bass_note.pitch.midi = 36 + int((near_support % 5) * 2)  # C2附近小范围变化
                bass_note.duration.quarterLength = 1.0
                bass_note.volume.velocity = 80
                bass_notes.append(bass_note)

            elif near_resistance:
                # 阻力位：较高音，可能带紧张感
                bass_note = note.Note()
                bass_note.pitch.midi = 40 + int((near_resistance % 3) * 2)  # G2附近
                bass_note.duration.quarterLength = 0.5
                bass_note.volume.velocity = 90
                bass_notes.append(bass_note)
                
            else:
                # 普通情况：跟随趋势的低音线
                trend_pitch = self._calculate_bass_trend_pitch(price, price_data, i)
                bass_note = note.Note()
                bass_note.pitch.midi = trend_pitch
                bass_note.duration.quarterLength = 1.0
                bass_note.volume.velocity = 60
                bass_notes.append(bass_note)
        
        return bass_notes
    
    def _get_scale(self, scale_type: str, key_signature: str):
        """获取音阶对象"""
        key_obj = Key(key_signature)

        if scale_type == 'major_pentatonic':
            # music21 9.x 中没有 PentatonicScale，使用 MajorScale 并手动过滤为五声音阶
            return scale.MajorScale(key_obj.tonic)
        elif scale_type == 'natural_minor':
            return scale.MinorScale(key_obj.tonic)
        elif scale_type == 'phrygian':
            return scale.PhrygianScale(key_obj.tonic)
        else:
            return scale.MajorScale(key_obj.tonic)
    
    def _normalize_to_scale(self, price_data: pd.Series, music_scale) -> pd.Series:
        """将价格数据标准化到音阶范围"""
        # 计算价格范围
        min_price, max_price = price_data.min(), price_data.max()
        
        # 标准化到0-1范围
        normalized = (price_data - min_price) / (max_price - min_price)
        
        # 映射到音阶音高（C3到C6，MIDI 48-84）
        scale_pitches = [p.midi for p in music_scale.pitches]
        
        # 扩展音阶到多个八度
        extended_pitches = []
        for octave in range(2, 6):  # C2到C5
            for pitch in scale_pitches[:7]:  # 取前7个音
                extended_pitches.append(pitch + (octave - 4) * 12)
        
        # 映射价格到音高
        mapped_pitches = []
        for value in normalized:
            index = int(value * (len(extended_pitches) - 1))
            mapped_pitches.append(extended_pitches[index])
        
        return pd.Series(mapped_pitches, index=price_data.index)
    
    def _apply_motif_transformation(self, base_pitch: int, motif_note: int, mood: str) -> int:
        """应用动机变形"""
        if mood == 'bright':
            # 简单的音程叠加
            return base_pitch + (motif_note - 60) // 2
        elif mood == 'tense':
            # 倒影变形
            return base_pitch - (motif_note - 60) // 2
        else:  # melancholy
            # 模进变形
            return base_pitch + (motif_note - 60) // 3
    
    def _calculate_note_duration(self, price_change: float, mapping_config: MusicMapping):
        """计算音符时值 - 大幅缩短让音乐更紧凑快速"""
        abs_change = abs(price_change)

        # 大幅缩短时值：使用三十二分音符、十六分音符
        if abs_change > 0.03:  # 大幅波动：三十二分音符 (0.125拍)
            base_duration = 0.125
        elif abs_change > 0.015:  # 中等波动：十六分音符 (0.25拍)
            base_duration = 0.25
        else:  # 小波动：八分音符 (0.5拍)
            base_duration = 0.5

        duration = note.Duration()
        duration.quarterLength = base_duration
        return duration

    def _calculate_chord_duration(self, position: int, total_length: int, mapping_config: MusicMapping):
        """计算和弦时长 - 大幅缩短"""
        # 和弦缩短到 0.5-1.0 拍
        base_duration = 0.5  # 缩短到半拍

        # 根据情绪调整
        if mapping_config.mood_characteristics['rhythm_complexity'] > 0.7:
            base_duration = 0.25  # 高复杂度：更短

        duration = note.Duration()
        duration.quarterLength = base_duration
        return duration
    
    def _calculate_velocity(self, position: int, total_length: int, mapping_config: MusicMapping) -> int:
        """计算音符力度 - 增加动态变化感"""
        min_vel, max_vel = mapping_config.mood_characteristics['dynamic_range']
        min_vel, max_vel = int(min_vel * 127), int(max_vel * 127)

        # 使用正弦波模拟自然起伏（模拟乐句呼吸）
        breath = 0.5 + 0.5 * math.sin(2 * math.pi * position / max(4, total_length // 2))

        # 随机微小变化
        variation = np.random.uniform(0.92, 1.08)

        velocity = int(min_vel + (max_vel - min_vel) * breath * variation)
        return max(0, min(127, velocity))
    
    def _determine_chord_type(self, short_trend: float, long_trend: float, mood: str) -> str:
        """确定和弦类型"""
        if mood == 'bright':
            return 'major' if short_trend > long_trend else 'major7'
        elif mood == 'tense':
            return 'diminished' if short_trend < long_trend else 'augmented'
        else:  # melancholy
            return 'minor' if short_trend < long_trend else 'minor7'
    
    def _create_chord(self, chord_symbol: str, chord_type: str, key_obj: Key, mood: str) -> chord.Chord:
        """创建和弦"""
        # 使用 key.pitches 获取音阶各音 (0-indexed)
        # I=1, II=2, III=3, IV=4, V=5, VI=6, VII=7
        degree_map = {'I': 0, 'II': 1, 'III': 2, 'IV': 3, 'V': 4, 'VI': 5, 'VII': 6}
        degree = degree_map.get(chord_symbol, 0)
        key_pitches = list(key_obj.pitches)
        root = key_pitches[min(degree, len(key_pitches) - 1)]
        
        # 根据和弦类型构建和弦
        if 'major' in chord_type:
            chord_notes = [root.midi, root.midi + 4, root.midi + 7]
        elif 'minor' in chord_type:
            chord_notes = [root.midi, root.midi + 3, root.midi + 7]
        elif 'diminished' in chord_type:
            chord_notes = [root.midi, root.midi + 3, root.midi + 6]
        elif 'augmented' in chord_type:
            chord_notes = [root.midi, root.midi + 4, root.midi + 8]
        else:
            chord_notes = [root.midi, root.midi + 4, root.midi + 7]
        
        # 添加七音
        if '7' in chord_type:
            chord_notes.append(root.midi + 10 if 'major' in chord_type else root.midi + 10)
        
        return chord.Chord(chord_notes)
    
    def _calculate_chord_duration(self, position: int, total_length: int, mapping_config: MusicMapping):
        """计算和弦时长 - 大幅缩短"""
        # 和弦缩短到 0.5-1.0 拍
        base_duration = 0.5  # 缩短到半拍

        # 根据情绪调整
        if mapping_config.mood_characteristics['rhythm_complexity'] > 0.7:
            base_duration = 0.25  # 高复杂度：更短

        duration = note.Duration()
        duration.quarterLength = base_duration
        return duration
    
    def _is_near_level(self, price: float, levels: List[float], tolerance: float) -> Optional[float]:
        """检查价格是否接近关键水平"""
        for level in levels:
            if abs(price - level) / level < tolerance:
                return level
        return None
    
    def _calculate_bass_trend_pitch(self, current_price: float, price_series: pd.Series, position: int) -> int:
        """计算低音趋势音高"""
        # 基于价格在历史中的位置
        min_price, max_price = price_series.min(), price_series.max()
        normalized = (current_price - min_price) / (max_price - min_price)
        
        # 映射到低音音域 (C2-G3, MIDI 36-55)
        bass_pitch = int(36 + normalized * 19)
        
        return bass_pitch
    
    def get_timbre_mapping(self, mood: str) -> Dict[str, str]:
        """获取音色映射"""
        return self.timbre_mapping.get(mood, self.timbre_mapping['bright'])
    
    def get_tempo_mapping(self, mood: str) -> Tuple[int, int]:
        """获取速度映射"""
        mapping = self.mood_mappings.get(mood, self.mood_mappings['bright'])
        return mapping.tempo_range
    
    def generate_music_plan(self, analysis_result: Dict) -> Dict:
        """生成音乐创作计划"""
        sections = analysis_result['sections']
        
        music_plan = {
            'title': '股票数据声化音乐',
            'composer': 'AI作曲系统',
            'structure': {
                'sections': []
            },
            'overall_mood': self._determine_overall_mood(sections),
            'estimated_duration': len(sections) * 2.5,  # 每段约2.5分钟
            'complexity': self._calculate_complexity(analysis_result)
        }
        
        for section in sections:
            mood = section.mood
            mapping = self.mood_mappings.get(mood, self.mood_mappings['bright'])
            
            section_plan = {
                'type': section.section_type,
                'mood': mood,
                'time_range': f"{section.start_date} 到 {section.end_date}",
                'musical_elements': {
                    'scale': self._get_scale_name(mapping.scale_type),
                    'tempo': f"{mapping.tempo_range[0]}-{mapping.tempo_range[1]} BPM",
                    'instruments': self._get_instruments_for_mood(mood),
                    'chord_progression': mapping.chord_progression
                },
                'description': section.characteristics.get('description', f"{section.section_type}段")
            }
            
            music_plan['structure']['sections'].append(section_plan)
        
        return music_plan
    
    def _determine_overall_mood(self, sections: List) -> str:
        """确定整体情绪"""
        moods = [section.mood for section in sections]
        mood_counts = {mood: moods.count(mood) for mood in set(moods)}
        return max(mood_counts, key=mood_counts.get)
    
    def _calculate_complexity(self, analysis_result: Dict) -> str:
        """计算音乐复杂度"""
        volatility = analysis_result['sentiment']['volatility_sentiment']
        motif_count = len(analysis_result['motifs'])
        
        if volatility > 1.5 and motif_count > 3:
            return '高'
        elif volatility > 1.0 or motif_count > 1:
            return '中'
        else:
            return '低'
    
    def _get_scale_name(self, scale_type: str) -> str:
        """获取音阶名称"""
        scale_names = {
            'major_pentatonic': 'C大调五声音阶',
            'phrygian': 'A弗里吉亚调式',
            'natural_minor': 'C自然小调',
            'major': 'C大调',
            'minor': 'C小调'
        }
        return scale_names.get(scale_type, scale_type)
    
    def _get_instruments_for_mood(self, mood: str) -> List[str]:
        """根据情绪获取乐器配置"""
        instrument_configs = {
            'bright': ['钢琴', '弦乐', '长笛'],
            'tense': ['合成器', '铜管', '电子鼓'],
            'melancholy': ['大提琴', '双簧管', '竖琴']
        }
        return instrument_configs.get(mood, ['钢琴', '弦乐'])
