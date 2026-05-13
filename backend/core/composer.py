"""
音乐合成器 - 将映射的音乐元素合成为完整的MIDI文件
实现四声部协作系统，生成具有完整结构的音乐作品
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from music21 import stream, note, chord, tempo, meter, instrument, articulations
from music21.key import Key
from mido import Message, MidiFile, MidiTrack
import pretty_midi
from datetime import datetime
import logging

from .analyzer import MusicSection, Motif, TechnicalAnalyzer
from .mapper import MusicMapper


@dataclass
class VoicePart:
    """声部数据结构"""
    voice_type: str    # 'lead', 'harmony', 'rhythm', 'bass'
    notes: List[note.Note]
    instrument: str
    volume: float
    characteristics: Dict[str, any]


class OrchestralSystem:
    """交响乐系统 - 管理四声部协作"""

    def __init__(self, target_notes: int = 128):  # 增加目标音符数量
        """
        初始化交响乐系统

        Args:
            target_notes: 目标音符数量（默认64个，约16-32秒音乐）
        """
        self.lead_voice = LeadVoice()
        self.harmony_pad = HarmonyPad()
        self.rhythm_engine = RhythmEngine()
        self.bass_line = BassLine()

        self.music_mapper = MusicMapper()
        self.target_notes = target_notes

    def _compress_data(self, section_data: pd.DataFrame) -> pd.DataFrame:
        """
        压缩数据点 - 将大量数据点压缩到目标数量

        策略：
        1. 按关键点采样（高点、低点、起点、终点）
        2. 保持趋势特征
        3. 保留成交量信息
        """
        data_len = len(section_data)

        if data_len <= self.target_notes:
            return section_data

        # 计算采样间隔
        sample_interval = data_len // self.target_notes

        # 方法：使用多阶段采样保留关键特征
        # 1. 首先提取关键点（高点、低点）
        highs = section_data['High'].values
        lows = section_data['Low'].values
        closes = section_data['Close'].values

        # 找到局部高点和低点
        from scipy.signal import find_peaks

        # 使用相对阈值找峰谷
        peak_indices, _ = find_peaks(highs, distance=max(3, len(highs)//20), prominence=np.std(highs)*0.1)
        valley_indices, _ = find_peaks(-lows, distance=max(3, len(lows)//20), prominence=np.std(lows)*0.1)

        # 2. 均匀采样
        uniform_indices = np.arange(0, data_len, sample_interval)[:self.target_notes]

        # 3. 合并关键点（确保包含起点和终点）
        key_indices = set([0, data_len-1])
        key_indices.update(peak_indices)
        key_indices.update(valley_indices)
        key_indices.update(uniform_indices)

        # 如果太多，进行排序和选择
        key_indices = sorted(list(key_indices))
        if len(key_indices) > self.target_notes:
            # 保留起点、终点，中间均匀采样
            step = len(key_indices) // self.target_notes
            key_indices = [key_indices[0]] + key_indices[1:-1:step][:self.target_notes-2] + [key_indices[-1]]

        compressed = section_data.iloc[key_indices].copy()

        # 记录压缩信息
        logging.getLogger(__name__).info(f"数据压缩: {data_len} -> {len(compressed)} 点 (压缩比 {data_len/len(compressed):.1f}:1)")

        return compressed

    def compose_section(self, music_section: MusicSection, stock_data: pd.DataFrame,
                       motifs: List[Motif], events: List = None) -> Dict[str, VoicePart]:
        """
        为单个音乐段落创作四声部

        Args:
            music_section: 音乐段落
            stock_data: 股票数据
            motifs: 音乐动机列表
            events: 关键事件列表（可选）

        Returns:
            四声部字典
        """
        # 提取段落数据
        section_data = stock_data.loc[music_section.start_date:music_section.end_date]

        # 压缩数据 - 关键改进！
        compressed_data = self._compress_data(section_data)

        # 生成四个声部（传入事件）
        lead_part = self.lead_voice.generate(compressed_data, music_section, motifs, events)
        harmony_part = self.harmony_pad.generate(compressed_data, music_section, motifs, events)
        rhythm_part = self.rhythm_engine.generate(compressed_data, music_section, motifs, events)
        bass_part = self.bass_line.generate(compressed_data, music_section, motifs, events)

        return {
            'lead': lead_part,
            'harmony': harmony_part,
            'rhythm': rhythm_part,
            'bass': bass_part
        }
    
    def merge_voices(self, voices: Dict[str, VoicePart]) -> stream.Stream:
        """合并四个声部为完整乐谱"""
        full_score = stream.Stream()

        # 添加各声部
        for voice_name, voice_part in voices.items():
            part_stream = stream.Part()

            # 设置乐器
            instrument_obj = self._get_instrument(voice_part.instrument)
            part_stream.append(instrument_obj)

            # 添加音符
            for music_note in voice_part.notes:
                part_stream.append(music_note)

            full_score.append(part_stream)

        return full_score
    
    def _get_instrument(self, instrument_name: str):
        """获取乐器对象"""
        instrument_map = {
            'piano': instrument.Piano(),
            'violin': instrument.Violin(),
            'strings': instrument.Violin(),  # music21 9.x 没有 StringQuartet，使用 Violin
            'synth_lead': instrument.ElectricGuitar(),
            'brass': instrument.Trumpet(),  # music21 9.x 没有 Brass，使用 Trumpet
            'acoustic_drum': instrument.Percussion(),
            'electronic_drum': instrument.Percussion(),
            'acoustic_bass': instrument.AcousticBass(),
            'synth_bass': instrument.ElectricBass(),
            'cello_section': instrument.Violoncello(),  # music21 9.x Cello → Violoncello
            'contrabass': instrument.Contrabass(),
            'soft_percussion': instrument.Percussion()
        }

        return instrument_map.get(instrument_name, instrument.Piano())


class LeadVoice:
    """主旋律声部 - 支持事件驱动"""

    def __init__(self):
        self.music_mapper = MusicMapper()

    def generate(self, section_data: pd.DataFrame, music_section: MusicSection,
                motifs: List[Motif], events: List = None) -> VoicePart:
        """生成主旋律，在事件点添加特殊效果"""
        events = events or []

        # 自适应选择均线周期
        window = min(20, max(5, len(section_data) // 2))
        if f'ma{window}' not in section_data.columns:
            window = 20 if 'ma20' in section_data.columns else 5
        melody_data = section_data[f'ma{window}'].dropna()

        # 如果均线数据不足，使用收盘价
        if len(melody_data) < 3:
            melody_data = section_data['Close'].dropna()

        # 提取动机音符
        motif_notes = []
        for motif in motifs:
            if (music_section.start_date <= motif.start_date <= music_section.end_date):
                motif_notes.extend(motif.notes)

        # 映射价格到旋律
        melody_notes = self.music_mapper.map_price_to_melody(
            melody_data, music_section.mood, motif_notes
        )

        # 在事件点添加特殊效果
        if events and melody_notes:
            melody_notes = self._apply_event_effects(melody_notes, events, section_data)

        # 获取音色配置
        timbre_config = self.music_mapper.get_timbre_mapping(music_section.mood)

        return VoicePart(
            voice_type='lead',
            notes=melody_notes,
            instrument=timbre_config['lead'],
            volume=0.8,
            characteristics={
                'mood': music_section.mood,
                'complexity': music_section.characteristics.get('volatility', 0.5)
            }
        )

    def _apply_event_effects(self, notes: List[note.Note], events: List, section_data: pd.DataFrame) -> List[note.Note]:
        """在事件对应的音符位置添加特殊效果"""
        if not events or not notes:
            return notes

        # 将事件日期映射到音符索引
        data_dates = list(section_data.index)
        event_indices = set()

        for event in events:
            # 找到最接近的日期索引
            try:
                if event.date in data_dates:
                    idx = data_dates.index(event.date)
                    event_indices.add(min(idx, len(notes) - 1))
            except (ValueError, IndexError):
                continue

        # 在事件位置添加特殊效果
        for idx in event_indices:
            if idx < len(notes):
                music_note = notes[idx]

                # 根据事件类型添加效果
                if hasattr(event, 'event_type'):
                    event_type = event.event_type

                    if event_type in ['golden_cross', 'breakout', 'new_high']:
                        # 积极事件：增强力度，添加装饰音
                        music_note.volume.velocity = min(127, int(music_note.volume.velocity * 1.3))
                        music_note.articulations.append(articulations.Accent())
                        # 延长时值
                        music_note.duration.quarterLength *= 1.5

                    elif event_type in ['death_cross', 'breakdown', 'new_low']:
                        # 消极事件：渐弱，添加staccato
                        music_note.volume.velocity = int(music_note.volume.velocity * 0.7)
                        music_note.articulations.append(articulations.Staccato())

                    elif event_type == 'volume_spike':
                        # 成交量激增：颤音效果
                        intensity = getattr(event, 'intensity', 0.5)
                        music_note.volume.velocity = min(127, int(music_note.volume.velocity * (1 + intensity)))

        return notes


class HarmonyPad:
    """和声背景声部 - 支持事件驱动"""

    def __init__(self):
        self.music_mapper = MusicMapper()

    def generate(self, section_data: pd.DataFrame, music_section: MusicSection,
                motifs: List[Motif], events: List = None) -> VoicePart:
        """生成和声背景"""
        # 自适应选择均线周期
        short_window = min(20, max(5, len(section_data) // 2))
        long_window = min(60, max(10, len(section_data)))

        # 查找可用的均线列
        short_col = f'ma{short_window}' if f'ma{short_window}' in section_data.columns else 'ma20'
        long_col = f'ma{long_window}' if f'ma{long_window}' in section_data.columns else 'ma20'

        short_trend = section_data[short_col].dropna()
        long_trend = section_data[long_col].dropna()

        # 如果均线数据不足，使用收盘价
        if len(short_trend) < 3:
            short_trend = section_data['Close'].dropna()
        if len(long_trend) < 3:
            long_trend = section_data['Close'].dropna()

        # 映射趋势到和声
        harmony_chords = self.music_mapper.map_trend_to_harmony(
            short_trend, long_trend, music_section.mood
        )

        # 获取音色配置
        timbre_config = self.music_mapper.get_timbre_mapping(music_section.mood)

        return VoicePart(
            voice_type='harmony',
            notes=harmony_chords,
            instrument=timbre_config['harmony'],
            volume=0.6,
            characteristics={
                'mood': music_section.mood,
                'density': len(harmony_chords) / len(section_data)
            }
        )


class RhythmEngine:
    """节奏引擎声部 - 支持事件驱动"""

    def __init__(self):
        self.music_mapper = MusicMapper()

    def generate(self, section_data: pd.DataFrame, music_section: MusicSection,
                motifs: List[Motif], events: List = None) -> VoicePart:
        """生成节奏模式，在事件点加强节奏"""
        events = events or []

        # 使用成交量数据
        volume_data = section_data['Volume'].dropna()

        # 映射成交量到节奏
        rhythm_pattern = self.music_mapper.map_volume_to_rhythm(
            volume_data, music_section.mood
        )

        # 转换为音符
        rhythm_notes = self._convert_rhythm_to_notes(rhythm_pattern)

        # 在事件点添加节奏强调
        if events:
            rhythm_notes = self._apply_event_rhythm(rhythm_notes, events, len(section_data))

        # 获取音色配置
        timbre_config = self.music_mapper.get_timbre_mapping(music_section.mood)

        return VoicePart(
            voice_type='rhythm',
            notes=rhythm_notes,
            instrument=timbre_config['rhythm'],
            volume=0.7,
            characteristics={
                'mood': music_section.mood,
                'complexity': len(rhythm_pattern['kick']) + len(rhythm_pattern['snare'])
            }
        )

    def _apply_event_rhythm(self, notes: List[note.Note], events: List, data_len: int) -> List[note.Note]:
        """在事件位置加强节奏"""
        if not events or not notes:
            return notes

        # 计算事件位置比例
        event_positions = set()
        for i, event in enumerate(events):
            # 均匀分布事件位置
            pos = int((i / len(events)) * len(notes))
            event_positions.add(min(pos, len(notes) - 1))

        for pos in event_positions:
            if pos < len(notes):
                # 在事件位置增加力度
                notes[pos].volume.velocity = min(127, int(notes[pos].volume.velocity * 1.4))

        return notes
    
    def _convert_rhythm_to_notes(self, rhythm_pattern: Dict[str, List]) -> List[note.Note]:
        """将节奏模式转换为音符 - 使用正确的时间偏移"""
        rhythm_notes = []

        # 打击乐音高映射
        percussion_map = {
            'kick': 36,     # C2 - 底鼓
            'snare': 38,    # D2 - 军鼓
            'hihat': 42,    # F#2 - 踩
            'crash': 49     # C#3 - 镲片
        }

        # 细分粒度：每个数据点4个子节拍，每个子节拍 = 0.5拍（八分音符）
        sub_beat_duration = 0.5

        for instrument_type, beats in rhythm_pattern.items():
            pitch = percussion_map.get(instrument_type, 36)

            for beat in beats:
                drum_note = note.Note()
                drum_note.pitch.midi = pitch
                drum_note.duration.quarterLength = beat['duration']
                drum_note.volume.velocity = beat['velocity']

                # 将位置转换为实际时间偏移（八分音符粒度）
                offset = beat['position'] * sub_beat_duration
                drum_note.offset = offset

                # 打击乐总是断音
                drum_note.articulations.append(articulations.Staccato())

                rhythm_notes.append(drum_note)

        # 按时间位置排序
        rhythm_notes.sort(key=lambda x: getattr(x, 'offset', 0))

        return rhythm_notes


class BassLine:
    """低音线声部 - 支持事件驱动"""

    def __init__(self):
        self.music_mapper = MusicMapper()

    def generate(self, section_data: pd.DataFrame, music_section: MusicSection,
                motifs: List[Motif], events: List = None) -> VoicePart:
        """生成低音线，在事件点强调根音"""
        events = events or []

        # 使用收盘价和支撑阻力位
        price_data = section_data['Close'].dropna()

        # 这里需要从外部传入支撑阻力位，暂时使用空列表
        support_levels = []
        resistance_levels = []

        # 映射支撑阻力到低音
        bass_notes = self.music_mapper.map_support_resistance_to_bass(
            price_data, support_levels, resistance_levels, music_section.mood
        )

        # 在事件点添加强调
        if events and bass_notes:
            bass_notes = self._apply_event_bass(bass_notes, events, len(price_data))

        # 获取音色配置
        timbre_config = self.music_mapper.get_timbre_mapping(music_section.mood)

        return VoicePart(
            voice_type='bass',
            notes=bass_notes,
            instrument=timbre_config['bass'],
            volume=0.5,
            characteristics={
                'mood': music_section.mood,
                'stability': len(bass_notes) / len(section_data)
            }
        )

    def _apply_event_bass(self, notes: List[note.Note], events: List, data_len: int) -> List[note.Note]:
        """在事件位置加强低音"""
        if not events or not notes:
            return notes

        # 在事件位置添加低音强调
        for i, event in enumerate(events):
            pos = int((i / len(events)) * len(notes))
            if pos < len(notes):
                if hasattr(event, 'event_type') and event.event_type in ['golden_cross', 'breakout']:
                    # 积极事件：增强低音
                    notes[pos].volume.velocity = min(127, int(notes[pos].volume.velocity * 1.3))
                    # 延长时值
                    notes[pos].duration.quarterLength *= 1.5

        return notes


class MusicComposer:
    """音乐作曲器 - 主要的音乐创作控制器"""
    
    def __init__(self):
        self.orchestral_system = OrchestralSystem()
        self.technical_analyzer = TechnicalAnalyzer()
        self.music_mapper = MusicMapper()
        
        self.logger = logging.getLogger(__name__)
    
    def compose_full_piece(self, stock_data: pd.DataFrame,
                          stock_symbol: str = "STOCK") -> pretty_midi.PrettyMIDI:
        """
        创作完整的音乐作品 - 事件驱动版本

        Args:
            stock_data: 股票数据
            stock_symbol: 股票代码

        Returns:
            完整的MIDI对象
        """
        self.logger.info(f"开始创作 {stock_symbol} 的音乐作品")

        # 1. 技术分析（不清理NaN值，保留dataclass对象）
        analysis_result = self.technical_analyzer.analyze_stock_data(stock_data, sanitize=False)
        sections = analysis_result['sections']
        motifs = analysis_result['motifs']
        key_levels = analysis_result['key_levels']
        events = analysis_result.get('events', [])  # 获取事件列表

        self.logger.info(f"识别到 {len(sections)} 个音乐段落, {len(events)} 个关键事件")

        if not sections:
            self.logger.warning("未识别到任何音乐段落，将使用整体数据创作")
            # 如果没有段落，使用整个数据创建一个默认段落
            from .analyzer import MusicSection
            default_section = MusicSection(
                section_type='A',
                mood='bright',
                start_date=stock_data.index[0],
                end_date=stock_data.index[-1],
                confidence=0.5,
                characteristics={'volatility': 0.5}
            )
            sections = [default_section]

        # 2. 为每个段落创作音乐
        all_sections = []

        for i, section in enumerate(sections):
            self.logger.info(f"创作第 {i+1} 段: {section.section_type} ({section.mood})")

            # 为每个段落设置对应情绪的速度
            tempo_range = self.music_mapper.get_tempo_mapping(section.mood)
            section_tempo = int((tempo_range[0] + tempo_range[1]) / 2)
            tempo_mark = tempo.MetronomeMark(number=section_tempo)
            self.logger.info(f"  速度: {section_tempo} BPM")

            # 提取该段落内的事件
            section_events = [e for e in events
                            if section.start_date <= e.date <= section.end_date]

            # 创作四声部（传入事件）
            voices = self.orchestral_system.compose_section(
                section, stock_data, motifs, section_events
            )

            # 记录各声部音符数量
            for voice_name, voice_part in voices.items():
                self.logger.info(f"  声部 {voice_name}: {len(voice_part.notes)} 个音符")

            # 合并声部
            section_score = self.orchestral_system.merge_voices(voices)

            # 添加段落间隔（静音）
            if i > 0:
                rest = note.Rest()
                rest.duration.quarterLength = 2.0  # 2拍静音
                section_score.append(rest)

            all_sections.append(section_score)
        
        # 3. 合并所有段落（各段落的 tempo 已在循环中设置）
        full_score = stream.Stream()
        full_score.append(meter.TimeSignature('4/4'))
        full_score.append(Key('C'))
        
        # 添加各段落
        for section_score in all_sections:
            for element in section_score:
                full_score.append(element)
        
        # 4. 转换为MIDI
        midi_data = self._convert_to_midi(full_score)

        # 记录MIDI信息
        total_notes = sum(len(instrument.notes) for instrument in midi_data.instruments)
        self.logger.info(f"MIDI创作完成: {len(midi_data.instruments)} 个音轨, {total_notes} 个音符, 时长 {midi_data.get_end_time():.1f} 秒")
        return midi_data
    
    def _convert_to_midi(self, music21_score: stream.Stream) -> pretty_midi.PrettyMIDI:
        """将music21乐谱转换为pretty_midi对象"""
        import tempfile
        import os

        # music21 write('midi') 返回临时文件路径，或写入 BytesIO
        midi_result = music21_score.write('midi')

        if isinstance(midi_result, str) and os.path.exists(midi_result):
            # 返回的是文件路径
            midi_data = pretty_midi.PrettyMIDI(midi_result)
        else:
            # 返回的是 BytesIO 或其他格式，先保存到临时文件
            tmp_path = os.path.join(tempfile.gettempdir(), f'_compose_{id(music21_score)}.mid')
            music21_score.write('midi', fp=tmp_path)
            midi_data = pretty_midi.PrettyMIDI(tmp_path)
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

        return midi_data
    
    def save_midi_file(self, midi_data: pretty_midi.PrettyMIDI, filename: str):
        """保存MIDI文件"""
        midi_data.write(filename)
        self.logger.info(f"MIDI文件已保存: {filename}")
    
    def convert_to_audio(self, midi_data: pretty_midi.PrettyMIDI, 
                        audio_filename: str, sample_rate: int = 44100):
        """将MIDI转换为音频文件"""
        # 使用默认音源合成音频
        audio_data = midi_data.synthesize(fs=sample_rate)
        
        # 保存为WAV文件
        import soundfile as sf
        sf.write(audio_filename, audio_data, sample_rate)
        
        self.logger.info(f"音频文件已保存: {audio_filename}")


class SectionA:
    """A段（呈示部）专用创作器"""
    
    def __init__(self):
        self.music_mapper = MusicMapper()
    
    def generate_major_section(self, section_data: pd.DataFrame) -> List[note.Note]:
        """生成大调段落"""
        # 使用大调五声音阶
        scale = self.music_mapper._get_scale('major_pentatonic', 'C')
        
        # 平滑的旋律轮廓
        melody_data = section_data['ma20'].dropna()
        melody_notes = self.music_mapper.map_price_to_melody(melody_data, 'bright')
        
        return melody_notes
    
    def add_bright_chords(self, section_data: pd.DataFrame) -> List[chord.Chord]:
        """添加明亮和弦"""
        short_trend = section_data['ma20'].dropna()
        long_trend = section_data['ma120'].dropna()
        
        return self.music_mapper.map_trend_to_harmony(short_trend, long_trend, 'bright')


class SectionB:
    """B段（发展部）专用创作器"""
    
    def __init__(self):
        self.music_mapper = MusicMapper()
    
    def generate_tense_section(self, section_data: pd.DataFrame) -> List[note.Note]:
        """生成紧张段落"""
        # 使用弗里吉亚调式
        melody_data = section_data['ma20'].dropna()
        melody_notes = self.music_mapper.map_price_to_melody(melody_data, 'tense')
        
        return melody_notes
    
    def add_dissonant_pad(self, section_data: pd.DataFrame) -> List[chord.Chord]:
        """添加不和谐和声背景"""
        short_trend = section_data['ma20'].dropna()
        long_trend = section_data['ma120'].dropna()
        
        return self.music_mapper.map_trend_to_harmony(short_trend, long_trend, 'tense')


class SectionAprime:
    """A'段（再现部）专用创作器"""
    
    def __init__(self):
        self.music_mapper = MusicMapper()
    
    def generate_return_section(self, section_data: pd.DataFrame) -> List[note.Note]:
        """生成回归段落"""
        # 根据情绪选择调式
        avg_return = section_data['Close'].pct_change().mean()
        mood = 'bright' if avg_return > 0 else 'melancholy'
        
        melody_data = section_data['ma20'].dropna()
        melody_notes = self.music_mapper.map_price_to_melody(melody_data, mood)
        
        return melody_notes
    
    def add_final_chords(self, section_data: pd.DataFrame, mood: str) -> List[chord.Chord]:
        """添加最终和弦"""
        short_trend = section_data['ma20'].dropna()
        long_trend = section_data['ma120'].dropna()
        
        return self.music_mapper.map_trend_to_harmony(short_trend, long_trend, mood)
