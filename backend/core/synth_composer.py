"""
BTC 精准模仿合成器 v15.0 - 情绪表达版

v14.0问题:
情绪表达不明显 - 股价上升/下降/横盘的音乐变化不够清晰

v15.0改进:
基于BTC视频分析:
- 0-10s: 低频195Hz, 低能量0.0286, 低起音2.6/秒 (平静)
- 10-20s: 频谱409Hz, 能量0.0866, 起音5.7/秒 (活跃)
- 50-60s: 频谱1007Hz, 能量0.1086 (高潮)

情绪映射:
1. 亮度(频谱质心): 横盘低频(200Hz) -> 上升中频(600Hz) -> 高潮高频(1000Hz)
2. 响度(RMS): 横盘安静(0.03) -> 上升中等(0.07) -> 高潮响亮(0.11)
3. 活跃度(起音密度): 横盘稀疏 -> 上升密集
4. 和弦类型: 上升大和弦(maj7) -> 下降小和弦(min7)
5. 乐器层数: 横盘2层 -> 高潮5层
"""

import numpy as np
import soundfile as sf
from typing import List, Tuple, Dict
from scipy import signal


class BTCComposerV15:
    """
    BTC 视频精准模仿合成器 v15.0
    情绪表达 - 亮度/响度/活跃度三重映射
    """

    def __init__(self, sample_rate: int = 44100):
        self.sample_rate = sample_rate
        self.bpm = 112.3
        self.beat_duration = 60.0 / self.bpm

        # 关键: 加快节奏，更密集的音符
        self.note_interval = 0.15  # 从0.175s加快到0.15s

        # 调性
        self.key_root = 43  # G2
        self.scale = [0, 2, 4, 5, 7, 9, 11]

        # 音符持续时间 - 创造适度重叠
        self.note_duration = 0.28

        # 琶音模式
        self.arpeggio_patterns = {
            'up': [0, 1, 2, 3, 2, 1],      # 上行
            'down': [3, 2, 1, 0, 1, 2],     # 下行
            'updown': [0, 1, 2, 3, 2, 1],   # 上下来回
            'random': [0, 2, 1, 3, 0, 2]    # 跳跃
        }

    def get_chord_notes(self, root: int, chord_type: str = 'major') -> List[int]:
        """获取和弦音符"""
        if chord_type == 'major':
            return [root, root + 4, root + 7, root + 12]
        elif chord_type == 'minor':
            return [root, root + 3, root + 7, root + 12]
        elif chord_type == 'maj7':
            return [root, root + 4, root + 7, root + 11]
        elif chord_type == 'min7':
            return [root, root + 3, root + 7, root + 10]
        elif chord_type == 'add9':
            return [root, root + 4, root + 7, root + 14]
        elif chord_type == 'maj9':  # v16.0: 添加maj9和弦
            return [root, root + 4, root + 7, root + 11, root + 14]
        else:
            return [root, root + 4, root + 7]

    def generate_piano_emotion(self, note: int, params: Dict) -> np.ndarray:
        """v15.0: 情绪感钢琴"""
        duration = self.note_duration
        n_samples = int(self.sample_rate * duration)
        t = np.arange(n_samples) / self.sample_rate

        freq = 440 * (2 ** ((note - 69) / 12))
        phase = 2 * np.pi * freq * t

        # 根据情绪调整谐波
        brightness = params.get('brightness', 500)
        n_harmonics = 4 if brightness < 400 else 8 if brightness < 800 else 12

        # v16.0: 应用谐波增强
        harmonic_boost = params.get('harmonic_boost', 1.0)
        n_harmonics = int(n_harmonics * harmonic_boost)

        wave = np.zeros(n_samples)
        for n in range(1, n_harmonics + 1):
            # 亮度越高，高频谐波越强 (v16.0: 增强爆发时的谐波)
            harmonic_weight = (1.0 / n**0.8) * (1.0 if n < 4 else brightness / 1000) * harmonic_boost
            wave += harmonic_weight * np.sin(phase * n) * np.exp(-t * n * 1.5)

        # 滤波 - 根据亮度调整截止频率
        nyquist = self.sample_rate / 2
        cutoff = params.get('cutoff_freq', 4000)
        b, a = signal.butter(2, min(cutoff, 8000) / nyquist, btype='low')
        wave = signal.filtfilt(b, a, wave)

        # 包络 - 根据活跃度调整
        envelope = np.ones(n_samples)
        activity = params.get('activity', 4)
        attack = int(0.01 * self.sample_rate)
        decay = int(0.08 * self.sample_rate) if activity > 4 else int(0.15 * self.sample_rate)
        release = int(0.1 * self.sample_rate)

        sustain_level = 0.3 if params.get('is_strong') else 0.15

        attack = min(attack, n_samples // 4)
        decay = min(decay, n_samples // 4)
        release = min(release, n_samples - attack - decay)

        if attack > 0:
            envelope[:attack] = np.linspace(0, 1, attack)
        if decay > 0:
            envelope[attack:attack+decay] = np.linspace(1, sustain_level, decay)

        sustain_start = attack + decay
        sustain_samples = n_samples - sustain_start - release
        if sustain_samples > 0:
            envelope[sustain_start:sustain_start+sustain_samples] = sustain_level

        if release > 0:
            envelope[-release:] = np.linspace(sustain_level, 0, release)

        # 根据目标RMS调整音量
        target_rms = params.get('target_rms', 0.05)
        volume = target_rms * 15  # 放大系数

        return wave * envelope * volume

    def generate_strings(self, notes: List[int], intensity: float) -> np.ndarray:
        """弦乐层 - 宽广持续"""
        duration = self.note_duration
        n_samples = int(self.sample_rate * duration)

        mixed = np.zeros(n_samples)
        for note in notes:
            freq = 440 * (2 ** ((note - 69) / 12))
            t = np.arange(n_samples) / self.sample_rate

            # 弦乐: 失谐锯齿波
            wave = np.zeros(n_samples)
            for detune in [-0.003, 0, 0.003]:
                detuned_freq = freq * (1 + detune)
                phase = 2 * np.pi * detuned_freq * t
                saw = np.zeros(n_samples)
                for n in range(1, 6):
                    saw += (1.0 / n) * np.sin(phase * n) * (0.9 ** n)
                wave += saw / 3

            # 低通滤波
            nyquist = self.sample_rate / 2
            b, a = signal.butter(2, 3000 / nyquist, btype='low')
            wave = signal.filtfilt(b, a, wave)

            mixed += wave

        mixed = mixed / len(notes)

        # 长包络
        envelope = np.ones(n_samples)
        attack = int(0.3 * self.sample_rate)
        release = int(0.5 * self.sample_rate)

        attack = min(attack, n_samples // 2)
        release = min(release, n_samples - attack)

        if attack > 0:
            envelope[:attack] = np.linspace(0, 1, attack)
        if release > 0:
            envelope[-release:] = np.linspace(1, 0, release)

        return mixed * envelope * intensity * 0.3

    def generate_wind(self, note: int, intensity: float) -> np.ndarray:
        """管乐层 - 呼吸感"""
        duration = self.note_duration
        n_samples = int(self.sample_rate * duration)
        t = np.arange(n_samples) / self.sample_rate

        freq = 440 * (2 ** ((note - 69) / 12))
        phase = 2 * np.pi * freq * t

        # 管乐音色: 方波 + 轻微噪声
        wave = np.sign(np.sin(phase)) * 0.5
        for n in range(3, 10, 2):
            wave += np.sign(np.sin(phase * n)) * (1.0 / n) * 0.3

        # 添加呼吸噪声
        breath = np.random.randn(n_samples) * 0.05
        nyquist = self.sample_rate / 2
        b, a = signal.butter(2, 1000 / nyquist, btype='low')
        breath = signal.filtfilt(b, a, breath)
        wave = wave * 0.9 + breath * 0.1

        # 带通滤波
        b, a = signal.butter(2, [400 / nyquist, 3000 / nyquist], btype='band')
        wave = signal.filtfilt(b, a, wave)

        # ADSR
        envelope = np.ones(n_samples)
        attack = int(0.15 * self.sample_rate)
        decay = int(0.2 * self.sample_rate)
        release = int(0.2 * self.sample_rate)

        sustain_level = 0.6

        attack = min(attack, n_samples // 4)
        decay = min(decay, n_samples // 4)
        release = min(release, n_samples - attack - decay)

        if attack > 0:
            envelope[:attack] = np.linspace(0, 1, attack)
        if decay > 0:
            envelope[attack:attack+decay] = np.linspace(1, sustain_level, decay)

        sustain_start = attack + decay
        sustain_samples = n_samples - sustain_start - release
        if sustain_samples > 0:
            envelope[sustain_start:sustain_start+sustain_samples] = sustain_level

        if release > 0:
            envelope[-release:] = np.linspace(sustain_level, 0, release)

        return wave * envelope * intensity * 0.25

    def generate_sub_bass(self, root: int, intensity: float) -> np.ndarray:
        """Sub-bass层"""
        duration = self.note_duration
        n_samples = int(self.sample_rate * duration)
        t = np.arange(n_samples) / self.sample_rate

        freq = 440 * (2 ** ((root - 69 - 12) / 12))
        phase = 2 * np.pi * freq * t

        wave = np.sin(phase) * 0.8
        wave += np.sin(phase * 2) * 0.2

        nyquist = self.sample_rate / 2
        b, a = signal.butter(4, 80 / nyquist, btype='low')
        wave = signal.filtfilt(b, a, wave)

        envelope = np.ones(n_samples)
        attack = int(0.1 * self.sample_rate)
        release = int(0.3 * self.sample_rate)

        attack = min(attack, n_samples // 3)
        release = min(release, n_samples - attack)

        if attack > 0:
            envelope[:attack] = np.linspace(0, 1, attack)
        if release > 0:
            envelope[-release:] = np.linspace(1, 0, release)

        return wave * envelope * intensity * 0.35

    def generate_ambience(self, intensity: float) -> np.ndarray:
        """氛围层"""
        duration = self.note_duration
        n_samples = int(self.sample_rate * duration)

        noise = np.random.randn(n_samples)
        fft = np.fft.rfft(noise)
        freqs = np.fft.rfftfreq(n_samples, 1/self.sample_rate)
        freqs[0] = 1
        pink_filter = 1 / np.sqrt(freqs)
        fft = fft * pink_filter
        noise = np.fft.irfft(fft, n_samples)

        nyquist = self.sample_rate / 2
        b, a = signal.butter(2, 5000 / nyquist, btype='high')
        noise = signal.filtfilt(b, a, noise)

        envelope = np.ones(n_samples)
        attack = int(0.5 * self.sample_rate)
        release = int(1.0 * self.sample_rate)

        attack = min(attack, n_samples // 2)
        release = min(release, n_samples - attack)

        if attack > 0:
            envelope[:attack] = np.linspace(0, 1, attack)
        if release > 0:
            envelope[-release:] = np.linspace(1, 0, release)

        return noise * envelope * intensity * 0.1

    def map_emotion_params(self, price: float, trend: float, price_position: float,
                           beat_pos: int, note_in_chord: int, consecutive_up: int = 0,
                           prev_emotion: str = 'flat') -> Dict:
        """
        v16.1情绪映射系统 - 平滑过渡版

        情绪状态:
        - 横盘(flat): trend接近0 -> 低频、安静、稀疏
        - 上升(rising): trend > 0 -> 中高频、中等响度、密集
        - 高潮(peak): 高位上涨 -> 高频、响亮
        - 爆发(surge): 历史新高 -> 更高频、更响亮
        - 下降(down): trend < 0 -> 小调、渐弱
        """
        # v16.1: 基础情绪判定（更宽松的阈值）
        if price_position > 0.95 and trend > 0:
            emotion = 'surge'
        elif trend > 0.04 or (price_position > 0.8 and trend > 0):
            emotion = 'peak'
        elif trend > 0.01:
            emotion = 'rising'
        elif trend < -0.06:
            emotion = 'crash'
        elif trend < -0.015:
            emotion = 'falling'
        else:
            emotion = 'flat'

        # v16.1: 降低亮度避免刺耳（surge从1400降到1000）
        brightness_map = {
            'flat': 200,
            'falling': 280,
            'rising': 450,
            'peak': 700,
            'surge': 900,
            'crash': 150
        }
        brightness = brightness_map[emotion]

        # v16.1: 平滑响度映射
        loudness_map = {
            'flat': 0.03,
            'falling': 0.05,
            'rising': 0.07,
            'peak': 0.10,
            'surge': 0.12,
            'crash': 0.04
        }
        target_rms = loudness_map[emotion]

        # v16.1: 平滑活跃度
        activity_map = {
            'flat': 2.5,
            'falling': 3.0,
            'rising': 4.5,
            'peak': 5.5,
            'surge': 6.5,
            'crash': 3.5
        }
        activity = activity_map[emotion]

        # v16.0: 和弦类型映射（增加爆发和弦）
        chord_map = {
            'flat': 'major',
            'falling': 'minor',
            'rising': 'add9',
            'peak': 'maj7',
            'surge': 'maj9',  # 爆发：maj9更开阔
            'crash': 'min7'
        }
        chord_type = chord_map[emotion]

        # v16.0: 音高八度映射（爆发和峰值更高）
        if emotion == 'surge':
            octave = 3  # 最高
        elif emotion == 'peak':
            octave = 2
        elif emotion == 'rising':
            octave = 1
        elif emotion == 'flat':
            octave = 0
        elif emotion == 'falling':
            octave = 0
        else:  # crash
            octave = -1

        # v16.0: 乐器层数映射（爆发时全部层+强调）
        layers_map = {
            'flat': 2,
            'falling': 3,
            'rising': 4,
            'peak': 5,
            'surge': 5,       # 爆发：全部+增强
            'crash': 2
        }
        n_layers = layers_map[emotion]

        # 计算根音
        base_note = self.key_root + octave * 12
        chord_notes = self.get_chord_notes(base_note, chord_type)

        # v16.0: 根据情绪调整琶音模式（爆发时更激昂）
        if emotion == 'surge':
            pattern = [0, 2, 3, 2, 1, 3, 0]  # 更宽的琶音，更有张力
        elif emotion == 'peak':
            pattern = [0, 1, 2, 3, 2, 1, 0]
        else:
            pattern = [0, 1, 2, 1, 0, 2]
        note_idx = pattern[note_in_chord % len(pattern)]
        melody_note = chord_notes[note_idx % len(chord_notes)]

        # v16.0: 强弱拍增强
        is_strong = (beat_pos == 0) or emotion in ['surge', 'peak']

        # 根据亮度计算截止频率
        cutoff_freq = brightness * 2

        # v16.1: 降低谐波增强，避免刺耳
        harmonic_boost = 1.2 if emotion == 'surge' else (1.1 if emotion == 'peak' else 1.0)

        return {
            'melody_note': melody_note,
            'chord_notes': chord_notes,
            'chord_type': chord_type,
            'emotion': emotion,
            'brightness': brightness,
            'target_rms': target_rms,
            'activity': activity,
            'n_layers': n_layers,
            'cutoff_freq': cutoff_freq,
            'is_strong': is_strong,
            'octave': octave,
            'harmonic_boost': harmonic_boost
        }

    def compose(self, stock_data, stock_symbol: str = "STOCK", return_time_mapping: bool = False):
        """v16.0: 创作音乐 - 增强上涨情绪表达版

        Args:
            stock_data: 股票数据DataFrame
            stock_symbol: 股票代码
            return_time_mapping: 是否返回时间映射表，默认False保持向后兼容

        Returns:
            如果return_time_mapping=False: 返回wav文件路径(str)
            如果return_time_mapping=True: 返回字典{'wav_path': str, 'time_mapping': list}
        """
        import logging
        logger = logging.getLogger(__name__)
        logger.info(f"BTC v16.0 情绪表达版（增强上涨） {stock_symbol}")

        closes = stock_data['Close'].astype(float).values
        n_points = len(closes)

        # 计算趋势
        changes = np.diff(closes) / closes[:-1]
        changes = np.append(changes, 0)

        window = min(5, n_points // 10)
        if window > 1:
            trend = np.convolve(changes, np.ones(window)/window, mode='same')
        else:
            trend = changes

        price_min = np.min(closes)
        price_max = np.max(closes)
        price_range = price_max - price_min if price_max != price_min else 1

        # 根据情绪活跃度调整音符密度
        max_duration = 60

        # 计算总音符数
        total_notes = int(max_duration / self.note_interval)
        notes_per_point = 6
        n_points = min(n_points, total_notes // notes_per_point + 1)

        # 取最近的数据点（最新的股价趋势）
        closes = closes[-n_points:]
        trend = trend[-n_points:]

        logger.info(f"BTC v16.0: {n_points}数据点, 预计{n_points * notes_per_point}音符")

        total_samples = int(max_duration * self.sample_rate)
        final_audio = np.zeros(total_samples)

        # 记录情绪变化
        emotion_history = []

        # v15.1: 记录时间映射表
        time_mapping = []

        note_idx = 0
        consecutive_up = 0  # v16.0: 记录连续上涨天数
        for i in range(n_points):
            price = closes[i]
            t = trend[i]
            price_position = (price - price_min) / price_range

            # v16.0: 更新连续上涨计数
            if t > 0:
                consecutive_up += 1
            else:
                consecutive_up = 0

            # v15.1: 记录这个数据点的起始时间
            data_point_start_time = note_idx * self.note_interval

            for j in range(notes_per_point):
                beat_pos = j % 4
                note_in_chord = j

                # v16.0: 使用情绪映射（传入连续上涨天数）
                params = self.map_emotion_params(price, t, price_position,
                                                  beat_pos, note_in_chord, consecutive_up)

                emotion_history.append(params['emotion'])

                # 根据情绪状态选择乐器层
                n_layers = params['n_layers']

                # 生成各层
                target_samples = int(self.note_duration * self.sample_rate)
                mixed = np.zeros(target_samples)

                # v16.0: 根据情绪增强乐器强度
                # v16.1: 降低乐器增强幅度，避免刺耳
                boost = 1 + (params.get('harmonic_boost', 1.0) - 1) * 0.3  # 仅30%的增强效果

                # 1. 钢琴 (主旋律) - 始终存在，音量稳定
                piano = self.generate_piano_emotion(params['melody_note'], params)
                if len(piano) < target_samples:
                    piano.resize(target_samples, refcheck=False)
                mixed += piano * 0.4  # v16.1: 钢琴音量不随boost变化，保持稳定

                # 2. Sub-bass - 始终存在，音量稳定
                sub_bass = self.generate_sub_bass(params['chord_notes'][0], params.get('target_rms', 0.05) * 7)
                if len(sub_bass) < target_samples:
                    sub_bass.resize(target_samples, refcheck=False)
                mixed += sub_bass * 0.25  # v16.1: 低音音量稳定

                # 3. 弦乐 (rising及以上) - v16.1: 降低增强幅度
                if n_layers >= 3:
                    strings = self.generate_strings(params['chord_notes'], params.get('target_rms', 0.05) * 10)
                    if len(strings) < target_samples:
                        strings.resize(target_samples, refcheck=False)
                    mixed += strings * 0.20 * boost  # boost已降低

                # 4. 管乐 (rising和peak) - v16.1: 降低增强幅度
                if n_layers >= 4:
                    wind = self.generate_wind(params['melody_note'] + 12, params.get('target_rms', 0.05) * 8)
                    if len(wind) < target_samples:
                        wind.resize(target_samples, refcheck=False)
                    mixed += wind * 0.10 * boost  # boost已降低

                # 5. 氛围 (peak和surge) - v16.1: 降低增强幅度
                if n_layers >= 5:
                    ambience = self.generate_ambience(params.get('target_rms', 0.05) * 5)
                    if len(ambience) < target_samples:
                        ambience.resize(target_samples, refcheck=False)
                    mixed += ambience * 0.05 * boost  # boost已降低

                # 叠加
                start_sample = int(note_idx * self.note_interval * self.sample_rate)
                end_sample = min(start_sample + len(mixed), total_samples)

                if start_sample < total_samples:
                    mixed_len = end_sample - start_sample
                    final_audio[start_sample:end_sample] += mixed[:mixed_len]

                note_idx += 1

            # v15.1: 记录这个数据点的时间映射
            # 数据点i对应的时间范围是从data_point_start_time到note_idx * self.note_interval
            # 最后一个数据点要包含最后一个音符的完整持续时间
            if i == n_points - 1:
                # 最后一个数据点：包含最后一个音符的完整持续时间
                data_point_end_time = note_idx * self.note_interval + self.note_duration
            else:
                data_point_end_time = note_idx * self.note_interval
            time_mapping.append({
                'data_index': i,
                'audio_start_time': round(data_point_start_time, 3),
                'audio_end_time': round(data_point_end_time, 3),
                'emotion': params['emotion']  # 记录该数据点的情绪
            })

        # 输出情绪统计
        from collections import Counter
        emotion_counts = Counter(emotion_history)
        logger.info(f"情绪分布: {dict(emotion_counts)}")

        # 后期处理
        final_audio = np.tanh(final_audio * 0.7)

        nyquist = self.sample_rate / 2
        b, a = signal.butter(2, 25 / nyquist, btype='high')
        final_audio = signal.filtfilt(b, a, final_audio)

        peak = np.max(np.abs(final_audio))
        if peak > 0:
            final_audio = final_audio / peak * 0.9

        import tempfile
        import os
        wav_path = os.path.join(tempfile.gettempdir(), f"{stock_symbol}_btcv16.wav")
        sf.write(wav_path, final_audio, self.sample_rate)

        logger.info(f"BTC v16.0 保存到: {wav_path}")

        # v15.1: 根据return_time_mapping返回不同格式
        if return_time_mapping:
            return {
                'wav_path': wav_path,
                'time_mapping': time_mapping
            }
        return wav_path


class SynthesizerComposer:
    """兼容接口"""

    def __init__(self, sample_rate: int = 44100):
        self.composer = BTCComposerV15(sample_rate)

    def compose(self, stock_data, stock_symbol: str = "STOCK", return_time_mapping: bool = False):
        """创作音乐

        Args:
            stock_data: 股票数据
            stock_symbol: 股票代码
            return_time_mapping: 是否返回时间映射表

        Returns:
            wav路径或包含路径和时间映射的字典
        """
        return self.composer.compose(stock_data, stock_symbol, return_time_mapping)


if __name__ == '__main__':
    import pandas as pd
    import numpy as np
    import os

    print("=" * 60)
    print("BTC 合成器 v15.0 - 情绪表达版")
    print("=" * 60)
    print("\nv14.0问题 -> v15.0修复:")
    print("  情绪不明显 -> 三重映射(亮度/响度/活跃度)")
    print("  横盘: 低频200Hz/安静/稀疏")
    print("  上升: 中频600Hz/中等/密集")
    print("  高潮: 高频1000Hz/响亮/非常密集")
    print("  乐器层数随情绪变化")
    print()

    dates = pd.date_range(start='2023-01-01', periods=100, freq='D')
    np.random.seed(42)

    trend = np.concatenate([
        np.linspace(0, 5, 20),
        np.linspace(5, 30, 15),
        np.linspace(30, 25, 20),
        np.linspace(25, 80, 15),
        np.linspace(80, 40, 15),
        np.linspace(40, 60, 15),
    ])[:100]
    prices = 100 + trend + np.random.randn(100) * 2

    df = pd.DataFrame({
        'Close': prices,
        'Volume': np.random.randint(1000000, 10000000, 100)
    }, index=dates)

    composer = SynthesizerComposer()
    wav_path = composer.compose(df, "BTC_V15_TEST")

    import soundfile as sf
    audio, sr = sf.read(wav_path)
    print(f"\n✅ BTC v14.0 已生成!")
    print(f"路径: {wav_path}")
    print(f"时长: {len(audio)/sr:.1f}秒")
    print(f"大小: {os.path.getsize(wav_path)/1024:.0f}KB")
    print("=" * 60)
