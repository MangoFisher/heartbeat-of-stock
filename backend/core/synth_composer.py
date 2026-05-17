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
from scipy.signal import find_peaks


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
        """获取和弦音符 - v17.0添加减和弦"""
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
        elif chord_type == 'maj9':
            return [root, root + 4, root + 7, root + 11, root + 14]
        elif chord_type == 'diminished':  # v17.0: 减和弦
            return [root, root + 3, root + 6, root + 12]
        else:
            return [root, root + 4, root + 7]

    def generate_piano_emotion_v17(self, note: int, params: Dict) -> np.ndarray:
        """v17.0: 情绪感钢琴 - 增强版"""
        # 使用统一的 note_duration 确保数组长度一致
        duration = self.note_duration
        n_samples = int(self.sample_rate * duration)
        t = np.arange(n_samples) / self.sample_rate

        freq = 440 * (2 ** ((note - 69) / 12))
        phase = 2 * np.pi * freq * t

        # v17.0: 根据情绪调整谐波
        brightness = params.get('brightness', 500)
        emotion = params.get('emotion', 'flat')

        # 不同情绪使用不同的谐波结构
        if emotion in ['rising', 'peak', 'surge']:
            # 上涨：明亮、丰富谐波，但surge时减少高频谐波避免刺耳
            if emotion == 'surge':
                n_harmonics = 7  # v17.6: 从10降到7，减少刺耳感
            else:
                n_harmonics = 10 if brightness > 600 else 6
            decay_factor = 1.2
        elif emotion in ['falling', 'crash']:
            # 下跌：暗淡、较少谐波
            n_harmonics = 4
            decay_factor = 2.0  # 快速衰减
        else:
            # 横盘：中等谐波
            n_harmonics = 5
            decay_factor = 1.5

        harmonic_boost = params.get('harmonic_boost', 1.0)
        n_harmonics = int(n_harmonics * harmonic_boost)

        wave = np.zeros(n_samples)
        for n in range(1, n_harmonics + 1):
            harmonic_weight = (1.0 / n**decay_factor) * (1.0 if n < 4 else brightness / 1000) * harmonic_boost
            wave += harmonic_weight * np.sin(phase * n) * np.exp(-t * n * 1.5)

        # 滤波
        nyquist = self.sample_rate / 2
        cutoff = params.get('cutoff_freq', 4000)
        b, a = signal.butter(2, min(cutoff, 8000) / nyquist, btype='low')
        wave = signal.filtfilt(b, a, wave)

        # v17.0: 根据情绪调整包络
        envelope = np.ones(n_samples)
        activity = params.get('activity', 4)

        # 不同情绪不同的ADSR（但保持总长度不变）
        if emotion == 'crash':
            # 崩盘：快速起音，快速衰减
            attack = int(0.005 * self.sample_rate)
            decay = int(0.05 * self.sample_rate)
            sustain_level = 0.1
        elif emotion in ['rising', 'peak', 'surge']:
            # 上涨：较长起音，饱满持续
            attack = int(0.02 * self.sample_rate)
            decay = int(0.1 * self.sample_rate)
            sustain_level = 0.4
        else:
            # 横盘/下跌：中等包络
            attack = int(0.015 * self.sample_rate)
            decay = int(0.08 * self.sample_rate)
            sustain_level = 0.25

        release = int(0.1 * self.sample_rate)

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
        volume = target_rms * 25  # v17.5: 提高基础音量

        return wave * envelope * volume

    def generate_sub_bass_v17(self, root: int, params: Dict) -> np.ndarray:
        """v17.0: Sub-bass - 根据情绪调整"""
        # 使用统一的 duration
        duration = self.note_duration
        n_samples = int(self.sample_rate * duration)
        t = np.arange(n_samples) / self.sample_rate

        emotion = params.get('emotion', 'flat')

        # 下跌时降低根音（八度调整）
        if emotion in ['falling', 'crash']:
            root = root - 12  # 降一个八度

        freq = 440 * (2 ** ((root - 69 - 12) / 12))
        phase = 2 * np.pi * freq * t

        wave = np.sin(phase) * 0.8
        wave += np.sin(phase * 2) * 0.2

        nyquist = self.sample_rate / 2
        b, a = signal.butter(4, 80 / nyquist, btype='low')
        wave = signal.filtfilt(b, a, wave)

        # v17.0: 根据情绪调整包络
        envelope = np.ones(n_samples)
        if emotion == 'crash':
            attack = int(0.05 * self.sample_rate)
            release = int(0.2 * self.sample_rate)
        elif emotion in ['rising', 'peak', 'surge']:
            attack = int(0.1 * self.sample_rate)
            release = int(0.4 * self.sample_rate)
        else:
            attack = int(0.1 * self.sample_rate)
            release = int(0.3 * self.sample_rate)

        attack = min(attack, n_samples // 3)
        release = min(release, n_samples - attack)

        if attack > 0:
            envelope[:attack] = np.linspace(0, 1, attack)
        if release > 0:
            envelope[-release:] = np.linspace(1, 0, release)

        target_rms = params.get('target_rms', 0.05)
        return wave * envelope * target_rms * 15  # v17.5: 调整低音音量

    def generate_strings_v17(self, notes: List[int], params: Dict) -> np.ndarray:
        """v17.0: 弦乐层 - 根据情绪调整"""
        emotion = params.get('emotion', 'flat')

        # 横盘和下跌时弦乐更柔和
        if emotion == 'flat':
            intensity = 0.6
            detune_range = 0.002
        elif emotion in ['falling', 'crash']:
            intensity = 0.5
            detune_range = 0.005  # 下跌时更多失谐
        else:
            intensity = 1.0
            detune_range = 0.003

        # 使用统一的 duration
        duration = self.note_duration
        n_samples = int(self.sample_rate * duration)

        mixed = np.zeros(n_samples)
        for note_val in notes:
            freq = 440 * (2 ** ((note_val - 69) / 12))
            t = np.arange(n_samples) / self.sample_rate

            wave = np.zeros(n_samples)
            for detune in [-detune_range, 0, detune_range]:
                detuned_freq = freq * (1 + detune)
                phase = 2 * np.pi * detuned_freq * t
                saw = np.zeros(n_samples)
                for n in range(1, 6):
                    saw += (1.0 / n) * np.sin(phase * n) * (0.9 ** n)
                wave += saw / 3

            nyquist = self.sample_rate / 2
            cutoff = 2000 if emotion in ['falling', 'crash'] else 3000
            b, a = signal.butter(2, cutoff / nyquist, btype='low')
            wave = signal.filtfilt(b, a, wave)

            mixed += wave

        mixed = mixed / len(notes)

        # 长包络
        envelope = np.ones(n_samples)
        if emotion in ['rising', 'peak', 'surge']:
            attack = int(0.4 * self.sample_rate)
            release = int(0.6 * self.sample_rate)
        else:
            attack = int(0.3 * self.sample_rate)
            release = int(0.5 * self.sample_rate)

        attack = min(attack, n_samples // 2)
        release = min(release, n_samples - attack)

        if attack > 0:
            envelope[:attack] = np.linspace(0, 1, attack)
        if release > 0:
            envelope[-release:] = np.linspace(1, 0, release)

        target_rms = params.get('target_rms', 0.05)
        return mixed * envelope * target_rms * 10 * intensity

    def generate_wind_v17(self, note: int, params: Dict) -> np.ndarray:
        """v17.0: 管乐层 - 根据情绪调整"""
        emotion = params.get('emotion', 'flat')
        # 使用统一的 duration
        duration = self.note_duration
        n_samples = int(self.sample_rate * duration)
        t = np.arange(n_samples) / self.sample_rate

        freq = 440 * (2 ** ((note - 69) / 12))
        phase = 2 * np.pi * freq * t

        # 不同情绪不同的音色
        if emotion in ['falling', 'crash']:
            # 下跌：更多噪声，更像风
            wave = np.sign(np.sin(phase)) * 0.3
            noise_level = 0.15
            breath_filter = 800
        elif emotion in ['rising', 'peak', 'surge']:
            # 上涨：明亮管乐
            wave = np.sign(np.sin(phase)) * 0.7
            for n in range(3, 10, 2):
                wave += np.sign(np.sin(phase * n)) * (1.0 / n) * 0.5
            noise_level = 0.03
            breath_filter = 1500
        else:
            # 横盘
            wave = np.sign(np.sin(phase)) * 0.5
            for n in range(3, 10, 2):
                wave += np.sign(np.sin(phase * n)) * (1.0 / n) * 0.3
            noise_level = 0.05
            breath_filter = 1000

        # 添加呼吸噪声
        breath = np.random.randn(n_samples) * noise_level
        nyquist = self.sample_rate / 2
        b, a = signal.butter(2, breath_filter / nyquist, btype='low')
        breath = signal.filtfilt(b, a, breath)
        wave = wave * 0.9 + breath * 0.1

        # 带通滤波
        if emotion in ['falling', 'crash']:
            b, a = signal.butter(2, [300 / nyquist, 2000 / nyquist], btype='band')
        else:
            b, a = signal.butter(2, [400 / nyquist, 3000 / nyquist], btype='band')
        wave = signal.filtfilt(b, a, wave)

        # ADSR
        envelope = np.ones(n_samples)
        if emotion == 'crash':
            attack = int(0.1 * self.sample_rate)
            decay = int(0.15 * self.sample_rate)
            sustain_level = 0.4
            release = int(0.15 * self.sample_rate)
        elif emotion in ['rising', 'peak', 'surge']:
            attack = int(0.15 * self.sample_rate)
            decay = int(0.2 * self.sample_rate)
            sustain_level = 0.7
            release = int(0.25 * self.sample_rate)
        else:
            attack = int(0.15 * self.sample_rate)
            decay = int(0.2 * self.sample_rate)
            sustain_level = 0.6
            release = int(0.2 * self.sample_rate)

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

        target_rms = params.get('target_rms', 0.05)
        return wave * envelope * target_rms * 8

    def generate_ambience_v17(self, params: Dict) -> np.ndarray:
        """v17.0: 氛围层 - 根据情绪调整"""
        emotion = params.get('emotion', 'flat')
        # 使用统一的 duration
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

        # 不同情绪不同的高通滤波
        if emotion in ['falling', 'crash']:
            cutoff = 8000  # 下跌时更多高频噪声
        elif emotion in ['rising', 'peak', 'surge']:
            cutoff = 4000
        else:
            cutoff = 5000

        b, a = signal.butter(2, cutoff / nyquist, btype='high')
        noise = signal.filtfilt(b, a, noise)

        # 包络
        envelope = np.ones(n_samples)
        attack = int(0.5 * self.sample_rate)
        release = int(1.0 * self.sample_rate)

        attack = min(attack, n_samples // 2)
        release = min(release, n_samples - attack)

        if attack > 0:
            envelope[:attack] = np.linspace(0, 1, attack)
        if release > 0:
            envelope[-release:] = np.linspace(1, 0, release)

        target_rms = params.get('target_rms', 0.05)
        intensity = 0.8 if emotion in ['falling', 'crash'] else 1.0
        return noise * envelope * target_rms * 5 * intensity

    def generate_drum_beat(self, params: Dict) -> np.ndarray:
        """v17.5: 节奏鼓点 - 始终存在，提供稳定节奏感"""
        emotion = params.get('emotion', 'flat')
        activity = params.get('activity', 3)

        duration = self.note_duration
        n_samples = int(self.sample_rate * duration)
        t = np.arange(n_samples) / self.sample_rate

        # 根据情绪调整鼓点类型
        if emotion in ['rising', 'peak', 'surge']:
            # 上涨：密集的打击乐，类似house kick
            kick_freq = 60
            kick_decay = 0.15
            velocity = 0.9
        elif emotion in ['falling', 'crash']:
            # 下跌：沉闷的鼓点，低沉但有力
            kick_freq = 40
            kick_decay = 0.2
            velocity = 1.1  # v17.6: 再提高下跌鼓点音量
        else:
            # 横盘：稳定的鼓点，保持律动
            kick_freq = 50
            kick_decay = 0.12
            velocity = 1.1  # v17.6: 再提高横盘鼓点音量

        # 生成底鼓音色
        phase = 2 * np.pi * kick_freq * t
        kick = np.sin(phase) * np.exp(-t * (1/kick_decay))

        # 添加click声（起音）
        click_duration = int(0.01 * self.sample_rate)
        if click_duration < n_samples:
            click = np.random.randn(click_duration) * 0.3
            kick[:click_duration] += click

        # 低通滤波让鼓点更圆润
        nyquist = self.sample_rate / 2
        b, a = signal.butter(2, 200 / nyquist, btype='low')
        kick = signal.filtfilt(b, a, kick)

        # 包络
        envelope = np.ones(n_samples)
        attack = int(0.005 * self.sample_rate)
        release = int(0.1 * self.sample_rate)

        attack = min(attack, n_samples // 8)
        release = min(release, n_samples - attack)

        if attack > 0:
            envelope[:attack] = np.linspace(0, 1, attack)
        if release > 0:
            envelope[-release:] = np.linspace(1, 0, release)

        return kick * envelope * velocity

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

    def map_emotion_params_v17(self, price: float, trend: float, price_position: float,
                               beat_pos: int, note_in_chord: int, consecutive_up: int = 0,
                               prev_emotion: str = 'flat', long_trend: float = 0) -> Dict:
        """
        v17.6情绪映射系统 - 优化版

        改进点:
        1. 使用1%阈值（更明显的趋势才触发情绪变化）
        2. 结合短期趋势和长期趋势判断
        3. 横盘判断更准确（-1%到1%之间）

        情绪状态:
        - 横盘(flat): trend接近0 (-1%到1%) -> 低频、安静、稀疏、中性调式
        - 上升(rising): trend > 1% -> 中高频、中等响度、密集、大调
        - 高潮(peak): 趋势>2% -> 高频、响亮、大调
        - 爆发(surge): 历史新高且趋势>2% -> 最高频、最响亮、大调+强调
        - 下降(falling): trend < -1% -> 低频、渐弱、小调
        - 崩盘(crash): 趋势<-3% -> 最低频、急促、小调+不协和
        """
        # v17.6: 调整趋势阈值为1%
        # 日收益率转换为百分比阈值
        RISING_THRESHOLD = 0.01   # 1%
        FALLING_THRESHOLD = -0.01  # -1%
        PEAK_THRESHOLD = 0.03      # 3%
        CRASH_THRESHOLD = -0.03    # -3%

        # 结合短期趋势和长期趋势
        combined_trend = trend * 0.7 + long_trend * 0.3

        # 判断情绪状态
        if price_position > 0.9 and combined_trend > PEAK_THRESHOLD:
            emotion = 'surge'
        elif combined_trend > PEAK_THRESHOLD or (price_position > 0.75 and combined_trend > RISING_THRESHOLD):
            emotion = 'peak'
        elif combined_trend > RISING_THRESHOLD:
            emotion = 'rising'
        elif combined_trend < CRASH_THRESHOLD or (price_position < 0.1 and combined_trend < FALLING_THRESHOLD):
            emotion = 'crash'
        elif combined_trend < FALLING_THRESHOLD:
            emotion = 'falling'
        else:
            # 横盘：考虑连续走势
            if abs(combined_trend) < 0.001 and abs(long_trend) < 0.002:
                emotion = 'flat'
            elif combined_trend > 0:
                emotion = 'rising'  # 轻微上涨
            else:
                emotion = 'falling'  # 轻微下跌

        # v17.5: 亮度映射 - 横盘和下跌时也要有存在感
        # v17.6: 降低peak和surge的亮度，避免刺耳
        brightness_map = {
            'flat': 350,      # 横盘：中等亮度
            'falling': 300,   # 下跌：中等偏低
            'crash': 200,     # 崩盘：较低亮度
            'rising': 500,
            'peak': 700,      # 从800降到700
            'surge': 850      # 从1000降到850
        }
        brightness = brightness_map[emotion]

        # v17.5: 增强响度映射 - 横盘和下跌时也要有存在感
        loudness_map = {
            'flat': 0.06,     # 横盘：提高音量，保持律动
            'falling': 0.05,  # 下跌：降低但不微弱
            'crash': 0.04,    # 崩盘：最低但不失存在感
            'rising': 0.08,
            'peak': 0.12,
            'surge': 0.14
        }
        target_rms = loudness_map[emotion]

        # v17.0: 活跃度映射
        activity_map = {
            'flat': 3.0,
            'falling': 2.5,
            'crash': 4.0,  # 崩盘时急促
            'rising': 5.0,
            'peak': 6.5,
            'surge': 7.0
        }
        activity = activity_map[emotion]

        # v17.0: 和弦类型映射（大调vs小调区分）
        chord_map = {
            'flat': 'major',
            'falling': 'minor',  # 下跌用小调
            'crash': 'diminished',  # 崩盘用减和弦
            'rising': 'add9',  # 上涨用add9
            'peak': 'maj7',
            'surge': 'maj9'
        }
        chord_type = chord_map[emotion]

        # v17.0: 音高八度映射
        if emotion == 'surge':
            octave = 3
        elif emotion == 'peak':
            octave = 2
        elif emotion == 'rising':
            octave = 1
        elif emotion == 'flat':
            octave = 0
        elif emotion == 'falling':
            octave = -1  # 下跌降八度
        else:  # crash
            octave = -2  # 崩盘降两个八度

        # v17.0: 乐器层数映射 - 横盘时也要有节奏感
        layers_map = {
            'flat': 3,      # 横盘：保持基本节奏（鼓点+低音+主旋律）
            'falling': 4,   # 下跌：增加紧张感
            'crash': 5,     # 崩盘：全部层数制造紧张
            'rising': 4,
            'peak': 5,
            'surge': 5
        }
        n_layers = layers_map[emotion]

        # v17.5: 强度增强系数 - 横盘和下跌也要有存在感
        intensity_map = {
            'flat': 1.0,      # 横盘：标准强度
            'falling': 0.9,   # 下跌：轻微降低
            'crash': 0.85,    # 崩盘：适度降低但不失存在感
            'rising': 1.0,
            'peak': 1.25,
            'surge': 1.35
        }
        intensity_boost = intensity_map[emotion]

        # 计算根音
        base_note = self.key_root + octave * 12
        chord_notes = self.get_chord_notes(base_note, chord_type)

        # v17.0: 根据情绪调整琶音模式
        if emotion == 'surge':
            pattern = [0, 1, 2, 3, 2, 1, 0, 3]
        elif emotion == 'peak':
            pattern = [0, 1, 2, 3, 2, 1, 0]
        elif emotion == 'rising':
            pattern = [0, 1, 2, 1, 0, 2]
        elif emotion == 'falling':
            pattern = [3, 2, 1, 0, 1, 2]  # 下行琶音
        elif emotion == 'crash':
            pattern = [0, 3, 1, 2, 0, 3]  # 不规则
        else:  # flat
            pattern = [0, 1, 0, 2, 1, 0]

        note_idx = pattern[note_in_chord % len(pattern)]
        melody_note = chord_notes[note_idx % len(chord_notes)]

        # v17.0: 强弱拍增强
        is_strong = (beat_pos == 0) or emotion in ['surge', 'peak', 'crash']

        # 根据亮度计算截止频率
        # v17.6: surge时限制最高截止频率，避免刺耳
        if emotion == 'surge':
            cutoff_freq = min(brightness * 1.5, 1200)  # 限制在1200Hz
        else:
            cutoff_freq = brightness * 2

        # v17.0: 谐波增强
        harmonic_boost = 1.3 if emotion == 'surge' else (1.2 if emotion == 'peak' else 1.0)

        # v17.0: 情绪平滑过渡
        if prev_emotion == emotion:
            transition_factor = 1.0
        else:
            # 过渡时稍微混合两个情绪的参数
            transition_factor = 0.8

        return {
            'melody_note': melody_note,
            'chord_notes': chord_notes,
            'chord_type': chord_type,
            'emotion': emotion,
            'brightness': brightness * transition_factor,
            'target_rms': target_rms * transition_factor,
            'activity': activity,
            'n_layers': n_layers,
            'cutoff_freq': cutoff_freq * transition_factor,
            'is_strong': is_strong,
            'octave': octave,
            'harmonic_boost': harmonic_boost * transition_factor,
            'intensity_boost': intensity_boost * transition_factor
        }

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
        """v17.0: 创作音乐 - 使用完整数据、增强情绪表达版

        改进点:
        1. 使用完整股价数据（而非仅最近数据），均匀采样整个时间段
        2. 音频时长延长至2分钟(120秒)
        3. 增强情绪表达：上涨/下跌/横盘在音乐中更清晰可辨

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
        logger.info(f"BTC v17.0 完整数据情绪版 {stock_symbol}")

        closes = stock_data['Close'].astype(float).values
        n_points = len(closes)

        # v17.1: 更敏感的趋势计算
        # 计算日收益率
        returns = np.diff(closes) / closes[:-1]
        returns = np.append(returns, 0)

        # 使用更短的窗口计算局部趋势，更敏感地捕捉变化
        window = min(3, n_points // 20)  # 从5改为3，更敏感
        if window > 1:
            trend = np.convolve(returns, np.ones(window)/window, mode='same')
        else:
            trend = returns

        # 计算长期趋势（用于判断整体走势）
        long_window = min(20, n_points // 5)
        if long_window > 1:
            long_trend = np.convolve(returns, np.ones(long_window)/long_window, mode='same')
        else:
            long_trend = trend

        price_min = np.min(closes)
        price_max = np.max(closes)
        price_range = price_max - price_min if price_max != price_min else 1

        # v17.0: 音频时长延长至2分钟(120秒)
        max_duration = 120

        # 计算总音符数
        total_notes = int(max_duration / self.note_interval)
        notes_per_point = 6

        # v17.1: 采样策略优化 - 保留关键转折点
        if n_points > total_notes // notes_per_point:
            target_points = total_notes // notes_per_point

            # 找到关键转折点（使用 find_peaks，更大的距离阈值以保留显著转折点）
            try:
                # v17.2: 使用更大的距离阈值，只保留显著转折点
                min_distance = max(10, n_points//30)  # 增加距离阈值
                peak_indices, _ = find_peaks(closes, distance=min_distance, prominence=np.std(closes)*0.1)
                valley_indices, _ = find_peaks(-closes, distance=min_distance, prominence=np.std(closes)*0.1)
                key_points = np.concatenate([[0], peak_indices, valley_indices, [n_points - 1]])
                key_points = np.unique(key_points)
            except Exception:
                key_points = np.array([0, n_points - 1])

            # v17.2: 确保采样点覆盖横盘区域（价格变化小的区域）
            # 简单方法：在价格变化率低的区域增加采样点
            try:
                price_changes = np.abs(np.diff(closes))
                # 找到价格变化最小的25%区域
                flat_threshold = np.percentile(price_changes, 25)
                flat_regions = np.where(price_changes < flat_threshold)[0]
                # 在横盘区域均匀采样（每隔一定距离取一个点）
                if len(flat_regions) > 10:
                    step = max(1, len(flat_regions)//15)
                    flat_sample = flat_regions[::step][:15]  # 最多15个横盘点
                    key_points = np.unique(np.concatenate([key_points, flat_sample]))
            except Exception:
                pass

            # 合并关键点和均匀采样点
            uniform_indices = np.linspace(0, n_points - 1, target_points, dtype=int)
            sample_indices = np.unique(np.concatenate([key_points, uniform_indices]))

            # 如果采样点太多，在关键点基础上再均匀采样
            if len(sample_indices) > target_points:
                # 保留关键点，补充均匀采样点
                extra_needed = target_points - len(key_points)
                if extra_needed > 0:
                    extra_indices = np.linspace(0, n_points - 1, extra_needed + 2, dtype=int)[1:-1]
                    sample_indices = np.unique(np.concatenate([key_points, extra_indices]))
                else:
                    sample_indices = key_points[:target_points]

            # 确保按时间顺序排列
            sample_indices = np.sort(sample_indices)

            # 如果还不够，再均匀补充
            if len(sample_indices) < target_points:
                extra = target_points - len(sample_indices)
                extra_indices = np.linspace(0, n_points - 1, extra + 2, dtype=int)[1:-1]
                sample_indices = np.unique(np.concatenate([sample_indices, extra_indices]))

            closes_sampled = closes[sample_indices]
            trend_sampled = trend[sample_indices]
            long_trend_sampled = long_trend[sample_indices]
            logger.info(f"BTC v17.1: 智能采样 {n_points} -> {len(sample_indices)} 点，关键点{len(key_points)}个")
        else:
            closes_sampled = closes
            trend_sampled = trend
            long_trend_sampled = long_trend
            sample_indices = np.arange(n_points)

        n_points = len(closes_sampled)
        logger.info(f"BTC v17.1: {n_points}数据点, 预计{n_points * notes_per_point}音符")

        total_samples = int(max_duration * self.sample_rate)
        final_audio = np.zeros(total_samples)

        # 记录情绪变化
        emotion_history = []

        # v15.1: 记录时间映射表
        time_mapping = []

        note_idx = 0
        consecutive_up = 0  # v16.0: 记录连续上涨天数
        prev_emotion = 'flat'  # v17.0: 记录前一个情绪状态

        for i in range(n_points):
            price = closes_sampled[i]
            t = trend_sampled[i]
            lt = long_trend_sampled[i]  # v17.1: 长期趋势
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

                # v17.1: 使用情绪映射，传入长期趋势
                params = self.map_emotion_params_v17(price, t, price_position,
                                                  beat_pos, note_in_chord, consecutive_up, prev_emotion, lt)
                prev_emotion = params['emotion']

                emotion_history.append(params['emotion'])

                # 根据情绪状态选择乐器层
                n_layers = params['n_layers']

                # 生成各层
                target_samples = int(self.note_duration * self.sample_rate)
                mixed = np.zeros(target_samples)

                # v17.0: 根据情绪调整乐器强度
                boost = params.get('intensity_boost', 1.0)

                # 1. 钢琴 (主旋律) - 始终存在
                piano = self.generate_piano_emotion_v17(params['melody_note'], params)
                mixed += piano * 0.55 * boost

                # 2. Sub-bass - 始终存在
                sub_bass = self.generate_sub_bass_v17(params['chord_notes'][0], params)
                mixed += sub_bass * 0.35

                # 3. 节奏鼓点 - 始终存在，提供稳定节奏感
                drum = self.generate_drum_beat(params)
                mixed += drum * 0.65  # v17.6: 再提高心跳节奏音量

                # 4. 弦乐 (根据情绪调整)
                if n_layers >= 3:
                    strings = self.generate_strings_v17(params['chord_notes'], params)
                    mixed += strings * 0.25 * boost

                # 5. 管乐 (rising及以上)
                if n_layers >= 4:
                    wind = self.generate_wind_v17(params['melody_note'] + 12, params)
                    mixed += wind * 0.15 * boost

                # 6. 氛围 (peak和surge)
                if n_layers >= 5:
                    ambience = self.generate_ambience_v17(params)
                    mixed += ambience * 0.08 * boost

                # 叠加
                start_sample = int(note_idx * self.note_interval * self.sample_rate)
                end_sample = min(start_sample + len(mixed), total_samples)

                if start_sample < total_samples:
                    mixed_len = end_sample - start_sample
                    final_audio[start_sample:end_sample] += mixed[:mixed_len]

                note_idx += 1

            # v17.0: 记录时间映射（使用原始数据索引）
            original_idx = sample_indices[i] if len(sample_indices) > i else i
            if i == n_points - 1:
                data_point_end_time = note_idx * self.note_interval + self.note_duration
            else:
                data_point_end_time = note_idx * self.note_interval
            time_mapping.append({
                'data_index': int(original_idx),
                'audio_start_time': round(data_point_start_time, 3),
                'audio_end_time': round(data_point_end_time, 3),
                'emotion': params['emotion']
            })

        # 输出情绪统计和调试信息
        from collections import Counter
        emotion_counts = Counter(emotion_history)
        logger.info(f"情绪分布: {dict(emotion_counts)}")

        # v17.2: 输出详细的情绪变化序列（用于调试）
        emotion_sequence = []
        for i, tm in enumerate(time_mapping[:10]):  # 只输出前10个点
            emotion_sequence.append(f"[{tm['data_index']}:{tm['emotion']}]")
        logger.info(f"情绪序列(前10): {' '.join(emotion_sequence)}")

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
        wav_path = os.path.join(tempfile.gettempdir(), f"{stock_symbol}_btcv17.wav")
        sf.write(wav_path, final_audio, self.sample_rate)

        logger.info(f"BTC v17.0 保存到: {wav_path}")

        # v17.0: 根据return_time_mapping返回不同格式
        if return_time_mapping:
            return {
                'wav_path': wav_path,
                'time_mapping': time_mapping
            }
        return wav_path


class SynthesizerComposer:
    """兼容接口 - v17.0"""

    def __init__(self, sample_rate: int = 44100):
        self.composer = BTCComposerV15(sample_rate)

    def compose(self, stock_data, stock_symbol: str = "STOCK", return_time_mapping: bool = False):
        """创作音乐 - v17.0使用完整数据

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
    print("BTC 合成器 v17.0 - 完整数据情绪版")
    print("=" * 60)
    print("\nv17.0改进:")
    print("  1. 使用完整股价数据（而非仅最近数据）")
    print("  2. 音频时长延长至2分钟")
    print("  3. 增强情绪表达：")
    print("     - 上涨：大调、明亮、渐强、快节奏")
    print("     - 下跌：小调、暗淡、渐弱、慢节奏")
    print("     - 横盘：中性、稳定")
    print("  4. 添加减和弦用于崩盘情绪")
    print()

    dates = pd.date_range(start='2023-01-01', periods=250, freq='D')
    np.random.seed(42)

    # 创建更真实的股价走势
    trend = np.concatenate([
        np.linspace(0, 5, 50),      # 横盘
        np.linspace(5, 30, 40),      # 上涨
        np.linspace(30, 25, 30),     # 下跌
        np.linspace(25, 80, 50),     # 大涨
        np.linspace(80, 40, 30),     # 大跌
        np.linspace(40, 100, 50),    # 新高
    ])[:250]
    prices = 100 + trend + np.random.randn(250) * 2

    df = pd.DataFrame({
        'Close': prices,
        'Volume': np.random.randint(1000000, 10000000, 250)
    }, index=dates)

    composer = SynthesizerComposer()
    result = composer.compose(df, "BTC_V17_TEST", return_time_mapping=True)
    wav_path = result['wav_path']
    time_mapping = result['time_mapping']

    import soundfile as sf
    audio, sr = sf.read(wav_path)
    print(f"\n✅ BTC v17.0 已生成!")
    print(f"路径: {wav_path}")
    print(f"时长: {len(audio)/sr:.1f}秒")
    print(f"数据点映射: {len(time_mapping)}个")
    print(f"大小: {os.path.getsize(wav_path)/1024:.0f}KB")
    print("=" * 60)
