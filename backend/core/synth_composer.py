"""
BTC 精准模仿合成器 v14.0 - 多音色交响版

v13.0问题:
1. 节拍慢 - 需要更快的节奏
2. 音色单一 - 需要多层乐器

v14.0改进:
1. 5层乐器: 钢琴(主)+弦乐+管乐+Sub-bass+氛围
2. 琶音旋律系统 - 每个和弦有琶音进行
3. 人性化节拍 - 轻微随机化节奏
"""

import numpy as np
import soundfile as sf
from typing import List, Tuple, Dict
from scipy import signal


class BTCComposerV14:
    """
    BTC 视频精准模仿合成器 v14.0
    多音色交响 - 5层乐器 + 人性化节拍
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
        else:
            return [root, root + 4, root + 7]

    def generate_piano(self, note: int, intensity: float, is_strong: bool) -> np.ndarray:
        """钢琴层 - 明亮的主旋律"""
        duration = self.note_duration
        n_samples = int(self.sample_rate * duration)
        t = np.arange(n_samples) / self.sample_rate

        freq = 440 * (2 ** ((note - 69) / 12))
        phase = 2 * np.pi * freq * t

        # 钢琴音色: 丰富谐波 + 快速衰减
        wave = np.zeros(n_samples)
        for n in range(1, 10):
            wave += (1.0 / n**0.8) * np.sin(phase * n) * np.exp(-t * n * 2)

        # 滤波
        nyquist = self.sample_rate / 2
        b, a = signal.butter(2, 6000 / nyquist, btype='low')
        wave = signal.filtfilt(b, a, wave)

        # 快速ADSR
        envelope = np.ones(n_samples)
        attack = int(0.01 * self.sample_rate)
        decay = int(0.1 * self.sample_rate)
        release = int(0.15 * self.sample_rate)

        sustain_level = 0.3 if is_strong else 0.2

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

        return wave * envelope * intensity * 0.5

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

    def map_params(self, price: float, trend: float, price_position: float,
                   beat_pos: int, note_in_chord: int) -> Tuple[int, List[int], str, float, bool]:
        """映射参数"""
        # 强度
        if abs(trend) < 0.01:
            intensity = 0.2
        elif abs(trend) < 0.03:
            intensity = 0.4
        elif abs(trend) < 0.06:
            intensity = 0.6
        else:
            intensity = 1.0

        # 强弱拍
        is_strong = (beat_pos == 0)
        intensity *= 1.3 if is_strong else 0.7
        intensity = min(1.0, max(0.1, intensity))

        # 八度
        octave = 0
        if price_position > 0.6:
            octave = 1

        # 和弦类型
        if trend > 0.05:
            chord_type = 'maj7'
        elif trend > 0.02:
            chord_type = 'add9'
        elif trend < -0.05:
            chord_type = 'min7'
        elif trend < -0.02:
            chord_type = 'minor'
        else:
            chord_type = 'major'

        # 琶音
        base_note = self.key_root + octave * 12
        chord_notes = self.get_chord_notes(base_note, chord_type)

        # 选择琶音音符
        pattern = self.arpeggio_patterns['up']
        note_idx = pattern[note_in_chord % len(pattern)]
        melody_note = chord_notes[note_idx % len(chord_notes)]

        return melody_note, chord_notes, chord_type, intensity, is_strong

    def compose(self, stock_data, stock_symbol: str = "STOCK") -> str:
        """创作音乐"""
        import logging
        logger = logging.getLogger(__name__)
        logger.info(f"BTC v14.0 多音色交响 {stock_symbol}")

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

        # 每个数据点生成6个琶音音符
        notes_per_point = 6
        max_duration = 60
        total_notes = int(max_duration / self.note_interval)
        n_points = min(n_points, total_notes // notes_per_point + 1)

        closes = closes[:n_points]
        trend = trend[:n_points]

        logger.info(f"BTC v14.0: {n_points * notes_per_point}音符, 间隔{self.note_interval}s")

        total_samples = int(max_duration * self.sample_rate)
        final_audio = np.zeros(total_samples)

        note_idx = 0
        for i in range(n_points):
            price = closes[i]
            t = trend[i]
            price_position = (price - price_min) / price_range

            for j in range(notes_per_point):
                beat_pos = j % 4
                note_in_chord = j

                melody_note, chord_notes, chord_type, intensity, is_strong = \
                    self.map_params(price, t, price_position, beat_pos, note_in_chord)

                # 5层乐器
                piano = self.generate_piano(melody_note, intensity, is_strong)
                strings = self.generate_strings(chord_notes, intensity)
                wind = self.generate_wind(melody_note + 12, intensity * 0.5)  # 高八度
                sub_bass = self.generate_sub_bass(chord_notes[0], intensity)
                ambience = self.generate_ambience(intensity)

                # 对齐
                target_samples = int(self.note_duration * self.sample_rate)
                for layer in [piano, strings, wind, sub_bass, ambience]:
                    if len(layer) < target_samples:
                        layer.resize(target_samples, refcheck=False)

                # 混合
                mixed = (piano * 0.35 +
                        strings * 0.25 +
                        wind * 0.15 +
                        sub_bass * 0.20 +
                        ambience * 0.05)

                # 叠加
                start_sample = int(note_idx * self.note_interval * self.sample_rate)
                end_sample = min(start_sample + len(mixed), total_samples)

                if start_sample < total_samples:
                    mixed_len = end_sample - start_sample
                    final_audio[start_sample:end_sample] += mixed[:mixed_len]

                note_idx += 1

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
        wav_path = os.path.join(tempfile.gettempdir(), f"{stock_symbol}_btcv14.wav")
        sf.write(wav_path, final_audio, self.sample_rate)

        logger.info(f"BTC v14.0 保存到: {wav_path}")
        return wav_path


class SynthesizerComposer:
    """兼容接口"""

    def __init__(self, sample_rate: int = 44100):
        self.composer = BTCComposerV14(sample_rate)

    def compose(self, stock_data, stock_symbol: str = "STOCK") -> str:
        return self.composer.compose(stock_data, stock_symbol)


if __name__ == '__main__':
    import pandas as pd
    import numpy as np
    import os

    print("=" * 60)
    print("BTC 合成器 v14.0 - 多音色交响版")
    print("=" * 60)
    print("\nv13.0问题 -> v14.0修复:")
    print("  节拍慢 -> 音符间隔0.175s->0.15s")
    print("  音色单一 -> 5层乐器(钢琴+弦乐+管乐+sub+氛围)")
    print("  添加琶音旋律系统")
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
    wav_path = composer.compose(df, "BTC_V14_TEST")

    import soundfile as sf
    audio, sr = sf.read(wav_path)
    print(f"\n✅ BTC v14.0 已生成!")
    print(f"路径: {wav_path}")
    print(f"时长: {len(audio)/sr:.1f}秒")
    print(f"大小: {os.path.getsize(wav_path)/1024:.0f}KB")
    print("=" * 60)
