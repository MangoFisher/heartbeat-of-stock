"""
BTC 精准模仿合成器 v2.0 - 基于深度音频分析数据

关键发现：
- BPM: 112.3 (稳定，Swing 1.005 ≈ 平直)
- 音符时长: 平均 0.263s-0.441s (比目前使用的更长更舒展)
- 音域: C2 (36) - A#4 (71)，约 3 个八度
- 过零率: 0.0218 (较低) → 建议使用较纯波形
- 包络: Decay 0.066s, Sustain 0.316, Attack 约 0.05-0.1s
- 频段分布: 中频(500-2000Hz) 38.9%, 低频(60-250Hz) 19.5%
- 谐波丰富度: 13 个主要泛音
- 动态范围: 80 dB (大动态)
- 主要音符: C2 (35.7%), A2 (14.2%), G2 (9.2%) - 强调根音和五度
"""

import numpy as np
import soundfile as sf
from typing import List, Tuple, Dict
from scipy import signal


class BTCComposerV2:
    """
    BTC 视频精准模仿合成器 v2.0
    基于深度音频分析数据优化
    """

    def __init__(self, sample_rate: int = 44100):
        self.sample_rate = sample_rate
        self.bpm = 112.3
        self.beat_duration = 60.0 / self.bpm  # 0.534s

        # 基于分析的音符时长参数
        self.note_duration_min = 0.058  # 最短音符
        self.note_duration_avg = 0.35   # 平均音符 (调整后的舒适值)
        self.note_duration_max = 2.0    # 最长音符

        # 基于分析的包络参数
        self.attack_time = 0.08  # 较长起音，更平滑
        self.decay_time = 0.066  # 分析值
        self.sustain_level = 0.32  # 分析值
        self.release_time = 0.4   # 较长释音

    def midi_to_freq(self, midi: int) -> float:
        """MIDI 音符转频率"""
        return 440.0 * (2.0 ** ((midi - 69) / 12.0))

    def generate_waveform(self, freq: float, duration: float,
                         waveform: str = 'mixed') -> np.ndarray:
        """
        生成波形 - 基于分析：过零率 0.0218 (较低，使用较纯波形)
        """
        n_samples = int(self.sample_rate * duration)
        t = np.arange(n_samples) / self.sample_rate
        phase = 2 * np.pi * freq * t

        if waveform == 'sine':
            wave = np.sin(phase)
        elif waveform == 'triangle':
            wave = 2 * np.arcsin(np.sin(phase)) / np.pi
        elif waveform == 'saw':
            # 减少谐波成分，更柔和
            wave = np.zeros(n_samples)
            for n in range(1, 8):  # 减少到7个谐波
                wave += (1.0 / n) * np.sin(phase * n) * (0.8 ** n)
            wave = wave / np.max(np.abs(wave) + 1e-8)
        elif waveform == 'mixed':
            # 混合：正弦为主 + 少量锯齿
            sine = np.sin(phase)
            saw = np.zeros(n_samples)
            for n in range(1, 5):
                saw += (1.0 / n) * np.sin(phase * n) * 0.5
            wave = sine * 0.7 + saw * 0.3
            wave = wave / (np.max(np.abs(wave)) + 1e-8)
        else:
            wave = np.sin(phase)

        return wave

    def apply_adsr_envelope(self, audio: np.ndarray, duration: float) -> np.ndarray:
        """
        应用基于分析的 ADSR 包络
        Attack: 0.08s, Decay: 0.066s, Sustain: 0.32
        """
        n_samples = len(audio)
        envelope = np.ones(n_samples)

        # Attack
        attack_samples = int(self.attack_time * self.sample_rate)
        attack_samples = min(attack_samples, n_samples)

        # Decay
        decay_samples = int(self.decay_time * self.sample_rate)
        decay_samples = min(decay_samples, n_samples - attack_samples)

        # Release
        release_samples = int(self.release_time * self.sample_rate)
        release_samples = min(release_samples, n_samples // 4)

        # Sustain (计算 sustain 阶段长度)
        sustain_start = attack_samples + decay_samples
        sustain_samples = n_samples - sustain_start - release_samples

        # 构建包络
        if attack_samples > 0:
            envelope[:attack_samples] = np.linspace(0, 1, attack_samples)

        if decay_samples > 0:
            envelope[attack_samples:attack_samples + decay_samples] = \
                np.linspace(1, self.sustain_level, decay_samples)

        if sustain_samples > 0:
            envelope[sustain_start:sustain_start + sustain_samples] = self.sustain_level

        if release_samples > 0:
            envelope[-release_samples:] = np.linspace(
                envelope[-release_samples], 0, release_samples)

        return audio * envelope

    def get_chord_notes(self, root: int, trend: float) -> Tuple[List[int], str]:
        """
        根据趋势获取和弦音符
        基于分析：C2 (35.7%), A2 (14.2%), G2 (9.2%) - 强调根音和五度
        """
        # 音域限制在分析范围内 (36-71)
        root = max(36, min(71, root))

        # 根据趋势选择和弦
        if trend > 0.05:
            # 强上涨 - 大和弦加九度
            notes = [root, root + 4, root + 7, root + 11]
            chord_type = 'maj7'
        elif trend > 0.02:
            # 中上涨 - 大和弦
            notes = [root, root + 4, root + 7]
            chord_type = 'major'
        elif trend > 0:
            # 弱上涨 - 加九
            notes = [root, root + 4, root + 7, root + 14]
            chord_type = 'add9'
        elif trend < -0.05:
            # 强下跌 - 小七
            notes = [root, root + 3, root + 7, root + 10]
            chord_type = 'min7'
        elif trend < -0.02:
            # 中下跌 - 小三
            notes = [root, root + 3, root + 7]
            chord_type = 'minor'
        elif trend < 0:
            # 弱下跌 - 挂四
            notes = [root, root + 5, root + 7]
            chord_type = 'sus4'
        else:
            # 横盘 - 大和弦
            notes = [root, root + 4, root + 7]
            chord_type = 'major'

        return notes, chord_type

    def generate_melody_note(self, note: int, duration: float,
                            intensity: float = 1.0) -> np.ndarray:
        """
        生成单个旋律音符
        使用混合波形 + 分析得出的包络
        """
        freq = self.midi_to_freq(note)
        wave = self.generate_waveform(freq, duration, 'mixed')
        wave = self.apply_adsr_envelope(wave, duration)
        return wave * intensity

    def generate_sustained_note(self, note: int, duration: float) -> np.ndarray:
        """
        生成长持续音符 (铺底)
        使用正弦波为主，更平滑
        """
        n_samples = int(self.sample_rate * duration)
        freq = self.midi_to_freq(note)

        t = np.arange(n_samples) / self.sample_rate
        phase = 2 * np.pi * freq * t

        # 正弦为主 + 轻微泛音
        wave = np.sin(phase)
        wave += 0.15 * np.sin(phase * 2)  # 第二谐波
        wave += 0.08 * np.sin(phase * 3)  # 第三谐波

        wave = wave / (np.max(np.abs(wave)) + 1e-8)

        # 长包络
        envelope = np.ones(n_samples)
        attack = int(0.15 * self.sample_rate)
        release = int(0.5 * self.sample_rate)
        attack = min(attack, n_samples // 3)
        release = min(release, n_samples // 3)

        if attack > 0:
            envelope[:attack] = np.linspace(0, 1, attack)
        if release > 0:
            envelope[-release:] = np.linspace(1, 0, release)

        return wave * envelope * 0.6

    def generate_bass_note(self, root_note: int, duration: float) -> np.ndarray:
        """
        生成低音音符
        基于分析：主要频率 64.6 Hz (C2)
        使用正弦波 + 轻微失真
        """
        bass_note = root_note - 12  # 低一个八度
        freq = self.midi_to_freq(bass_note)

        n_samples = int(self.sample_rate * duration)
        t = np.arange(n_samples) / self.sample_rate
        phase = 2 * np.pi * freq * t

        # 正弦波
        wave = np.sin(phase)

        # 轻微饱和 (基于峰值因子 8.48 的分析)
        wave = np.tanh(wave * 1.2) * 0.9

        # 长包络
        envelope = np.ones(n_samples)
        attack = int(0.1 * self.sample_rate)
        release = int(0.6 * self.sample_rate)
        attack = min(attack, n_samples // 4)
        release = min(release, n_samples // 4)

        if attack > 0:
            envelope[:attack] = np.linspace(0, 1, attack)
        if release > 0:
            envelope[-release:] = np.linspace(1, 0, release)

        return wave * envelope * 0.8

    def generate_arpeggio(self, chord_notes: List[int], duration: float,
                         pattern: str = 'spread') -> np.ndarray:
        """
        生成琶音 - 更舒展的节奏
        基于分析：平均音符时长 0.35s，Swing 平直
        """
        n_notes = len(chord_notes)

        # 计算每个音符的时长 - 使用分析得出的平均值
        note_duration = min(self.note_duration_avg, duration / n_notes * 1.2)

        audio = np.array([])

        if pattern == 'up':
            notes_order = chord_notes
        elif pattern == 'down':
            notes_order = chord_notes[::-1]
        elif pattern == 'spread':
            # 扩展琶音：低-高-中-高-低
            notes_order = [chord_notes[0], chord_notes[-1], chord_notes[1],
                          chord_notes[-1], chord_notes[0]]
        else:
            notes_order = chord_notes

        for note in notes_order:
            note_audio = self.generate_melody_note(note, note_duration, intensity=0.7)
            audio = np.concatenate([audio, note_audio])

        # 填充到目标时长
        target_samples = int(duration * self.sample_rate)
        if len(audio) < target_samples:
            # 用淡入淡出填充剩余部分
            padding = np.zeros(target_samples - len(audio))
            audio = np.concatenate([audio, padding])
        else:
            # 淡出处理
            audio = audio[:target_samples]
            fade_out = int(0.1 * self.sample_rate)
            if fade_out < len(audio):
                audio[-fade_out:] *= np.linspace(1, 0, fade_out)

        return audio

    def apply_reverb(self, audio: np.ndarray, room_size: float = 0.5,
                    damping: float = 0.5, wet: float = 0.25) -> np.ndarray:
        """
        简单混响效果
        使用多延迟模拟
        """
        output = audio.copy()

        # 多个延迟线模拟混响
        delays = [0.03, 0.05, 0.08, 0.12, 0.18]
        gains = [0.5, 0.35, 0.25, 0.15, 0.1]

        for delay, gain in zip(delays, gains):
            delay_samples = int(delay * self.sample_rate)
            if delay_samples < len(audio):
                delayed = np.zeros_like(audio)
                delayed[delay_samples:] = audio[:-delay_samples] * gain * room_size
                output += delayed

        return audio * (1 - wet) + output * wet

    def apply_eq(self, audio: np.ndarray) -> np.ndarray:
        """
        均衡处理
        基于频段分布分析：
        - 中频(500-2000Hz): 38.9% (最强)
        - 低频(60-250Hz): 19.5%
        """
        nyquist = self.sample_rate / 2

        # 低切 (去除极低频)
        b, a = signal.butter(2, 40 / nyquist, btype='high')
        audio = signal.filtfilt(b, a, audio)

        # 中频提升
        b, a = signal.butter(2, [500 / nyquist, 2000 / nyquist], btype='band')
        mid = signal.filtfilt(b, a, audio)
        audio = audio * 0.7 + mid * 0.4

        # 低通 (去除极高频)
        b, a = signal.butter(2, 6000 / nyquist, btype='low')
        audio = signal.filtfilt(b, a, audio)

        return audio

    def compose(self, stock_data, stock_symbol: str = "STOCK") -> str:
        """
        创作音乐 - 基于深度分析优化
        """
        import logging
        logger = logging.getLogger(__name__)
        logger.info(f"开始创作 BTC v2.0 {stock_symbol}")

        closes = stock_data['Close'].astype(float).values
        n_points = len(closes)

        # 计算变化率
        changes = np.diff(closes) / closes[:-1]
        changes = np.append(changes, 0)

        # 平滑趋势
        window = min(5, n_points // 10)
        if window > 1:
            trend = np.convolve(changes, np.ones(window)/window, mode='same')
        else:
            trend = changes

        # 使用分析得出的 BPM
        total_duration = n_points * self.beat_duration

        # 限制时长
        max_duration = 60
        if total_duration > max_duration:
            n_target = int(max_duration / self.beat_duration)
            indices = np.linspace(0, n_points - 1, n_target, dtype=int)
            closes = closes[indices]
            changes = changes[indices]
            trend = trend[indices]
            n_points = len(closes)
            total_duration = n_points * self.beat_duration

        logger.info(f"BTC v2.0: {n_points} 拍, {total_duration:.1f}秒, BPM={self.bpm}")

        audio_buffer = []

        for i in range(n_points):
            price = closes[i]
            change = changes[i]
            t = trend[i]

            # 映射音高 (基于分析音域 C2-A#4)
            base_note = 48  # C3
            pitch_offset = int((price % 100) / 8)  # 更宽的映射
            root = base_note + pitch_offset
            root = max(36, min(71, root))

            # 获取和弦
            chord_notes, _ = self.get_chord_notes(root, t)

            # Layer 1: 琶音主旋律 - 更舒展的节奏
            if abs(change) > 0.08:
                pattern = 'spread'
            elif change > 0:
                pattern = 'up'
            else:
                pattern = 'down'

            arp = self.generate_arpeggio(chord_notes, self.beat_duration, pattern)

            # Layer 2: 和弦铺底 (大波动时添加)
            if abs(change) > 0.03:
                pad_duration = self.beat_duration * 1.5  # 更长，有重叠
                pad = self.generate_sustained_note(chord_notes[0], pad_duration)
                # 对齐长度
                if len(pad) > len(arp):
                    pad = pad[:len(arp)]
                else:
                    pad = np.pad(pad, (0, len(arp) - len(pad)))
            else:
                pad = np.zeros_like(arp)

            # Layer 3: 低音
            bass = self.generate_bass_note(chord_notes[0], self.beat_duration)

            # 混合 - 调整比例以获得更平衡的声音
            mixed = arp * 0.45 + pad * 0.25 + bass * 0.30

            # 重拍加重 (每4拍)
            if i % 4 == 0:
                mixed *= 1.1

            audio_buffer.append(mixed)

        # 合并
        if audio_buffer:
            final_audio = np.concatenate(audio_buffer)

            # 效果处理
            logger.info("应用效果...")

            # 混响
            final_audio = self.apply_reverb(final_audio, room_size=0.4,
                                            damping=0.6, wet=0.2)

            # EQ
            final_audio = self.apply_eq(final_audio)

            # 标准化
            peak = np.max(np.abs(final_audio))
            if peak > 0:
                final_audio = final_audio / peak * 0.85

            # 保存
            import tempfile
            import os
            wav_path = os.path.join(tempfile.gettempdir(), f"{stock_symbol}_btcv2.wav")
            sf.write(wav_path, final_audio, self.sample_rate)

            logger.info(f"BTC v2.0 保存到: {wav_path}")
            return wav_path

        return None


class SynthesizerComposer:
    """兼容接口"""

    def __init__(self, sample_rate: int = 44100):
        self.composer = BTCComposerV2(sample_rate)

    def compose(self, stock_data, stock_symbol: str = "STOCK") -> str:
        return self.composer.compose(stock_data, stock_symbol)


# 测试
if __name__ == '__main__':
    import pandas as pd
    import numpy as np
    import os

    print("=" * 60)
    print("BTC 合成器 v2.0 - 基于深度音频分析")
    print("=" * 60)

    # 创建测试数据
    dates = pd.date_range(start='2023-01-01', periods=40, freq='D')
    np.random.seed(42)

    # 模拟股票走势
    trend = np.concatenate([
        np.linspace(0, 20, 13),      # 上涨
        np.linspace(20, -15, 14),    # 下跌
        np.linspace(-15, 30, 13),    # 反弹
    ])
    prices = 100 + trend + np.random.randn(40) * 3

    df = pd.DataFrame({
        'Close': prices,
        'Volume': np.random.randint(1000000, 10000000, 40)
    }, index=dates)

    composer = SynthesizerComposer()
    wav_path = composer.compose(df, "BTC_V2_TEST")

    import soundfile as sf
    audio, sr = sf.read(wav_path)
    print(f"\n✅ BTC v2.0 已生成!")
    print(f"路径: {wav_path}")
    print(f"时长: {len(audio)/sr:.1f}秒")
    print(f"大小: {os.path.getsize(wav_path)/1024:.0f}KB")
    print("\n优化参数 (基于真实分析):")
    print(f"  BPM: 112.3")
    print(f"  音符时长: 0.35s (平均)")
    print(f"  包络: A={0.08}s, D={0.066}s, S={0.32}")
    print(f"  波形: 混合 (正弦70% + 锯齿30%)")
    print(f"  音域: C2-A#4 (36-71 MIDI)")
    print("=" * 60)
