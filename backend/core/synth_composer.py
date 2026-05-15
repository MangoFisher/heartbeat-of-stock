"""
BTC 精准模仿合成器 v8.0 - 超明亮版

核心发现:
- BTC视频基频 64.6Hz (很低)
- 但频谱质心 1107 Hz (中等偏亮)
- 原因: 丰富的高频泛音 (1313, 2648, 3940, 4393, 5276 Hz)
- 高音占比 18.65% (>2kHz)

解决方案:
1. 使用高通滤波 (不是低通!)
2. 保留高频泛音 (2kHz-8kHz)
3. 添加 Brilliance 层 (专门高频)
4. 使用 Supersaw + 失真增加泛音
"""

import numpy as np
import soundfile as sf
from typing import List, Tuple, Dict
from scipy import signal


class BTCComposerV8:
    """
    BTC 视频精准模仿合成器 v8.0
    超明亮 - 高通滤波 + 丰富高频泛音
    """

    def __init__(self, sample_rate: int = 44100):
        self.sample_rate = sample_rate
        self.bpm = 112.3
        self.beat_duration = 60.0 / self.bpm

        # 根音 G2 (基于分析推测)
        self.key_root = 43  # G2
        self.scale = [0, 2, 4, 5, 7, 9, 11]

        self.note_duration = 0.175

    def generate_supersaw(self, freq: float, n_saws: int = 7) -> np.ndarray:
        """
        Supersaw 波形 - 多个锯齿波略微失谐
        产生丰富的高频泛音
        """
        n_samples = int(self.sample_rate * self.note_duration)
        t = np.arange(n_samples) / self.sample_rate

        wave = np.zeros(n_samples)
        detune = 0.02  # 2% 失谐

        for i in range(n_saws):
            # 中心失谐
            detuned_freq = freq * (1 + (i - n_saws//2) * detune / n_saws)
            phase = 2 * np.pi * detuned_freq * t

            # 锯齿波
            saw = np.zeros(n_samples)
            for n in range(1, 13):  # 12个谐波
                saw += (1.0 / n) * np.sin(phase * n)

            wave += saw

        # 标准化
        wave = wave / n_saws
        return wave / (np.max(np.abs(wave)) + 1e-8)

    def soft_clip(self, wave: np.ndarray, amount: float = 1.5) -> np.ndarray:
        """
        软削波 - 增加谐波
        """
        return np.tanh(wave * amount)

    def apply_highpass(self, wave: np.ndarray, cutoff: float = 800) -> np.ndarray:
        """
        高通滤波 - 关键！保留高频泛音
        """
        nyquist = self.sample_rate / 2
        if cutoff < nyquist * 0.95:
            b, a = signal.butter(4, cutoff / nyquist, btype='high')
            return signal.filtfilt(b, a, wave)
        return wave

    def generate_brilliance_layer(self, base_freq: float) -> np.ndarray:
        """
        生成 Brilliance 层 - 专门的高频泛音 (2kHz-8kHz)
        基于分析: BTC视频在 2kHz, 2.6kHz, 3.9kHz, 4.4kHz, 5.3kHz 有峰值
        """
        n_samples = int(self.sample_rate * self.note_duration)

        brilliance = np.zeros(n_samples)

        # 添加第8-16泛音 (如果落在 2kHz-8kHz)
        t = np.arange(n_samples) / self.sample_rate

        for harmonic in range(8, 17):
            freq = base_freq * harmonic
            if 2000 <= freq <= 8000:
                phase = 2 * np.pi * freq * t
                # 高频泛音用正弦波 (更纯净)
                amplitude = 1.0 / (harmonic * 0.8)  # 衰减
                brilliance += np.sin(phase) * amplitude * 0.3

        # 高通滤波
        brilliance = self.apply_highpass(brilliance, 2000)

        return brilliance

    def generate_sparkle_layer(self) -> np.ndarray:
        """
        Sparkle 层 - 高频随机闪烁 (4kHz-8kHz)
        """
        n_samples = int(self.sample_rate * self.note_duration)

        # 白噪声
        noise = np.random.randn(n_samples) * 0.5

        # 高通滤波 (4kHz)
        nyquist = self.sample_rate / 2
        b, a = signal.butter(4, 4000 / nyquist, btype='high')
        sparkle = signal.filtfilt(b, a, noise)

        # 快速衰减包络
        t = np.arange(n_samples) / self.sample_rate
        envelope = np.exp(-t * 50)

        return sparkle * envelope * 0.2

    def map_to_music(self, price: float, trend: float,
                     price_position: float) -> Tuple[int, Dict]:
        """映射到音乐参数"""

        # 八度偏移
        if price_position < 0.25:
            octave = 0
        elif price_position < 0.5:
            octave = 1
        elif price_position < 0.75:
            octave = 2
        else:
            octave = 2

        # 音阶位置
        if trend > 0.05:
            scale_idx = 4
        elif trend > 0.02:
            scale_idx = 2
        elif trend < -0.05:
            scale_idx = 3
        else:
            scale_idx = 0

        root = self.key_root + octave * 12 + self.scale[scale_idx % 7]

        # 滤波器 - 高通截止频率
        # 横盘: 800Hz, 上涨: 1500Hz, 暴涨: 3000Hz
        highpass_cutoff = 800 + price_position * 2500
        if trend > 0:
            highpass_cutoff += trend * 2000
        highpass_cutoff = min(4000, highpass_cutoff)

        # 响度
        intensity = 0.4 + price_position * 0.4 + abs(trend)
        intensity = min(1.0, intensity)

        return root, {
            'highpass_cutoff': highpass_cutoff,
            'intensity': intensity,
            'add_sparkle': trend > 0.03
        }

    def apply_envelope(self, wave: np.ndarray, intensity: float) -> np.ndarray:
        """ADSR 包络"""
        n_samples = len(wave)
        envelope = np.ones(n_samples)

        attack = int(0.02 * self.sample_rate)
        decay = int(0.06 * self.sample_rate)
        release = int(0.1 * self.sample_rate)

        attack = min(attack, n_samples // 3)
        decay = min(decay, n_samples // 3)
        release = min(release, n_samples - attack - decay)

        sustain_level = 0.6 * intensity

        if attack > 0:
            envelope[:attack] = np.linspace(0, 1, attack)

        if decay > 0:
            envelope[attack:attack + decay] = np.linspace(1, sustain_level, decay)

        sustain_start = attack + decay
        sustain_samples = n_samples - sustain_start - release
        if sustain_samples > 0:
            envelope[sustain_start:sustain_start + sustain_samples] = sustain_level

        if release > 0:
            envelope[-release:] = np.linspace(sustain_level, 0, release)

        return wave * envelope

    def compose(self, stock_data, stock_symbol: str = "STOCK") -> str:
        """创作音乐 - v8.0 超明亮版"""
        import logging
        logger = logging.getLogger(__name__)
        logger.info(f"开始创作 BTC v8.0 (超明亮版) {stock_symbol}")

        closes = stock_data['Close'].astype(float).values
        n_points = len(closes)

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

        # 限制时长
        total_duration = n_points * self.note_duration
        max_duration = 60
        if total_duration > max_duration:
            n_target = int(max_duration / self.note_duration)
            indices = np.linspace(0, n_points - 1, n_target, dtype=int)
            closes = closes[indices]
            changes = changes[indices]
            trend = trend[indices]
            n_points = len(closes)

        logger.info(f"BTC v8.0: {n_points} 音符, 高通滤波 + Brilliance层")

        audio_buffer = []

        for i in range(n_points):
            price = closes[i]
            t = trend[i]
            price_position = (price - price_min) / price_range

            root, params = self.map_to_music(price, t, price_position)

            freq = 440 * (2 ** ((root - 69) / 12))

            # Layer 1: Supersaw 主音 (60%)
            main_wave = self.generate_supersaw(freq)
            main_wave = self.soft_clip(main_wave, 1.3)  # 增加泛音
            main_wave = self.apply_highpass(main_wave, params['highpass_cutoff'])
            main_wave = self.apply_envelope(main_wave, params['intensity'])

            # Layer 2: Brilliance 高频层 (25%)
            brilliance = self.generate_brilliance_layer(freq)
            brilliance = self.apply_envelope(brilliance, params['intensity'] * 0.8)

            # Layer 3: Bass 支撑 (10%)
            # 低音用正弦波，但高通滤波
            bass_freq = freq / 4  # 低两个八度
            n_samples = int(self.sample_rate * self.note_duration)
            t_arr = np.arange(n_samples) / self.sample_rate
            bass = np.sin(2 * np.pi * bass_freq * t_arr)
            bass = self.apply_highpass(bass, 60)  # 只过滤极低频
            bass_envelope = np.ones(n_samples)
            bass_attack = int(0.1 * self.sample_rate)
            if bass_attack > 0:
                bass_envelope[:bass_attack] = np.linspace(0, 1, bass_attack)
            bass = bass * bass_envelope * 0.4

            # Layer 4: Sparkle (仅在上涨，5%)
            if params['add_sparkle']:
                sparkle = self.generate_sparkle_layer()
            else:
                sparkle = np.zeros(n_samples)

            # 对齐长度
            target_samples = int(self.note_duration * self.sample_rate)
            for layer in [main_wave, brilliance, bass, sparkle]:
                if len(layer) < target_samples:
                    layer.resize(target_samples, refcheck=False)
                elif len(layer) > target_samples:
                    layer = layer[:target_samples]

            # 混合
            # Main 60% + Brilliance 25% + Bass 10% + Sparkle 5%
            mixed = main_wave * 0.60 + brilliance * 0.25 + bass * 0.10 + sparkle * 0.05

            audio_buffer.append(mixed[:target_samples])

        if audio_buffer:
            final_audio = np.concatenate(audio_buffer)

            logger.info("应用后期处理...")

            # 整体高通滤波 (保留亮度)
            final_audio = self.apply_highpass(final_audio, 60)

            # 限制极高频 (避免刺耳)
            nyquist = self.sample_rate / 2
            b, a = signal.butter(2, 8000 / nyquist, btype='low')
            final_audio = signal.filtfilt(b, a, final_audio)

            # 轻微饱和
            final_audio = np.tanh(final_audio * 1.1)

            # 标准化
            peak = np.max(np.abs(final_audio))
            if peak > 0:
                final_audio = final_audio / peak * 0.9

            # 保存
            import tempfile
            import os
            wav_path = os.path.join(tempfile.gettempdir(), f"{stock_symbol}_btcv8.wav")
            sf.write(wav_path, final_audio, self.sample_rate)

            logger.info(f"BTC v8.0 保存到: {wav_path}")
            return wav_path

        return None


class SynthesizerComposer:
    """兼容接口"""

    def __init__(self, sample_rate: int = 44100):
        self.composer = BTCComposerV8(sample_rate)

    def compose(self, stock_data, stock_symbol: str = "STOCK") -> str:
        return self.composer.compose(stock_data, stock_symbol)


# 测试
if __name__ == '__main__':
    import pandas as pd
    import numpy as np
    import os

    print("=" * 60)
    print("BTC 合成器 v8.0 - 超明亮版")
    print("=" * 60)
    print("\n核心改进:")
    print("  1. 高通滤波 (800Hz+) 替代低通")
    print("  2. Supersaw 波形 (7个失谐锯齿)")
    print("  3. Brilliance 层 (2kHz-8kHz 泛音)")
    print("  4. 软削波增加谐波")
    print("  5. Sparkle 高频装饰层")
    print("  6. 模仿 BTC: 基频低 + 高频泛音丰富")
    print()

    dates = pd.date_range(start='2023-01-01', periods=40, freq='D')
    np.random.seed(42)

    trend = np.concatenate([
        np.linspace(0, 2, 8),
        np.linspace(2, 20, 8),
        np.linspace(20, 5, 8),
        np.linspace(5, 50, 8),
        np.linspace(50, 30, 8),
    ])
    prices = 100 + trend + np.random.randn(40) * 2

    df = pd.DataFrame({
        'Close': prices,
        'Volume': np.random.randint(1000000, 10000000, 40)
    }, index=dates)

    composer = SynthesizerComposer()
    wav_path = composer.compose(df, "BTC_V8_TEST")

    import soundfile as sf
    audio, sr = sf.read(wav_path)
    print(f"\n✅ BTC v8.0 已生成!")
    print(f"路径: {wav_path}")
    print(f"时长: {len(audio)/sr:.1f}秒")
    print(f"大小: {os.path.getsize(wav_path)/1024:.0f}KB")
    print("=" * 60)
