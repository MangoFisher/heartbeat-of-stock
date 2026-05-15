"""
BTC 精准模仿合成器 v10.0 - 超大动态版

v9.0问题分析:
1. 动态范围仅19dB (目标185dB) - 需要10倍+的动态对比
2. Sub-bass不足 2.51% (目标4.58%)
3. 总低频过高 31% (目标11%) - 导致"低沉"
4. 起音密度22.7/秒 (目标5.3/秒) - 太急促

v10.0解决方案:
1. 指数型动态映射 (0.01-1.0范围)
2. 更长的音符间隔 (1.2秒)
3. 更强的sub-bass层
4. 高通滤波减少浑浊低频
5. 添加空间/混响感
"""

import numpy as np
import soundfile as sf
from typing import List, Tuple, Dict
from scipy import signal


class BTCComposerV10:
    """
    BTC 视频精准模仿合成器 v10.0
    超大动态范围 + 精确低频控制
    """

    def __init__(self, sample_rate: int = 44100):
        self.sample_rate = sample_rate
        self.bpm = 112.3
        self.beat_duration = 60.0 / self.bpm

        # 调性 - G大调
        self.key_root = 43  # G2
        self.scale = [0, 2, 4, 5, 7, 9, 11]

        # 关键改进: 更长的音符持续时间 (1.2秒 vs 0.4秒)
        # 这会大幅降低起音密度，营造更舒缓的感觉
        self.note_duration = 1.2

    def get_chord_notes(self, root: int, chord_type: str = 'major') -> List[int]:
        """获取和弦音符"""
        if chord_type == 'major':
            return [root, root + 4, root + 7]
        elif chord_type == 'minor':
            return [root, root + 3, root + 7]
        elif chord_type == 'maj7':
            return [root, root + 4, root + 7, root + 11]
        elif chord_type == 'min7':
            return [root, root + 3, root + 7, root + 10]
        elif chord_type == 'add9':
            return [root, root + 4, root + 7, root + 14]
        else:
            return [root, root + 4, root + 7]

    def map_to_epic_params(self, price: float, trend: float,
                          price_position: float) -> Tuple[List[int], Dict]:
        """映射到超大动态参数"""

        # v10.0关键改进: 指数型动态映射，创造巨大动态范围
        # 使用指数曲线: 横盘时0.01, 高潮时1.0
        if abs(trend) < 0.01:
            # 横盘 - 非常轻柔
            intensity = 0.02
        elif abs(trend) < 0.03:
            # 轻微波动
            intensity = 0.08
        elif abs(trend) < 0.06:
            # 中等波动
            intensity = 0.25
        elif abs(trend) < 0.10:
            # 强烈波动
            intensity = 0.55
        else:
            # 极端波动 - 高潮
            intensity = 1.0

        # 价格位置影响音高
        if price_position < 0.2:
            octave = -1
        elif price_position < 0.5:
            octave = 0
        elif price_position < 0.8:
            octave = 1
        else:
            octave = 1

        # 和弦类型 - 更丰富的和声
        if trend > 0.08:
            chord_type = 'maj7'
        elif trend > 0.03:
            chord_type = 'add9'
        elif trend < -0.08:
            chord_type = 'min7'
        elif trend < -0.03:
            chord_type = 'minor'
        else:
            chord_type = 'major'

        # 根音选择
        if trend > 0.05:
            scale_idx = 4  # 5级 - 明亮
        elif trend > 0.02:
            scale_idx = 2  # 3级
        elif trend < -0.05:
            scale_idx = 5  # 6级 - 小调感
        else:
            scale_idx = 0  # 主音

        root = self.key_root + octave * 12 + self.scale[scale_idx % 7]
        root = max(36, min(72, root))

        chord_notes = self.get_chord_notes(root, chord_type)

        params = {
            'intensity': intensity,
            'chord_type': chord_type,
            'root': root,
            'trend': trend
        }

        return chord_notes, params

    def generate_sub_bass(self, freq: float, intensity: float) -> np.ndarray:
        """
        v10.0: 更强的sub-bass层 (20-60Hz)
        """
        duration = self.note_duration
        n_samples = int(self.sample_rate * duration)
        t = np.arange(n_samples) / self.sample_rate
        phase = 2 * np.pi * freq * t

        # 纯正弦波 + 轻微二次谐波
        wave = np.sin(phase * 0.5) * 0.8  # 低八度
        wave += np.sin(phase) * 0.2  # 基频

        # 严格的低通滤波，只保留sub特性
        nyquist = self.sample_rate / 2
        b, a = signal.butter(4, 80 / nyquist, btype='low')
        wave = signal.filtfilt(b, a, wave)

        # 非常长的包络
        envelope = np.ones(n_samples)
        attack = int(0.3 * self.sample_rate)
        release = int(0.8 * self.sample_rate)

        attack = min(attack, n_samples // 3)
        release = min(release, n_samples - attack)

        if attack > 0:
            envelope[:attack] = np.linspace(0, 1, attack)
        if release > 0:
            envelope[-release:] = np.linspace(1, 0, release)

        # v10.0: 增强sub-bass音量
        return wave * envelope * intensity * 0.6

    def generate_string_pad(self, chord_notes: List[int], intensity: float, trend: float) -> np.ndarray:
        """
        v10.0: 更宽广的弦乐铺底，高通滤波减少浑浊
        """
        duration = self.note_duration
        n_samples = int(self.sample_rate * duration)

        mixed = np.zeros(n_samples)

        for note in chord_notes:
            freq = 440 * (2 ** ((note - 69) / 12))
            t = np.arange(n_samples) / self.sample_rate

            # 5个失谐锯齿波 - 更丰富的和声
            wave = np.zeros(n_samples)
            for detune in [-0.008, -0.004, 0, 0.004, 0.008]:
                detuned_freq = freq * (1 + detune)
                phase = 2 * np.pi * detuned_freq * t
                saw = np.zeros(n_samples)
                for n in range(1, 6):
                    saw += (1.0 / n) * np.sin(phase * n) * (0.85 ** n)
                wave += saw

            wave = wave / 5

            # v10.0: 高通滤波去除200Hz以下，避免与sub-bass冲突导致的浑浊
            nyquist = self.sample_rate / 2
            b, a = signal.butter(2, [200 / nyquist, 3000 / nyquist], btype='band')
            wave = signal.filtfilt(b, a, wave)

            mixed += wave

        mixed = mixed / len(chord_notes)

        # 非常长的包络
        envelope = np.ones(n_samples)
        attack = int(0.6 * self.sample_rate)
        release = int(1.5 * self.sample_rate)

        attack = min(attack, n_samples // 2)
        release = min(release, n_samples - attack)

        if attack > 0:
            envelope[:attack] = np.linspace(0, 1, attack)
        if release > 0:
            envelope[-release:] = np.linspace(1, 0, release)

        return mixed * envelope * intensity * 0.4

    def generate_brass_lead(self, note: int, intensity: float) -> np.ndarray:
        """
        v10.0: 更明亮的铜管主音
        """
        duration = self.note_duration
        n_samples = int(self.sample_rate * duration)

        freq = 440 * (2 ** ((note - 69) / 12))
        t = np.arange(n_samples) / self.sample_rate
        phase = 2 * np.pi * freq * t

        # 锯齿波 + 方波 + 三角波混合
        saw = np.zeros(n_samples)
        for n in range(1, 12):
            saw += (1.0 / n) * np.sin(phase * n) * (0.9 ** n)

        square = np.sign(np.sin(phase)) * 0.6
        for n in range(3, 12, 2):
            square += np.sign(np.sin(phase * n)) * (1.0 / n) * 0.2

        triangle = np.zeros(n_samples)
        for n in range(1, 8, 2):
            triangle += ((-1) ** ((n-1)/2)) * (1.0 / (n**2)) * np.sin(phase * n)

        wave = saw * 0.5 + square * 0.3 + triangle * 0.2

        # 带通滤波 - 强调中高频
        nyquist = self.sample_rate / 2
        b, a = signal.butter(2, [800 / nyquist, 5000 / nyquist], btype='band')
        wave = signal.filtfilt(b, a, wave)

        # ADSR包络
        envelope = np.ones(n_samples)
        attack = int(0.15 * self.sample_rate)
        decay = int(0.3 * self.sample_rate)
        release = int(0.5 * self.sample_rate)

        attack = min(attack, n_samples // 4)
        decay = min(decay, n_samples // 4)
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

        return wave * envelope * intensity * 0.5

    def generate_epic_drums(self, intensity: float, is_downbeat: bool) -> np.ndarray:
        """
        v10.0: 更节制的打击乐
        """
        duration = self.note_duration
        n_samples = int(self.sample_rate * duration)

        if not is_downbeat:
            return np.zeros(n_samples)

        t = np.arange(n_samples) / self.sample_rate

        # 更低的频率，更浑厚
        boom = np.sin(2 * np.pi * 50 * t) * np.exp(-t * 8)

        # 更少的噪声
        noise = np.random.randn(n_samples) * 0.2
        nyquist = self.sample_rate / 2
        b, a = signal.butter(2, 150 / nyquist, btype='low')
        noise = signal.filtfilt(b, a, noise)

        wave = boom * 0.8 + noise * 0.2

        return wave * intensity * 0.25

    def generate_ambience(self, intensity: float) -> np.ndarray:
        """
        v10.0新增: 大气环境层，增加空间感
        """
        duration = self.note_duration
        n_samples = int(self.sample_rate * duration)

        # 粉噪声作为基础
        noise = np.random.randn(n_samples)
        # 粉噪声滤波 (1/f)
        fft = np.fft.rfft(noise)
        freqs = np.fft.rfftfreq(n_samples, 1/self.sample_rate)
        freqs[0] = 1  # 避免除零
        pink_filter = 1 / np.sqrt(freqs)
        fft = fft * pink_filter
        noise = np.fft.irfft(fft, n_samples)

        # 高通滤波，只保留空气感频段
        nyquist = self.sample_rate / 2
        b, a = signal.butter(2, 4000 / nyquist, btype='high')
        noise = signal.filtfilt(b, a, noise)

        # 非常缓慢的包络
        envelope = np.ones(n_samples)
        attack = int(1.0 * self.sample_rate)
        release = int(2.0 * self.sample_rate)

        attack = min(attack, n_samples // 2)
        release = min(release, n_samples - attack)

        if attack > 0:
            envelope[:attack] = np.linspace(0, 1, attack)
        if release > 0:
            envelope[-release:] = np.linspace(1, 0, release)

        return noise * envelope * intensity * 0.15

    def compose(self, stock_data, stock_symbol: str = "STOCK") -> str:
        """创作音乐 - v10.0 超大动态版"""
        import logging
        logger = logging.getLogger(__name__)
        logger.info(f"开始创作 BTC v10.0 (超大动态版) {stock_symbol}")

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

        # 价格范围
        price_min = np.min(closes)
        price_max = np.max(closes)
        price_range = price_max - price_min if price_max != price_min else 1

        # 限制时长 - v10.0更长的音符意味着更少的数据点
        total_duration = n_points * self.note_duration
        max_duration = 60
        if total_duration > max_duration:
            n_target = int(max_duration / self.note_duration)
            indices = np.linspace(0, n_points - 1, n_target, dtype=int)
            closes = closes[indices]
            changes = changes[indices]
            trend = trend[indices]
            n_points = len(closes)

        logger.info(f"BTC v10.0: {n_points} 和弦, 超大动态风格")

        audio_buffer = []

        for i in range(n_points):
            price = closes[i]
            t = trend[i]
            price_position = (price - price_min) / price_range

            # 映射参数
            chord_notes, params = self.map_to_epic_params(price, t, price_position)

            # 根音频率
            root_freq = 440 * (2 ** ((params['root'] - 69) / 12))

            # Layer 1: Sub-bass (30%) - 增强
            sub_bass = self.generate_sub_bass(root_freq / 2, params['intensity'])

            # Layer 2: 弦乐铺底 (30%) - 高通滤波版本
            string_pad = self.generate_string_pad(chord_notes, params['intensity'], t)

            # Layer 3: 铜管主音 (30%)
            brass_lead = self.generate_brass_lead(chord_notes[0], params['intensity'])

            # Layer 4: 史诗打击 (5%) - 更节制
            epic_drum = self.generate_epic_drums(
                params['intensity'],
                is_downbeat=(i % 4 == 0)
            )

            # Layer 5: 大气环境 (5%) - v10.0新增
            ambience = self.generate_ambience(params['intensity'])

            # 对齐长度
            target_samples = int(self.note_duration * self.sample_rate)
            for layer in [sub_bass, string_pad, brass_lead, epic_drum, ambience]:
                if len(layer) < target_samples:
                    layer.resize(target_samples, refcheck=False)
                elif len(layer) > target_samples:
                    layer = layer[:target_samples]

            # 混合 - v10.0调整比例
            # Sub 30% + Strings 30% + Brass 30% + Drums 5% + Ambience 5%
            mixed = (sub_bass * 0.30 +
                    string_pad * 0.30 +
                    brass_lead * 0.30 +
                    epic_drum * 0.05 +
                    ambience * 0.05)

            audio_buffer.append(mixed[:target_samples])

        if audio_buffer:
            final_audio = np.concatenate(audio_buffer)

            logger.info("应用后期处理...")

            # v10.0: 轻度压缩，保留动态
            final_audio = np.tanh(final_audio * 1.0)

            # 高通滤波去除极低频混浊
            nyquist = self.sample_rate / 2
            b, a = signal.butter(2, 25 / nyquist, btype='high')
            final_audio = signal.filtfilt(b, a, final_audio)

            # 标准化 - v10.0: 保留更多动态范围
            peak = np.max(np.abs(final_audio))
            if peak > 0:
                final_audio = final_audio / peak * 0.85

            # 保存
            import tempfile
            import os
            wav_path = os.path.join(tempfile.gettempdir(), f"{stock_symbol}_btcv10.wav")
            sf.write(wav_path, final_audio, self.sample_rate)

            logger.info(f"BTC v10.0 保存到: {wav_path}")
            return wav_path

        return None


class SynthesizerComposer:
    """兼容接口"""

    def __init__(self, sample_rate: int = 44100):
        self.composer = BTCComposerV10(sample_rate)

    def compose(self, stock_data, stock_symbol: str = "STOCK") -> str:
        return self.composer.compose(stock_data, stock_symbol)


# 测试
if __name__ == '__main__':
    import pandas as pd
    import numpy as np
    import os

    print("=" * 60)
    print("BTC 合成器 v10.0 - 超大动态版")
    print("=" * 60)
    print("\nv9.0问题 -> v10.0改进:")
    print("  动态范围19dB -> 目标100dB+")
    print("  Sub-bass 2.5% -> 目标4.6%")
    print("  总低频31% -> 目标11% (高通滤波)")
    print("  起音密度22.7/秒 -> 目标5.3/秒 (长音符)")
    print()

    dates = pd.date_range(start='2023-01-01', periods=40, freq='D')
    np.random.seed(42)

    # 创建更有动态变化的数据
    trend = np.concatenate([
        np.linspace(0, 2, 10),    # 横盘
        np.linspace(2, 25, 5),    # 快速上涨
        np.linspace(25, 20, 10),  # 横盘
        np.linspace(20, 60, 5),   # 暴涨
        np.linspace(60, 30, 10),  # 下跌
    ])
    prices = 100 + trend + np.random.randn(40) * 1.5

    df = pd.DataFrame({
        'Close': prices,
        'Volume': np.random.randint(1000000, 10000000, 40)
    }, index=dates)

    composer = SynthesizerComposer()
    wav_path = composer.compose(df, "BTC_V10_TEST")

    import soundfile as sf
    audio, sr = sf.read(wav_path)
    print(f"\n✅ BTC v10.0 已生成!")
    print(f"路径: {wav_path}")
    print(f"时长: {len(audio)/sr:.1f}秒")
    print(f"大小: {os.path.getsize(wav_path)/1024:.0f}KB")
    print("=" * 60)
