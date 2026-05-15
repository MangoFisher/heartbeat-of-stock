"""
BTC 精准模仿合成器 v9.0 - 恢宏大气版

分析发现的关键:
1. 巨大动态范围 (185 dB) - 安静vs高潮对比
2. 丰富Sub-bass (4.58% in 20-60Hz)
3. 总低频 11.32%
4. 和声丰富 (平均4.41音符同时)
5. 管弦乐般的多乐器层次

解决方案:
1. 大动态对比 (平方曲线增加动态)
2. 专门Sub-bass层 (20-60Hz)
3. 管弦乐音色设计
4. 持续音而非短音
"""

import numpy as np
import soundfile as sf
from typing import List, Tuple, Dict
from scipy import signal


class BTCComposerV9:
    """
    BTC 视频精准模仿合成器 v9.0
    恢宏大气 - 大动态 + 丰富低频 + 管弦乐感
    """

    def __init__(self, sample_rate: int = 44100):
        self.sample_rate = sample_rate
        self.bpm = 112.3
        self.beat_duration = 60.0 / self.bpm

        # 调性
        self.key_root = 43  # G2
        self.scale = [0, 2, 4, 5, 7, 9, 11]

        # 音符时长 - 更长，有持续感
        self.note_duration = 0.4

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
        """映射到恢宏大气参数"""

        # 1. 动态映射 (平方曲线增加对比)
        # 横盘: 0.1-0.3, 上涨: 0.5-0.8, 暴涨: 0.9-1.0
        intensity = (price_position ** 2) * 1.5
        if trend > 0.05:
            intensity += trend * 2
        intensity = min(1.0, max(0.1, intensity))

        # 2. 八度映射
        if price_position < 0.25:
            octave = -1
        elif price_position < 0.5:
            octave = 0
        elif price_position < 0.75:
            octave = 1
        else:
            octave = 1

        # 3. 和弦类型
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

        # 4. 音阶位置
        if trend > 0.05:
            scale_idx = 4
        elif trend > 0.02:
            scale_idx = 2
        elif trend < -0.05:
            scale_idx = 3
        else:
            scale_idx = 0

        root = self.key_root + octave * 12 + self.scale[scale_idx % 7]

        # 限制
        root = max(36, min(72, root))

        chord_notes = self.get_chord_notes(root, chord_type)

        params = {
            'intensity': intensity,
            'chord_type': chord_type,
            'root': root
        }

        return chord_notes, params

    def generate_sub_bass(self, freq: float, intensity: float) -> np.ndarray:
        """
        生成Sub-bass (20-60Hz) - 恢宏大气的基础
        """
        duration = self.note_duration
        n_samples = int(self.sample_rate * duration)
        t = np.arange(n_samples) / self.sample_rate
        phase = 2 * np.pi * freq * t

        # 正弦波 + 轻微二次谐波增加感知
        wave = np.sin(phase) * 0.7
        wave += np.sin(phase * 2) * 0.3

        # 低通滤波保留sub特性
        nyquist = self.sample_rate / 2
        b, a = signal.butter(4, 100 / nyquist, btype='low')
        wave = signal.filtfilt(b, a, wave)

        # 长包络
        envelope = np.ones(n_samples)
        attack = int(0.2 * self.sample_rate)
        release = int(0.6 * self.sample_rate)

        attack = min(attack, n_samples // 3)
        release = min(release, n_samples - attack)

        if attack > 0:
            envelope[:attack] = np.linspace(0, 1, attack)
        if release > 0:
            envelope[-release:] = np.linspace(1, 0, release)

        return wave * envelope * intensity * 0.4

    def generate_string_pad(self, chord_notes: List[int], intensity: float) -> np.ndarray:
        """
        生成弦乐铺底 - 持续宽广
        """
        duration = self.note_duration
        n_samples = int(self.sample_rate * duration)

        mixed = np.zeros(n_samples)

        for note in chord_notes:
            freq = 440 * (2 ** ((note - 69) / 12))
            t = np.arange(n_samples) / self.sample_rate
            phase = 2 * np.pi * freq * t

            # 多个略有失谐的锯齿波
            wave = np.zeros(n_samples)
            for detune in [-0.005, 0, 0.005]:
                detuned_freq = freq * (1 + detune)
                detuned_phase = 2 * np.pi * detuned_freq * t
                # 锯齿波
                saw = np.zeros(n_samples)
                for n in range(1, 8):
                    saw += (1.0 / n) * np.sin(detuned_phase * n) * (0.9 ** n)
                wave += saw

            wave = wave / 3

            # 低通滤波 (柔和)
            nyquist = self.sample_rate / 2
            b, a = signal.butter(2, 2000 / nyquist, btype='low')
            wave = signal.filtfilt(b, a, wave)

            mixed += wave

        mixed = mixed / len(chord_notes)

        # 非常长的包络
        envelope = np.ones(n_samples)
        attack = int(0.5 * self.sample_rate)
        release = int(1.0 * self.sample_rate)

        attack = min(attack, n_samples // 2)
        release = min(release, n_samples - attack)

        if attack > 0:
            envelope[:attack] = np.linspace(0, 1, attack)
        if release > 0:
            envelope[-release:] = np.linspace(1, 0, release)

        return mixed * envelope * intensity * 0.35

    def generate_brass_lead(self, note: int, intensity: float) -> np.ndarray:
        """
        生成铜管主音 - 嘹亮
        """
        duration = self.note_duration
        n_samples = int(self.sample_rate * duration)

        freq = 440 * (2 ** ((note - 69) / 12))
        t = np.arange(n_samples) / self.sample_rate
        phase = 2 * np.pi * freq * t

        # 锯齿波 + 方波混合
        saw = np.zeros(n_samples)
        for n in range(1, 10):
            saw += (1.0 / n) * np.sin(phase * n)
        saw = saw / np.max(np.abs(saw) + 1e-8)

        # 方波
        square = np.sign(np.sin(phase)) * 0.5
        for n in range(3, 10, 2):
            square += np.sign(np.sin(phase * n)) * (1.0 / n) * 0.3

        wave = saw * 0.6 + square * 0.3

        # 带通滤波模拟铜管
        nyquist = self.sample_rate / 2
        b, a = signal.butter(2, [500 / nyquist, 4000 / nyquist], btype='band')
        wave = signal.filtfilt(b, a, wave)

        # 包络
        envelope = np.ones(n_samples)
        attack = int(0.1 * self.sample_rate)
        decay = int(0.2 * self.sample_rate)
        release = int(0.3 * self.sample_rate)

        attack = min(attack, n_samples // 3)
        decay = min(decay, n_samples // 3)
        release = min(release, n_samples - attack - decay)

        sustain_level = 0.7 * intensity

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
        生成史诗打击乐 - 强调重拍
        """
        duration = self.note_duration
        n_samples = int(self.sample_rate * duration)

        if not is_downbeat:
            return np.zeros(n_samples)

        t = np.arange(n_samples) / self.sample_rate

        # 低频boom
        boom = np.sin(2 * np.pi * 60 * t) * np.exp(-t * 15)

        # 添加噪声
        noise = np.random.randn(n_samples) * 0.3
        nyquist = self.sample_rate / 2
        b, a = signal.butter(2, 200 / nyquist, btype='low')
        noise = signal.filtfilt(b, a, noise)

        wave = boom * 0.7 + noise * 0.3

        return wave * intensity * 0.3

    def compose(self, stock_data, stock_symbol: str = "STOCK") -> str:
        """创作音乐 - v9.0 恢宏大气版"""
        import logging
        logger = logging.getLogger(__name__)
        logger.info(f"开始创作 BTC v9.0 (恢宏大气版) {stock_symbol}")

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

        logger.info(f"BTC v9.0: {n_points} 和弦, 恢宏大气风格")

        audio_buffer = []

        for i in range(n_points):
            price = closes[i]
            t = trend[i]
            price_position = (price - price_min) / price_range

            # 映射参数
            chord_notes, params = self.map_to_epic_params(price, t, price_position)

            # 根音频率
            root_freq = 440 * (2 ** ((params['root'] - 69) / 12))

            # Layer 1: Sub-bass (25%) - 大气基础
            sub_bass = self.generate_sub_bass(root_freq / 2, params['intensity'])

            # Layer 2: 弦乐铺底 (35%) - 持续宽广
            string_pad = self.generate_string_pad(chord_notes, params['intensity'])

            # Layer 3: 铜管主音 (30%) - 嘹亮
            brass_lead = self.generate_brass_lead(chord_notes[0], params['intensity'])

            # Layer 4: 史诗打击 (10%) - 重拍
            epic_drum = self.generate_epic_drums(
                params['intensity'],
                is_downbeat=(i % 4 == 0)
            )

            # 对齐长度
            target_samples = int(self.note_duration * self.sample_rate)
            for layer in [sub_bass, string_pad, brass_lead, epic_drum]:
                if len(layer) < target_samples:
                    layer.resize(target_samples, refcheck=False)
                elif len(layer) > target_samples:
                    layer = layer[:target_samples]

            # 混合
            # Sub 25% + Strings 35% + Brass 30% + Drums 10%
            mixed = (sub_bass * 0.25 +
                    string_pad * 0.35 +
                    brass_lead * 0.30 +
                    epic_drum * 0.10)

            audio_buffer.append(mixed[:target_samples])

        if audio_buffer:
            final_audio = np.concatenate(audio_buffer)

            logger.info("应用后期处理...")

            # 轻微压缩
            final_audio = np.tanh(final_audio * 1.2)

            # 高通滤波 (去除极低频混浊)
            nyquist = self.sample_rate / 2
            b, a = signal.butter(2, 30 / nyquist, btype='high')
            final_audio = signal.filtfilt(b, a, final_audio)

            # 标准化
            peak = np.max(np.abs(final_audio))
            if peak > 0:
                final_audio = final_audio / peak * 0.9

            # 保存
            import tempfile
            import os
            wav_path = os.path.join(tempfile.gettempdir(), f"{stock_symbol}_btcv9.wav")
            sf.write(wav_path, final_audio, self.sample_rate)

            logger.info(f"BTC v9.0 保存到: {wav_path}")
            return wav_path

        return None


class SynthesizerComposer:
    """兼容接口"""

    def __init__(self, sample_rate: int = 44100):
        self.composer = BTCComposerV9(sample_rate)

    def compose(self, stock_data, stock_symbol: str = "STOCK") -> str:
        return self.composer.compose(stock_data, stock_symbol)


# 测试
if __name__ == '__main__':
    import pandas as pd
    import numpy as np
    import os

    print("=" * 60)
    print("BTC 合成器 v9.0 - 恢宏大气版")
    print("=" * 60)
    print("\n核心改进:")
    print("  1. 大动态对比 (平方曲线)")
    print("  2. Sub-bass层 (20-60Hz, 25%)")
    print("  3. 弦乐铺底 (持续宽广, 35%)")
    print("  4. 铜管主音 (嘹亮, 30%)")
    print("  5. 史诗打击 (重拍, 10%)")
    print("  6. 长音符 (0.4s)")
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
    wav_path = composer.compose(df, "BTC_V9_TEST")

    import soundfile as sf
    audio, sr = sf.read(wav_path)
    print(f"\n✅ BTC v9.0 已生成!")
    print(f"路径: {wav_path}")
    print(f"时长: {len(audio)/sr:.1f}秒")
    print(f"大小: {os.path.getsize(wav_path)/1024:.0f}KB")
    print("=" * 60)
