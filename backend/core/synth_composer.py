"""
BTC 精准模仿合成器 v5.0 - 情绪映射版

基于深度分析的核心发现:
1. 价格→音高是渐进映射，不是每个点都变
2. 亮度/滤波器是关键情绪指标
3. 响度也映射情绪强度
4. 节奏密度相对固定 (~5.7起音/秒)
5. 从低频 C2 (~65Hz) 逐步上升到 D4 (~299Hz)
"""

import numpy as np
import soundfile as sf
from typing import List, Tuple, Dict
from scipy import signal


class BTCComposerV5:
    """
    BTC 视频精准模仿合成器 v5.0
    重点实现情绪映射：价格→音高+亮度+响度
    """

    def __init__(self, sample_rate: int = 44100):
        self.sample_rate = sample_rate
        self.bpm = 112.3
        self.beat_duration = 60.0 / self.bpm  # 0.534s

        # 固定调性: C大调，根音 C2 (MIDI 36)
        self.key_root = 36  # C2
        self.scale = [0, 2, 4, 5, 7, 9, 11]  # 大调音阶

        # 音符时长 - 基于分析 (约 5.7起音/秒 = 0.175s/音符)
        self.note_duration = 0.175

        # 基准参数
        self.base_filter_cutoff = 400  # 起始滤波器频率
        self.base_intensity = 0.4       # 起始响度
        self.base_octave = 0            # 起始八度 (C2)

    def map_price_to_musical_params(self, price: float, change: float,
                                    trend: float, price_position: float) -> Dict:
        """
        将价格映射到音乐参数

        price_position: 价格在整体数据中的位置 (0-1)
        """
        # 1. 音高映射 - 渐进式
        # 从 C2 (36) 逐步上升到 D4 (62) 或更高
        if price_position < 0.3:
            octave_shift = 0  # C2-C3
        elif price_position < 0.5:
            octave_shift = 1  # C3-C4
        elif price_position < 0.8:
            octave_shift = 2  # C4-C5
        else:
            octave_shift = 3  # C5+ (高潮)

        # 根据趋势微调
        if trend > 0.05:
            note_offset = 4  # 大三度
        elif trend > 0.02:
            note_offset = 2  # 大二度
        elif trend < -0.05:
            note_offset = -4  # 小三度
        elif trend < -0.02:
            note_offset = -2  # 小二度
        else:
            note_offset = 0

        # 2. 滤波器截止频率映射 (关键！情绪指标)
        # 横盘: 400Hz, 上涨: 2000Hz, 暴涨: 4000Hz
        if price_position < 0.3:
            filter_cutoff = 400 + price_position * 1000
        elif price_position < 0.7:
            filter_cutoff = 800 + (price_position - 0.3) * 2000
        else:
            filter_cutoff = 1600 + (price_position - 0.7) * 4000

        # 趋势额外影响
        if trend > 0:
            filter_cutoff += trend * 2000
        else:
            filter_cutoff += trend * 500

        filter_cutoff = max(300, min(8000, filter_cutoff))

        # 3. 响度映射
        # 横盘: 0.3, 上涨: 0.6, 暴涨: 1.0
        intensity = 0.3 + price_position * 0.5 + abs(trend) * 2
        intensity = min(1.0, intensity)

        # 4. 音符密度 (变化不大，基本固定)
        rhythm_density = 0.9 + abs(trend) * 0.2

        return {
            'octave_shift': octave_shift,
            'note_offset': note_offset,
            'filter_cutoff': filter_cutoff,
            'intensity': intensity,
            'rhythm_density': rhythm_density
        }

    def generate_waveform(self, freq: float, filter_cutoff: float) -> np.ndarray:
        """
        生成波形 - 带滤波控制亮度
        """
        n_samples = int(self.sample_rate * self.note_duration)
        t = np.arange(n_samples) / self.sample_rate
        phase = 2 * np.pi * freq * t

        # 锯齿波基础
        saw = np.zeros(n_samples)
        for n in range(1, 12):  # 12个泛音
            saw += (1.0 / n) * np.sin(phase * n)
        saw = saw / (np.max(np.abs(saw)) + 1e-8)

        # 应用低通滤波器控制亮度
        nyquist = self.sample_rate / 2
        normalized_cutoff = filter_cutoff / nyquist

        # 4阶Butterworth低通
        if normalized_cutoff < 0.99 and normalized_cutoff > 0.01:
            b, a = signal.butter(4, normalized_cutoff, btype='low')
            filtered = signal.filtfilt(b, a, saw)
        else:
            filtered = saw

        return filtered

    def apply_envelope(self, audio: np.ndarray, intensity: float) -> np.ndarray:
        """
        应用ADSR包络
        """
        n_samples = len(audio)

        # Attack - 根据强度调整
        attack_time = 0.02 if intensity > 0.6 else 0.05
        attack_samples = int(attack_time * self.sample_rate)

        # Decay
        decay_time = 0.08
        decay_samples = int(decay_time * self.sample_rate)

        # Release
        release_samples = int(0.1 * self.sample_rate)

        # 确保不越界
        total_ad = attack_samples + decay_samples
        if total_ad > n_samples * 0.8:
            scale = n_samples * 0.8 / total_ad
            attack_samples = int(attack_samples * scale)
            decay_samples = int(decay_samples * scale)

        sustain_samples = n_samples - attack_samples - decay_samples - release_samples
        if sustain_samples < 0:
            sustain_samples = 0
            release_samples = n_samples - attack_samples - decay_samples

        envelope = np.ones(n_samples)

        # Attack
        if attack_samples > 0:
            envelope[:attack_samples] = np.linspace(0, 1, attack_samples)

        # Decay
        if decay_samples > 0 and attack_samples + decay_samples <= n_samples:
            sustain_level = 0.7 * intensity
            envelope[attack_samples:attack_samples + decay_samples] = \
                np.linspace(1, sustain_level, decay_samples)

        # Sustain
        if sustain_samples > 0:
            sustain_level = 0.7 * intensity
            sustain_start = attack_samples + decay_samples
            envelope[sustain_start:sustain_start + sustain_samples] = sustain_level

        # Release
        if release_samples > 0:
            envelope[-release_samples:] = np.linspace(
                envelope[-release_samples] if n_samples > release_samples else 0.5,
                0, release_samples)

        return audio * envelope

    def generate_note(self, note: int, params: Dict) -> np.ndarray:
        """生成单个音符"""
        freq = 440 * (2 ** ((note - 69) / 12))

        # 生成波形
        wave = self.generate_waveform(freq, params['filter_cutoff'])

        # 应用包络
        wave = self.apply_envelope(wave, params['intensity'])

        return wave * params['intensity']

    def generate_bass_drone(self, root_note: int, params: Dict) -> np.ndarray:
        """低音铺底 - 跟随情绪变化"""
        bass_note = root_note - 12  # 低八度
        freq = 440 * (2 ** ((bass_note - 69) / 12))

        n_samples = int(self.sample_rate * self.note_duration)
        t = np.arange(n_samples) / self.sample_rate

        # 正弦波 + 轻微谐波
        wave = np.sin(2 * np.pi * freq * t)
        wave += 0.1 * np.sin(2 * np.pi * freq * 2 * t)

        # 滤波器跟随情绪
        nyquist = self.sample_rate / 2
        cutoff = params['filter_cutoff'] * 0.3  # 低音更暗
        b, a = signal.butter(2, max(100, cutoff) / nyquist, btype='low')
        wave = signal.filtfilt(b, a, wave)

        # 包络
        envelope = np.ones(n_samples)
        attack = int(0.1 * self.sample_rate)
        release = int(0.3 * self.sample_rate)

        # 确保不越界
        attack = min(attack, n_samples // 2)
        release = min(release, n_samples - attack)

        if attack > 0:
            envelope[:attack] = np.linspace(0, 1, attack)
        if release > 0:
            envelope[-release:] = np.linspace(1, 0, release)

        # 音量跟随情绪但保持低调
        volume = 0.15 * params['intensity']

        return wave * envelope * volume

    def compose(self, stock_data, stock_symbol: str = "STOCK") -> str:
        """创作音乐 - v5.0 情绪映射版"""
        import logging
        logger = logging.getLogger(__name__)
        logger.info(f"开始创作 BTC v5.0 (情绪映射版) {stock_symbol}")

        closes = stock_data['Close'].astype(float).values
        n_points = len(closes)

        # 计算变化率和趋势
        changes = np.diff(closes) / closes[:-1]
        changes = np.append(changes, 0)

        # 平滑趋势
        window = min(5, n_points // 10)
        if window > 1:
            trend = np.convolve(changes, np.ones(window)/window, mode='same')
        else:
            trend = changes

        # 计算价格在整体中的位置 (用于渐进映射)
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

        logger.info(f"BTC v5.0: {n_points} 音符")

        audio_buffer = []

        for i in range(n_points):
            price = closes[i]
            t = trend[i]

            # 计算价格在整体中的位置 (0-1)
            price_position = (price - price_min) / price_range

            # 映射到音乐参数
            params = self.map_price_to_musical_params(price, changes[i], t, price_position)

            # 选择音阶音 (根据趋势)
            if t > 0.05:
                scale_idx = 4  # 五度 (明亮)
            elif t > 0.02:
                scale_idx = 2  # 三度
            elif t < -0.05:
                scale_idx = 3  # 小三度 (暗淡)
            elif t < -0.02:
                scale_idx = 1  # 二度
            else:
                scale_idx = 0  # 根音

            # 计算音符
            note = self.key_root + params['octave_shift'] * 12 + \
                   self.scale[scale_idx % 7] + params['note_offset']

            # 限制音域
            note = max(36, min(72, note))

            # 生成主旋律
            melody = self.generate_note(note, params)

            # 生成低音铺底
            bass = self.generate_bass_drone(self.key_root, params)

            # 对齐长度
            target_samples = int(self.note_duration * self.sample_rate)
            if len(melody) < target_samples:
                melody = np.pad(melody, (0, target_samples - len(melody)))
            else:
                melody = melody[:target_samples]

            if len(bass) < target_samples:
                bass = np.pad(bass, (0, target_samples - len(bass)))
            else:
                bass = bass[:target_samples]

            # 混合: 主旋律 + 低音
            mixed = melody * 0.8 + bass * 0.2

            # 根据节奏密度决定是否添加休止符
            if params['rhythm_density'] < 0.8 and i % 4 != 0:
                # 偶尔休止，创造呼吸感
                pass

            audio_buffer.append(mixed)

        if audio_buffer:
            final_audio = np.concatenate(audio_buffer)

            # 整体效果
            logger.info("应用后期处理...")

            # 轻微压缩
            final_audio = np.tanh(final_audio * 1.2)

            # 标准化
            peak = np.max(np.abs(final_audio))
            if peak > 0:
                final_audio = final_audio / peak * 0.9

            # 保存
            import tempfile
            import os
            wav_path = os.path.join(tempfile.gettempdir(), f"{stock_symbol}_btcv5.wav")
            sf.write(wav_path, final_audio, self.sample_rate)

            logger.info(f"BTC v5.0 保存到: {wav_path}")
            return wav_path

        return None


class SynthesizerComposer:
    """兼容接口"""

    def __init__(self, sample_rate: int = 44100):
        self.composer = BTCComposerV5(sample_rate)

    def compose(self, stock_data, stock_symbol: str = "STOCK") -> str:
        return self.composer.compose(stock_data, stock_symbol)


# 测试
if __name__ == '__main__':
    import pandas as pd
    import numpy as np
    import os

    print("=" * 60)
    print("BTC 合成器 v5.0 - 情绪映射版")
    print("=" * 60)
    print("\n核心改进:")
    print("  1. 价格位置→音高八度 (渐进式)")
    print("  2. 滤波器截止频率→情绪亮度 (关键！)")
    print("  3. 响度→情绪强度")
    print("  4. 从 C2 (65Hz) 逐步上升到 D4 (299Hz)")
    print()

    dates = pd.date_range(start='2023-01-01', periods=40, freq='D')
    np.random.seed(42)

    # 模拟 BTC 式走势: 横盘→上涨→下跌→暴涨
    trend = np.concatenate([
        np.linspace(0, 2, 8),       # 横盘小涨
        np.linspace(2, 20, 8),     # 上涨
        np.linspace(20, 5, 8),      # 下跌
        np.linspace(5, 50, 8),      # 暴涨
        np.linspace(50, 30, 8),     # 回调
    ])
    prices = 100 + trend + np.random.randn(40) * 2

    df = pd.DataFrame({
        'Close': prices,
        'Volume': np.random.randint(1000000, 10000000, 40)
    }, index=dates)

    composer = SynthesizerComposer()
    wav_path = composer.compose(df, "BTC_V5_TEST")

    import soundfile as sf
    audio, sr = sf.read(wav_path)
    print(f"\n✅ BTC v5.0 已生成!")
    print(f"路径: {wav_path}")
    print(f"时长: {len(audio)/sr:.1f}秒")
    print(f"大小: {os.path.getsize(wav_path)/1024:.0f}KB")
    print("=" * 60)
