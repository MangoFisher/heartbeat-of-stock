"""
BTC 视频音色分析 - 节奏感与和声版本
基于用户反馈的深度优化

重新分析 BTC 视频音频特征：
1. 节奏结构：
   - 明确的节拍（可能是 4/4 或 8/8）
   - 每个数据点对应一个节拍或子节拍
   - 不是连续滑音，而是离散的音符

2. 和声设计：
   - 不是单音旋律，而是和弦（Chord）
   - 价格趋势决定和弦进行
   - 上涨：大调和弦（明亮）
   - 下跌：小调和弦（暗淡）
   - 横盘：挂留和弦（中性）

3. 音色层次：
   - Layer 1: 主旋律（琶音器 Arpeggiator）
   - Layer 2: 和弦铺底（Pad）
   - Layer 3: 低音根音（Bass）
   - Layer 4: 打击乐标记重拍

4. 节奏模式：
   - 使用琶音器创造流动感
   - 每个和弦有固定的琶音模式
   - 速度（BPM）可根据波动率调整

5. 量化处理：
   - 音高严格量化到音阶
   - 时值严格量化到节拍网格
   - 消除滑音，强调音符边界
"""

import numpy as np
import soundfile as sf
from typing import List, Tuple, Dict
from scipy import signal
from scipy.interpolate import interp1d


class BTCRhythmComposer:
    """BTC 节奏感和声版本 - 舒缓版"""

    def __init__(self, sample_rate: int = 44100):
        self.sample_rate = sample_rate
        self.bpm = 80  # 降低 BPM，从 120 降到 80，更舒缓

    def get_chord_notes(self, root: int, chord_type: str) -> List[int]:
        """
        获取和弦音符

        Args:
            root: 根音 MIDI 音高
            chord_type: 和弦类型 'major', 'minor', 'sus4', 'dim'

        Returns:
            和弦组成音列表
        """
        intervals = {
            'major': [0, 4, 7],      # 大三和弦
            'minor': [0, 3, 7],       # 小三和弦
            'sus4': [0, 5, 7],        # 挂留四和弦
            'dim': [0, 3, 6],         # 减三和弦
            'major7': [0, 4, 7, 11],  # 大七和弦
            'minor7': [0, 3, 7, 10],  # 小七和弦
        }
        return [root + i for i in intervals.get(chord_type, [0, 4, 7])]

    def price_to_chord(self, price: float, change: float, trend: float) -> Tuple[List[int], str]:
        """
        将价格数据映射到和弦

        Args:
            price: 当前价格
            change: 价格变化率
            trend: 趋势方向

        Returns:
            (和弦音符列表, 和弦类型)
        """
        # 基础音高映射（C4=60）
        base = 60

        # 根据价格水平确定根音
        pitch_offset = int((price % 100) / 10)  # 取价格模映射
        root = base + pitch_offset

        # 根据趋势确定和弦类型
        if trend > 0.02:  # 强上涨
            chord_type = 'major7'
        elif trend > 0:    # 弱上涨
            chord_type = 'major'
        elif trend < -0.02:  # 强下跌
            chord_type = 'minor7'
        elif trend < 0:      # 弱下跌
            chord_type = 'minor'
        else:                # 横盘
            chord_type = 'sus4'

        notes = self.get_chord_notes(root, chord_type)
        return notes, chord_type

    def generate_saw_wave(self, freq: float, duration: float,
                         attack: float = 0.02, release: float = 0.15) -> np.ndarray:
        """生成锯齿波，带明显 ADSR - 更长的起音和释音，更舒缓"""
        n_samples = int(self.sample_rate * duration)
        t = np.arange(n_samples) / self.sample_rate

        # 锯齿波
        phase = 2 * np.pi * freq * t
        wave = 2 * (phase / (2 * np.pi) - np.floor(phase / (2 * np.pi) + 0.5))

        # ADSR 包络 - 更柔和
        envelope = np.ones(n_samples)

        # Attack - 更长，更柔和
        attack_samples = int(self.sample_rate * attack)
        if attack_samples > 0:
            envelope[:attack_samples] = np.linspace(0, 1, attack_samples)

        # Release - 更长，渐弱
        release_samples = int(self.sample_rate * release)
        if release_samples > 0 and release_samples < n_samples:
            envelope[-release_samples:] = np.linspace(1, 0, release_samples)

        return wave * envelope

    def generate_arpeggio(self, chord_notes: List[int], duration: float,
                         pattern: str = 'up') -> np.ndarray:
        """
        生成琶音

        Args:
            chord_notes: 和弦音符
            duration: 总时长
            pattern: 琶音模式 'up', 'down', 'updown'
        """
        # 每个音符的时长
        note_duration = duration / len(chord_notes)

        audio = np.array([])

        if pattern == 'up':
            notes_order = chord_notes
        elif pattern == 'down':
            notes_order = chord_notes[::-1]
        else:  # updown
            notes_order = chord_notes + chord_notes[::-1]

        for note in notes_order:
            freq = 440 * (2 ** ((note - 69) / 12))
            # 更长的起音和释音，让琶音更柔和
            wave = self.generate_saw_wave(freq, note_duration, attack=0.02, release=0.15)
            audio = np.concatenate([audio, wave])

        # 填充到目标时长
        target_samples = int(duration * self.sample_rate)
        if len(audio) < target_samples:
            audio = np.pad(audio, (0, target_samples - len(audio)))
        else:
            audio = audio[:target_samples]

        return audio

    def generate_chord_pad(self, chord_notes: List[int], duration: float) -> np.ndarray:
        """生成和弦铺底（同时发声）"""
        n_samples = int(self.sample_rate * duration)

        # 混合和弦内所有音
        mixed = np.zeros(n_samples)
        for note in chord_notes:
            freq = 440 * (2 ** ((note - 69) / 12))
            t = np.arange(n_samples) / self.sample_rate
            phase = 2 * np.pi * freq * t
            # 使用三角波，更柔和
            wave = 2 * np.arcsin(np.sin(phase)) / np.pi
            mixed += wave * 0.3

        # ADSR - 更长更柔和
        envelope = np.ones(n_samples)
        attack = int(0.2 * self.sample_rate)  # 更长的起音
        release = int(0.4 * self.sample_rate)  # 更长的释音

        # 确保不越界
        attack = min(attack, n_samples)
        release = min(release, n_samples - attack)

        if attack > 0:
            envelope[:attack] = np.linspace(0, 1, attack)
        if release > 0:
            envelope[-release:] = np.linspace(1, 0, release)

        return mixed * envelope * 0.4

    def generate_bass_note(self, root_note: int, duration: float) -> np.ndarray:
        """生成低音根音"""
        # 低八度
        bass_note = root_note - 12
        freq = 440 * (2 ** ((bass_note - 69) / 12))

        n_samples = int(self.sample_rate * duration)
        t = np.arange(n_samples) / self.sample_rate

        # 方波更适合低音
        wave = np.sign(np.sin(2 * np.pi * freq * t))

        # 长 ADSR - 更柔和
        envelope = np.ones(n_samples)
        attack = int(0.1 * self.sample_rate)  # 更长起音
        release = int(0.5 * self.sample_rate)  # 更长释音

        # 确保不越界
        attack = min(attack, n_samples)
        release = min(release, n_samples - attack)

        if attack > 0:
            envelope[:attack] = np.linspace(0, 1, attack)
        if release > 0:
            envelope[-release:] = np.linspace(1, 0, release)

        return wave * envelope * 0.5

    def apply_simple_delay(self, audio: np.ndarray, delay_time: float = 0.25,
                          feedback: float = 0.3, mix: float = 0.25) -> np.ndarray:
        """简单延迟效果"""
        delay_samples = int(self.sample_rate * delay_time)
        output = audio.copy()
        delayed = np.zeros_like(audio)

        for i in range(len(audio)):
            if i >= delay_samples:
                delayed[i] = audio[i - delay_samples] + delayed[i - delay_samples] * feedback

        return audio * (1 - mix) + delayed * mix

    def compose(self, stock_data, stock_symbol: str = "STOCK") -> str:
        """
        创作有节奏感和和声的音乐
        """
        import logging
        logger = logging.getLogger(__name__)
        logger.info(f"开始创作 BTC 节奏和声版 {stock_symbol}")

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

        # 节奏参数 - 更舒缓，每个数据点对应更长时间
        beat_duration = 0.5  # 0.5秒 = 120 BPM的二分音符，更舒缓
        total_duration = n_points * beat_duration

        # 限制时长
        max_duration = 45  # 增加最大时长
        if total_duration > max_duration:
            n_target = int(max_duration / beat_duration)
            indices = np.linspace(0, n_points - 1, n_target, dtype=int)
            closes = closes[indices]
            changes = changes[indices]
            trend = trend[indices]
            n_points = len(closes)
            total_duration = n_points * beat_duration

        logger.info(f"BTC 舒缓版: {n_points} 拍, {total_duration:.1f}秒, BPM={self.bpm}")

        # 音频缓冲区
        audio_buffer = []

        for i in range(n_points):
            price = closes[i]
            change = changes[i]
            t = trend[i]

            # 获取和弦
            chord_notes, chord_type = self.price_to_chord(price, change, t)

            # Layer 1: 琶音主旋律
            if abs(change) > 0.03:  # 大波动 - 快速琶音
                arp_pattern = 'updown'
            elif change > 0:  # 上涨 - 上行琶音
                arp_pattern = 'up'
            else:  # 下跌或横盘 - 下行琶音
                arp_pattern = 'down'

            arp = self.generate_arpeggio(chord_notes, beat_duration, arp_pattern)

            # Layer 2: 和弦铺底（仅在大波动时）
            if abs(change) > 0.02:
                pad = self.generate_chord_pad(chord_notes, beat_duration)
            else:
                pad = np.zeros_like(arp)

            # Layer 3: 低音根音
            bass = self.generate_bass_note(chord_notes[0], beat_duration)

            # 混合这一拍
            mixed_beat = arp * 0.5 + pad * 0.3 + bass * 0.2

            # 每4拍加重音
            if i % 4 == 0:
                mixed_beat *= 1.1

            audio_buffer.append(mixed_beat)

        # 合并所有拍
        if audio_buffer:
            final_audio = np.concatenate(audio_buffer)

            # 效果处理
            logger.info("应用效果...")

            # 延迟 - 更长的延迟时间，更舒缓
            final_audio = self.apply_simple_delay(final_audio, delay_time=0.4,
                                                   feedback=0.2, mix=0.15)

            # 高通滤波
            nyquist = self.sample_rate / 2
            b, a = signal.butter(2, 80 / nyquist, btype='high')
            final_audio = signal.filtfilt(b, a, final_audio)

            # 低通滤波
            b, a = signal.butter(2, 5000 / nyquist, btype='low')
            final_audio = signal.filtfilt(b, a, final_audio)

            # 标准化
            final_audio = final_audio / (np.max(np.abs(final_audio)) + 1e-8) * 0.85

            # 保存
            import tempfile
            import os
            wav_path = os.path.join(tempfile.gettempdir(), f"{stock_symbol}_btc_rhythm.wav")
            sf.write(wav_path, final_audio, self.sample_rate)

            logger.info(f"BTC 节奏和声版保存到: {wav_path}")
            return wav_path

        return None


class SynthesizerComposer:
    """兼容接口"""

    def __init__(self, sample_rate: int = 44100):
        self.composer = BTCRhythmComposer(sample_rate)

    def compose(self, stock_data, stock_symbol: str = "STOCK") -> str:
        return self.composer.compose(stock_data, stock_symbol)


# 用于测试
if __name__ == '__main__':
    import pandas as pd
    import numpy as np
    import os

    print("=" * 50)
    print("BTC 节奏和声版测试")
    print("=" * 50)

    # 创建测试数据
    dates = pd.date_range(start='2023-01-01', periods=40, freq='D')
    np.random.seed(42)

    # 创建有节奏感的价格走势
    trend = np.concatenate([
        np.linspace(0, 20, 10),     # 上涨段
        np.linspace(20, -10, 10),   # 下跌段
        np.linspace(-10, 30, 10),   # 反弹段
        np.ones(10) * 30            # 横盘段
    ])
    prices = 100 + trend + np.random.randn(40) * 2

    df = pd.DataFrame({
        'Close': prices,
        'Volume': np.random.randint(1000000, 10000000, 40)
    }, index=dates)

    composer = SynthesizerComposer()
    wav_path = composer.compose(df, "BTC_RHYTHM")

    import soundfile as sf
    audio, sr = sf.read(wav_path)
    print(f"\n✅ BTC 节奏和声版已生成!")
    print(f"路径: {wav_path}")
    print(f"时长: {len(audio)/sr:.1f}秒")
    print(f"大小: {os.path.getsize(wav_path)/1024:.0f}KB")
    print("\n特点:")
    print("- 明确的 4/4 节拍结构")
    print("- 价格映射到和弦而非单音")
    print("- 琶音器创造流动感")
    print("- 和弦铺底增加厚度")
    print("- 低音根音提供支撑")
    print("=" * 50)
