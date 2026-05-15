"""
情绪驱动作曲器 - 直接映射价格走势到音乐情绪
参考BTC声化视频的实现方式
"""

import numpy as np
from typing import List, Dict
from music21 import note, stream, instrument, articulations
from music21.key import Key
import pandas as pd


class EmotionComposer:
    """
    情绪驱动作曲器

    核心思想：价格走势直接映射到音乐情绪
    - 上涨 → 上行音阶、明亮、强力度、快节奏
    - 下跌 → 下行音阶、暗淡、弱力度、慢节奏
    - 横盘 → 环绕音、中性、中力度、稳定节奏
    """

    def __init__(self):
        self.base_tempo = 120

    def compose(self, stock_data: pd.DataFrame, stock_symbol: str = "STOCK"):
        """
        创作情绪驱动的音乐
        """
        import logging
        logger = logging.getLogger(__name__)
        logger.info(f"开始创作情绪音乐 {stock_symbol}")

        # 准备数据
        df = stock_data.copy()
        for col in ['Close', 'Volume']:
            if col in df.columns:
                df[col] = df[col].astype(float)

        closes = df['Close'].values
        volumes = df['Volume'].values if 'Volume' in df.columns else np.ones(len(closes))

        # 计算价格变化率
        changes = np.diff(closes) / closes[:-1]
        changes = np.append(changes, 0)

        # 计算趋势方向（平滑后的变化）
        window = min(5, len(changes) // 10)
        if window > 1:
            trend = pd.Series(changes).rolling(window, min_periods=1).mean().values
        else:
            trend = changes

        # 创建声部
        melody_part = stream.Part()
        bass_part = stream.Part()

        # 设置乐器
        melody_part.insert(0, instrument.ElectricGuitar())  # 合成器主音
        bass_part.insert(0, instrument.ElectricBass())     # 低音

        # 确定调性和速度
        overall_trend = np.mean(changes)
        if overall_trend > 0:
            key = 'C'
            mode = 'major'
            tempo_bpm = 130
        elif overall_trend < -0.1:
            key = 'A'
            mode = 'minor'
            tempo_bpm = 100
        else:
            key = 'C'
            mode = 'minor'
            tempo_bpm = 110

        melody_part.insert(0, Key(key))

        # 生成音乐
        current_time = 0.0

        for i in range(len(closes)):
            change = changes[i] if i < len(changes) else 0
            t = trend[i] if i < len(trend) else 0

            # 根据趋势生成音符
            notes = self._generate_emotion_notes(change, t, key, mode, i)
            bass_notes = self._generate_bass_notes(change, t, key, mode)

            for n in notes:
                n.offset = current_time
                melody_part.append(n)

            for n in bass_notes:
                n.offset = current_time
                bass_part.append(n)

            # 根据趋势确定时值
            if abs(change) > 0.05:  # 大波动
                duration = 0.25  # 短音符
            elif abs(change) > 0.02:  # 中等波动
                duration = 0.5
            else:  # 小波动
                duration = 1.0

            current_time += duration

        # 合并
        full_score = stream.Score()
        full_score.insert(0, melody_part)
        full_score.insert(0, bass_part)

        logger.info(f"情绪音乐创作完成，时长 {current_time:.1f} 拍")
        return full_score

    def _generate_emotion_notes(self, change: float, trend: float,
                                 key: str, mode: str, index: int) -> List[note.Note]:
        """
        根据情绪生成音符

        Args:
            change: 价格变化率
            trend: 趋势方向
            key: 调性
            mode: 调式

        Returns:
            音符列表
        """
        notes = []

        # 确定音阶
        if mode == 'major':
            scale = [60, 62, 64, 65, 67, 69, 71]  # C大调
        else:
            scale = [57, 59, 60, 62, 64, 65, 67]  # A小调

        # 根据变化确定音高
        if change > 0.05:  # 大涨
            # 音高上行，使用大跳
            pitch_idx = 4 + min(3, int(change * 10))  # 从第5音开始
            velocity = 100 + min(27, int(change * 200))  # 强力度
            duration = 0.25  # 短促有力

            # 添加上行琶音
            for j in range(3):
                n = note.Note()
                n.pitch.midi = scale[min(len(scale)-1, pitch_idx + j)]
                n.duration.quarterLength = 0.125
                n.volume.velocity = velocity
                n.articulations.append(articulations.Accent())
                n.offset = j * 0.1
                notes.append(n)

        elif change > 0.02:  # 小涨
            pitch_idx = 3 + min(2, int(change * 20))
            velocity = 85
            duration = 0.5

            n = note.Note()
            n.pitch.midi = scale[pitch_idx]
            n.duration.quarterLength = duration
            n.volume.velocity = velocity
            notes.append(n)

        elif change < -0.05:  # 大跌
            # 音高下行，使用低八度
            pitch_idx = max(0, 3 - int(abs(change) * 10))
            velocity = max(40, 70 - int(abs(change) * 100))
            duration = 0.5

            n = note.Note()
            n.pitch.midi = scale[pitch_idx] - 12  # 低八度
            n.duration.quarterLength = duration
            n.volume.velocity = velocity
            n.articulations.append(articulations.Staccato())
            notes.append(n)

        elif change < -0.02:  # 小跌
            pitch_idx = max(0, 2 - int(abs(change) * 20))
            velocity = 60
            duration = 0.75

            n = note.Note()
            n.pitch.midi = scale[pitch_idx]
            n.duration.quarterLength = duration
            n.volume.velocity = velocity
            notes.append(n)

        else:  # 横盘
            # 使用环绕音，中性力度
            pitch_idx = 2  # 中音
            velocity = 70
            duration = 1.0

            n = note.Note()
            n.pitch.midi = scale[pitch_idx]
            n.duration.quarterLength = duration
            n.volume.velocity = velocity

            # 横盘时添加轻微颤音效果
            if index % 4 == 0:
                n.articulations.append(articulations.DetachedLegato())

            notes.append(n)

        return notes

    def _generate_bass_notes(self, change: float, trend: float,
                             key: str, mode: str) -> List[note.Note]:
        """
        生成低音

        低音跟随价格趋势，但更稳定
        """
        notes = []

        # 基础低音
        if mode == 'major':
            base_pitch = 36  # C2
        else:
            base_pitch = 33  # A1

        # 根据趋势调整
        if trend > 0.03:
            # 上涨趋势：使用属音，有力
            pitch = base_pitch + 7  # 五度
            velocity = 90
        elif trend < -0.03:
            # 下跌趋势：使用主音，沉稳
            pitch = base_pitch
            velocity = 70
        else:
            # 横盘：使用下属音
            pitch = base_pitch + 5
            velocity = 80

        n = note.Note()
        n.pitch.midi = pitch
        n.duration.quarterLength = 1.0  # 长音稳定
        n.volume.velocity = velocity
        n.articulations.append(articulations.DetachedLegato())

        notes.append(n)
        return notes


# 用于测试
if __name__ == '__main__':
    composer = EmotionComposer()

    # 创建测试数据
    import pandas as pd
    import numpy as np

    dates = pd.date_range(start='2023-01-01', periods=100, freq='D')
    prices = 100 + np.cumsum(np.random.randn(100) * 2)

    df = pd.DataFrame({
        'Close': prices,
        'Volume': np.random.randint(1000000, 10000000, 100)
    }, index=dates)

    score = composer.compose(df, "TEST")
    print(f"Created score with {len(score.flat)} elements")
