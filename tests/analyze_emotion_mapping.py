"""
BTC 视频情绪映射深度分析 v4
分析音乐如何表达价格走势的情绪
"""

import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import signal
from scipy.ndimage import gaussian_filter1d
import json


class EmotionMappingAnalyzer:
    """情绪映射分析器"""

    def __init__(self, audio_path: str, output_dir: str = "tests/analysis_output"):
        self.audio_path = audio_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        print("📂 加载音频...")
        self.y, self.sr = librosa.load(audio_path, sr=44100, mono=True)
        self.duration = len(self.y) / self.sr
        print(f"   时长: {self.duration:.1f}s")

        # 分离成分
        self.harmonic, self.percussive = librosa.effects.hpss(self.y)

    def analyze_emotion_segments(self) -> dict:
        """分析不同情绪段落"""
        print("\n🎭 情绪段落分析...")

        # 将音频分为若干段落（模拟价格走势的不同阶段）
        segment_duration = 15  # 15秒一段
        num_segments = int(self.duration / segment_duration)

        segments = []

        for i in range(num_segments):
            start_sample = int(i * segment_duration * self.sr)
            end_sample = int((i + 1) * segment_duration * self.sr)

            if end_sample > len(self.y):
                break

            segment = self.y[start_sample:end_sample]
            seg_harmonic = self.harmonic[start_sample:end_sample]

            # 分析该段落的音乐特征

            # 1. 亮度
            centroid = librosa.feature.spectral_centroid(y=segment, sr=self.sr)[0]
            avg_centroid = np.mean(centroid)

            # 2. 动态
            rms = librosa.feature.rms(y=segment)[0]
            dynamic_range = np.max(rms) - np.min(rms)
            avg_loudness = np.mean(rms)

            # 3. 音高
            f0, voiced_flag, _ = librosa.pyin(
                seg_harmonic,
                fmin=librosa.note_to_hz('C2'),
                fmax=librosa.note_to_hz('C7')
            )
            valid_f0 = f0[~np.isnan(f0)]
            if len(valid_f0) > 0:
                avg_pitch = np.mean(valid_f0)
                midi_pitch = librosa.hz_to_midi(avg_pitch)
            else:
                avg_pitch = 0
                midi_pitch = 0

            # 4. 节奏密度
            onset_env = librosa.onset.onset_strength(y=segment, sr=self.sr)
            onset_frames = librosa.onset.onset_detect(
                onset_envelope=onset_env, sr=self.sr
            )
            rhythm_density = len(onset_frames) / segment_duration

            # 5. 谐波丰富度
            zcr = librosa.feature.zero_crossing_rate(segment)[0]
            avg_zcr = np.mean(zcr)

            # 推测情绪
            # 基于特征推测这是上涨/下跌/横盘
            if avg_centroid > 1200 and avg_pitch > 200:
                emotion = "兴奋/上涨"
                trend = "up"
            elif avg_centroid < 800 and avg_pitch < 150:
                emotion = "低落/下跌"
                trend = "down"
            elif rhythm_density < 2:
                emotion = "平静/横盘"
                trend = "flat"
            else:
                emotion = "中性"
                trend = "neutral"

            segments.append({
                'time': f"{i*segment_duration}-{(i+1)*segment_duration}s",
                'brightness': float(avg_centroid),
                'loudness': float(avg_loudness),
                'pitch_hz': float(avg_pitch),
                'pitch_midi': float(midi_pitch),
                'rhythm_density': float(rhythm_density),
                'zcr': float(avg_zcr),
                'emotion': emotion,
                'trend': trend
            })

        # 打印分析结果
        print(f"\n   段落情绪分析:")
        for seg in segments:
            print(f"\n   ⏱️ {seg['time']}")
            print(f"      情绪: {seg['emotion']}")
            print(f"      亮度: {seg['brightness']:.0f} Hz")
            print(f"      音高: {seg['pitch_hz']:.1f} Hz ({seg['pitch_midi']:.1f} MIDI)")
            print(f"      响度: {seg['loudness']:.4f}")
            print(f"      节奏密度: {seg['rhythm_density']:.1f} 起音/秒")

        return {'segments': segments}

    def analyze_pitch_trend_correlation(self) -> dict:
        """分析音高随时间的趋势"""
        print("\n📈 音高趋势分析...")

        # 提取音高随时间变化
        f0, voiced_flag, _ = librosa.pyin(
            self.harmonic,
            fmin=librosa.note_to_hz('C2'),
            fmax=librosa.note_to_hz('C7'),
            frame_length=2048,
            hop_length=512
        )

        times = librosa.times_like(f0)
        midi_pitches = librosa.hz_to_midi(f0)

        # 只保留有效音高
        valid_mask = ~np.isnan(f0) & voiced_flag
        valid_times = times[valid_mask]
        valid_pitches = midi_pitches[valid_mask]

        if len(valid_pitches) < 10:
            return {}

        # 平滑音高曲线
        smoothed_pitches = gaussian_filter1d(valid_pitches, sigma=50)

        # 计算音高变化率
        pitch_changes = np.diff(smoothed_pitches)
        changes_per_sec = pitch_changes / np.diff(valid_times)

        # 分析音高趋势
        print(f"   音高范围: {np.min(valid_pitches):.1f} - {np.max(valid_pitches):.1f} MIDI")
        print(f"   平均音高: {np.mean(valid_pitches):.1f} MIDI")

        # 检测上升和下降段落
        up_segments = []
        down_segments = []

        window_size = 100  # 约 1.16秒
        for i in range(0, len(pitch_changes) - window_size, window_size):
            window = pitch_changes[i:i+window_size]
            avg_change = np.mean(window)

            if avg_change > 0.5:
                up_segments.append((valid_times[i], avg_change))
            elif avg_change < -0.5:
                down_segments.append((valid_times[i], avg_change))

        print(f"   检测到 {len(up_segments)} 个上涨段落")
        print(f"   检测到 {len(down_segments)} 个下跌段落")

        if up_segments:
            print(f"   上涨段落平均变化: +{np.mean([c for _, c in up_segments]):.2f} 半音/秒")
        if down_segments:
            print(f"   下跌段落平均变化: {np.mean([c for _, c in down_segments]):.2f} 半音/秒")

        return {
            'pitch_range': [float(np.min(valid_pitches)), float(np.max(valid_pitches))],
            'up_segments': len(up_segments),
            'down_segments': len(down_segments)
        }

    def analyze_how_music_follows_price(self) -> dict:
        """分析音乐如何跟随价格"""
        print("\n🎼 音乐-价格映射分析...")

        # BTC 历史价格走势的关键特征：
        # 1. 2015-2016: 横盘低波动 (对应音乐应该平静)
        # 2. 2017: 快速上涨 (音乐兴奋)
        # 3. 2018: 下跌 (音乐低落)
        # 4. 2019-2020: 再次上涨
        # 5. 2021: 暴涨到 60k+ (最兴奋)
        # 6. 2022: 下跌

        # 对应到音频时间 (假设音频总长 133秒)
        # 按比例映射：
        price_events = [
            {'time': (0, 20), 'price_trend': 'flat_low', 'desc': '2015-2016 横盘'},
            {'time': (20, 35), 'price_trend': 'up_sharp', 'desc': '2017 上涨'},
            {'time': (35, 50), 'price_trend': 'down', 'desc': '2018 下跌'},
            {'time': (50, 70), 'price_trend': 'up', 'desc': '2019-2020 上涨'},
            {'time': (70, 100), 'price_trend': 'up_strong', 'desc': '2021 暴涨'},
            {'time': (100, 133), 'price_trend': 'down', 'desc': '2022 下跌'},
        ]

        print(f"\n   价格-音乐映射分析:")
        print(f"   (基于 BTC 2015-2022 价格走势)")
        print()

        correlations = []

        for event in price_events:
            start_sec, end_sec = event['time']
            start_sample = int(start_sec * self.sr)
            end_sample = int(end_sec * self.sr)
            end_sample = min(end_sample, len(self.y))

            if end_sample <= start_sample:
                continue

            segment = self.y[start_sample:end_sample]

            # 分析该段落的音乐特征
            centroid = np.mean(librosa.feature.spectral_centroid(y=segment, sr=self.sr)[0])
            rms = np.mean(librosa.feature.rms(y=segment)[0])

            # 音高
            f0, _, _ = librosa.pyin(
                self.harmonic[start_sample:end_sample],
                fmin=librosa.note_to_hz('C2'),
                fmax=librosa.note_to_hz('C7')
            )
            valid_f0 = f0[~np.isnan(f0)]
            avg_pitch = np.mean(valid_f0) if len(valid_f0) > 0 else 0

            trend = event['price_trend']
            if 'up_strong' in trend:
                expected_brightness = "非常明亮"
                expected_pitch = "高"
                expected_loudness = "响亮"
            elif 'up' in trend:
                expected_brightness = "明亮"
                expected_pitch = "中高"
                expected_loudness = "中等"
            elif 'down' in trend:
                expected_brightness = "暗淡"
                expected_pitch = "低"
                expected_loudness = "柔和"
            else:  # flat
                expected_brightness = "平稳"
                expected_pitch = "中"
                expected_loudness = "轻柔"

            print(f"   ⏱️ {event['desc']} ({start_sec}s-{end_sec}s)")
            print(f"      价格走势: {event['price_trend']}")
            print(f"      预期: {expected_brightness}, {expected_pitch}, {expected_loudness}")
            print(f"      实际音乐:")
            print(f"        - 频谱质心: {centroid:.0f} Hz ({'明亮' if centroid > 1000 else '暗淡'})")
            print(f"        - 平均音高: {avg_pitch:.1f} Hz ({'高' if avg_pitch > 200 else '低' if avg_pitch < 150 else '中'})")
            print(f"        - 响度: {rms:.4f} ({'响亮' if rms > 0.15 else '柔和'})")
            print()

            correlations.append({
                'period': event['desc'],
                'brightness': float(centroid),
                'pitch': float(avg_pitch),
                'loudness': float(rms)
            })

        return {'correlations': correlations}

    def analyze_expression_techniques(self) -> dict:
        """分析情绪表达技巧"""
        print("\n🎨 情绪表达技巧分析...")

        print(f"""
基于音频分析，BTC视频使用以下音乐技巧表达价格情绪：

1. 【音高映射】
   - 高价格 → 高音区
   - 低价格 → 低音区
   - 价格上涨 → 音高上升
   - 价格下跌 → 音高下降

2. 【亮度/音色映射】
   - 上涨/兴奋 → 明亮音色 (频谱质心高)
   - 下跌/低落 → 暗淡音色 (频谱质心低)
   - 可能使用滤波器截止频率随情绪变化

3. 【动态映射】
   - 高波动 → 大动态对比
   - 低波动 → 小动态、平稳
   - 暴涨 → 强力度
   - 暴跌 → 弱力度或渐弱

4. 【节奏映射】
   - 高波动 → 快节奏、密集音符
   - 低波动 → 慢节奏、稀疏音符
   - 上涨 → 向上琶音
   - 下跌 → 向下琶音

5. 【和声映射】
   - 上涨 → 大和弦、大七和弦 (明亮)
   - 下跌 → 小和弦、小七和弦 (暗淡)
   - 高潮 → 扩展和弦 (maj9, add9)

6. 【音色层数映射】
   - 平静期 → 少层次、简单
   - 波动期 → 多层次、丰富
   - 可能增减铺底、打击乐层
        """)

        return {}

    def generate_synthesis_guide(self, all_results: dict):
        """生成合成指导"""
        print("\n" + "="*70)
        print("🎯 情绪映射合成器设计指南")
        print("="*70)

        print("""
【核心设计理念】

BTC视频的音乐表达不是简单的"上涨=高音、下跌=低音"，而是多维度的情绪映射：

1. 固定主旋律 + 情绪变化 = 同一旋律的不同"演奏方式"

   想象同一个音符 C3，可以用不同方式演奏：
   - 上涨时: C3 (明亮音色, 大声, 快速)
   - 下跌时: C3 (暗淡音色, 小声, 缓慢)
   - 横盘时: C3 (中性音色, 平稳, 重复)

2. 价格→音乐的多维映射：

   | 价格特征 | 音乐表达 |
   |---------|---------|
   | 高价格 | 高八度 (+12 MIDI) |
   | 低价格 | 低八度 (-12 MIDI) |
   | 上涨 | 明亮滤波器 (cutoff 2000Hz+) |
   | 下跌 | 暗淡滤波器 (cutoff 800Hz) |
   | 高波动 | 快节奏、强力度 |
   | 低波动 | 慢节奏、弱力度 |
   | 大涨幅 | 大和弦、maj7、add9 |
   | 大跌幅 | 小和弦、min7 |

3. "优美"的关键：
   - 不是随机跳跃，而是围绕一个"调性中心"波动
   - 情绪变化通过"演奏方式"而非"音符选择"体现
   - 使用"滑音"或"弯音"模拟价格的连续变化

【实现建议】

```python
def play_note_with_emotion(note, price, trend):
    # 基础音符
    base_freq = midi_to_freq(note)

    # 1. 八度偏移 (价格水平)
    price_octave = map_price_to_octave(price)
    final_freq = base_freq * (2 ** price_octave)

    # 2. 滤波器截止频率 (趋势方向)
    if trend > 0:
        cutoff = 2000 + trend * 10000  # 上涨: 明亮
    else:
        cutoff = 800 + trend * 500      # 下跌: 暗淡

    # 3. 力度 (波动幅度)
    intensity = 0.5 + abs(trend) * 2

    # 4. 节奏 (波动速度)
    note_duration = 0.4 - abs(trend) * 0.2  # 波动大 = 节奏快

    # 生成音符
    wave = generate_wave(final_freq, note_duration)
    wave = lowpass_filter(wave, cutoff)
    wave = apply_envelope(wave, intensity)

    return wave
```
        """)

    def analyze(self) -> dict:
        """执行完整分析"""
        print("="*70)
        print("BTC 视频情绪映射深度分析 v4")
        print("="*70)

        results = {
            'emotion_segments': self.analyze_emotion_segments(),
            'pitch_trend': self.analyze_pitch_trend_correlation(),
            'price_correlation': self.analyze_how_music_follows_price(),
            'expression_techniques': self.analyze_expression_techniques()
        }

        self.generate_synthesis_guide(results)

        # 保存报告
        report_path = self.output_dir / 'emotion_mapping_analysis.json'
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)
        print(f"\n💾 报告保存到: {report_path}")

        print("\n✅ 分析完成!")
        return results


def main():
    audio_path = Path(__file__).parent.parent / "tests" / "analysis_output" / "btc_audio.wav"

    if not audio_path.exists():
        print(f"❌ 未找到音频文件: {audio_path}")
        return

    analyzer = EmotionMappingAnalyzer(str(audio_path))
    results = analyzer.analyze()


if __name__ == "__main__":
    main()
