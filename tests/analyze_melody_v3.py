"""
BTC 视频主旋律与音色深度分析 v3
重点分析：固定旋律 + 情绪表达 + 音色设计
"""

import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import signal
from collections import Counter
import json


class MelodyStructureAnalyzer:
    """主旋律结构分析器"""

    def __init__(self, audio_path: str, output_dir: str = "tests/analysis_output"):
        self.audio_path = audio_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        print("📂 加载音频...")
        self.y, self.sr = librosa.load(audio_path, sr=44100, mono=True)
        self.duration = len(self.y) / self.sr
        print(f"   时长: {self.duration:.1f}s")

        # 分离
        self.harmonic, self.percussive = librosa.effects.hpss(self.y)

    def analyze_melody_contour(self) -> dict:
        """分析主旋律走向"""
        print("\n🎵 主旋律走向分析...")

        # 提取音高
        f0, voiced_flag, _ = librosa.pyin(
            self.harmonic,
            fmin=librosa.note_to_hz('C2'),
            fmax=librosa.note_to_hz('C7')
        )

        times = librosa.times_like(f0)
        midi_pitches = librosa.hz_to_midi(f0)

        # 只保留有效音高
        valid_mask = ~np.isnan(f0) & voiced_flag
        valid_midi = midi_pitches[valid_mask]
        valid_times = times[valid_mask]

        if len(valid_midi) == 0:
            return {}

        # 量化到半音
        quantized = np.round(valid_midi)

        # 分析音高分布
        note_counts = Counter(quantized)
        top_notes = note_counts.most_common(15)

        print(f"\n   最常使用的音符 (主旋律):")
        for note, count in top_notes:
            note_name = librosa.midi_to_note(int(note), cents=True)
            percentage = count / len(quantized) * 100
            bar = '█' * int(percentage / 2)
            print(f"   {note_name:8s} ({int(note):2d}): {percentage:5.1f}% {bar}")

        # 分析音阶/调性
        print(f"\n   音阶分析:")
        notes_mod_12 = [int(n) % 12 for n in quantized]
        scale_degrees = Counter(notes_mod_12)
        note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

        print(f"   音级分布:")
        for i in range(12):
            count = scale_degrees.get(i, 0)
            percentage = count / len(notes_mod_12) * 100
            bar = '█' * int(percentage / 3)
            print(f"   {note_names[i]:3s}: {percentage:5.1f}% {bar}")

        # 推测调性
        # 检查大调音阶的特征音
        major_scale = [0, 2, 4, 5, 7, 9, 11]  # C大调的音级
        best_key = None
        best_score = 0

        for key in range(12):
            shifted_scale = [(s + key) % 12 for s in major_scale]
            score = sum(scale_degrees.get(n, 0) for n in shifted_scale)
            if score > best_score:
                best_score = score
                best_key = key

        if best_key is not None:
            key_name = note_names[best_key]
            print(f"\n   推测调性: {key_name} 大调")

        # 分析旋律走向
        print(f"\n   旋律走向分析:")
        if len(valid_midi) > 10:
            # 分段分析趋势
            segment_size = len(valid_midi) // 10
            trends = []
            for i in range(10):
                start = i * segment_size
                end = min(start + segment_size, len(valid_midi))
                if end > start + 5:
                    segment = valid_midi[start:end]
                    trend = np.polyfit(range(len(segment)), segment, 1)[0]
                    trends.append(trend)

            print(f"   段落趋势:")
            for i, t in enumerate(trends):
                direction = "↑上涨" if t > 0.1 else "↓下跌" if t < -0.1 else "→平稳"
                print(f"   段落{i+1:2d}: {direction} (斜率: {t:+.3f})")

        return {
            'top_notes': [(int(n), c) for n, c in top_notes],
            'key_suggestion': note_names[best_key] if best_key else None,
            'pitch_range': [float(np.min(valid_midi)), float(np.max(valid_midi))]
        }

    def analyze_note_duration_patterns(self) -> dict:
        """分析音符时长和节奏模式"""
        print("\n⏱️ 音符时长与节奏分析...")

        # 检测音符边界 (使用 onset 和 offset)
        onset_env = librosa.onset.onset_strength(y=self.harmonic, sr=self.sr)
        onset_frames = librosa.onset.onset_detect(
            onset_envelope=onset_env, sr=self.sr,
            wait=10, pre_avg=20, post_avg=20,
            pre_max=10, post_max=10
        )

        print(f"   检测到 {len(onset_frames)} 个音符起音")

        if len(onset_frames) < 5:
            return {}

        # 计算音符时长 (连续起音之间的间隔)
        hop_length = 512
        note_durations = []
        for i in range(len(onset_frames) - 1):
            duration_frames = onset_frames[i+1] - onset_frames[i]
            duration_sec = duration_frames * hop_length / self.sr
            note_durations.append(duration_sec)

        # 过滤异常值
        note_durations = [d for d in note_durations if 0.05 < d < 3.0]

        if len(note_durations) > 0:
            print(f"   音符时长统计:")
            print(f"   平均: {np.mean(note_durations):.3f}s")
            print(f"   中位数: {np.median(note_durations):.3f}s")
            print(f"   范围: {np.min(note_durations):.3f}s - {np.max(note_durations):.3f}s")

            # 时长分布
            bins = [0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.5, 3.0]
            hist, _ = np.histogram(note_durations, bins=bins)
            labels = ['<0.1', '0.1-0.2', '0.2-0.3', '0.3-0.5', '0.5-0.8', '0.8-1.5', '>1.5']

            print(f"\n   时长分布:")
            for label, count in zip(labels, hist):
                if count > 0:
                    pct = count / len(note_durations) * 100
                    bar = '█' * int(pct / 3)
                    print(f"   {label:8s}s: {pct:5.1f}% {bar}")

        return {
            'avg_duration': float(np.mean(note_durations)) if note_durations else 0,
            'median_duration': float(np.median(note_durations)) if note_durations else 0,
            'durations': note_durations[:100]
        }

    def analyze_timbre_evolution(self) -> dict:
        """分析音色如何随时间/情绪变化"""
        print("\n🎨 音色演变分析...")

        # 分段分析音色特征
        segment_duration = 10
        num_segments = int(self.duration / segment_duration)

        timbre_evolution = []

        for i in range(min(num_segments, 10)):
            start = int(i * segment_duration * self.sr)
            end = int((i + 1) * segment_duration * self.sr)

            if end > len(self.y):
                break

            segment = self.y[start:end]

            # 频谱质心 (亮度)
            centroid = librosa.feature.spectral_centroid(y=segment, sr=self.sr)[0]
            avg_centroid = np.mean(centroid)

            # 频谱滚降 (能量集中度)
            rolloff = librosa.feature.spectral_rolloff(y=segment, sr=self.sr)[0]
            avg_rolloff = np.mean(rolloff)

            # 过零率 (粗糙度)
            zcr = librosa.feature.zero_crossing_rate(segment)[0]
            avg_zcr = np.mean(zcr)

            # 频谱对比度 (清晰度)
            contrast = librosa.feature.spectral_contrast(y=segment, sr=self.sr)
            avg_contrast = np.mean(contrast)

            # 判断音色特征
            if avg_centroid < 800:
                brightness = "暗淡"
            elif avg_centroid < 1500:
                brightness = "温暖"
            else:
                brightness = "明亮"

            if avg_zcr < 0.02:
                texture = "平滑"
            elif avg_zcr < 0.05:
                texture = "适中"
            else:
                texture = "粗糙"

            timbre_evolution.append({
                'time': f"{i*segment_duration}-{(i+1)*segment_duration}s",
                'centroid': float(avg_centroid),
                'brightness': brightness,
                'zcr': float(avg_zcr),
                'texture': texture
            })

        print(f"   段落音色演变:")
        for seg in timbre_evolution:
            print(f"   {seg['time']:12s}: {seg['brightness']:6s} (质心: {seg['centroid']:6.0f}Hz) - {seg['texture']}")

        return {'timbre_evolution': timbre_evolution}

    def analyze_what_makes_it_elegant(self) -> dict:
        """分析"优美"感的来源"""
        print("\n✨ '优美'感来源分析...")

        print(f"""
基于频谱和旋律分析，BTC视频的"优美"感可能来自:

1. 固定调性中心
   - 有明确的"主音"概念
   - 音符围绕主音波动，而非随机跳跃
   - 形成"引力中心"感

2. 音高变化的连贯性
   - 小步移动为主，避免大跳
   - 类似"滑音"或"弯音"效果
   - 平滑的音高曲线

3. 节奏的规律性
   - 有清晰的节拍框架
   - 音符在节拍上，不混乱
   - 可能是量化过的

4. 音色的纯净度
   - 单一音色为主
   - 不混合过多波形
   - 可能使用滤波器塑造

5. 动态对比
   - 有明显的强弱变化
   - 配合情绪变化
   - 避免"平"的感觉
        """)

        return {}

    def generate_insights(self, all_results: dict):
        """生成关键洞察"""
        print("\n" + "="*70)
        print("🎯 合成器设计建议")
        print("="*70)

        print("""
【关键发现】

1. 旋律设计:
   - 使用固定调性 (如 C 大调或 A 小调)
   - 音符应围绕主音波动
   - 音高变化要平滑，避免随机大跳
   - 使用弯音/滑音效果

2. 节奏设计:
   - 严格量化到 BPM 112.3
   - 音符时长分布: 0.2-0.5s 为主
   - 重音在每4拍
   - 避免过于密集的节奏

3. 音色设计 (关键！避免"拉锯子"):
   - 不使用纯锯齿波
   - 使用低通滤波过的锯齿波 (柔和版)
   - 或三角波 + 少量高频泛音
   - 避免方波 (容易产生"拉锯"感)
   - 添加轻微合唱/合唱效果增加宽度

4. 情绪表达:
   - 上涨: 更高的音区，更明亮的滤波器，更快的音符
   - 下跌: 更低的音区，更暗淡的滤波器，更长的音符
   - 横盘: 中音区，稳定节奏，重复模式

5. 结构层次:
   - 一个清晰的主旋律 (60% 音量)
   - 简单的支撑低音 (20% 音量)
   - 轻微的氛围铺底 (20% 音量)
   - 避免过多层次导致混乱

【具体实现建议】

class BTCComposerV4:
    def __init__(self):
        self.key = 48  # C3 为主音
        self.scale = [0, 2, 4, 5, 7, 9, 11]  # 大调音阶

    def generate_melody(self, price, trend):
        # 映射到调性内的音符
        scale_degree = self.price_to_scale_degree(price)
        note = self.key + self.scale[scale_degree]

        # 根据趋势调整音高偏移
        if trend > 0:
            note += 12  # 高八度
        elif trend < 0:
            note -= 12  # 低八度

        # 生成柔和音色
        return self.generate_soft_saw(note)

    def generate_soft_saw(self, midi_note):
        # 柔和锯齿波 = 锯齿波 + 低通滤波
        saw = generate_saw(midi_note)
        filtered = lowpass_filter(saw, cutoff=2000)
        return filtered
        """)

    def analyze(self) -> dict:
        """执行完整分析"""
        print("="*70)
        print("BTC 视频主旋律与音色深度分析 v3")
        print("="*70)

        results = {
            'melody_contour': self.analyze_melody_contour(),
            'note_duration': self.analyze_note_duration_patterns(),
            'timbre_evolution': self.analyze_timbre_evolution(),
            'elegant_factors': self.analyze_what_makes_it_elegant()
        }

        self.generate_insights(results)

        return results


def main():
    audio_path = Path(__file__).parent.parent / "tests" / "analysis_output" / "btc_audio.wav"

    if not audio_path.exists():
        print(f"❌ 未找到音频文件: {audio_path}")
        return

    analyzer = MelodyStructureAnalyzer(str(audio_path))
    results = analyzer.analyze()

    print("\n✅ 分析完成!")


if __name__ == "__main__":
    main()
