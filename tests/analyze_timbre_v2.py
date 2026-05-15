"""
BTC 视频深度频谱和音色分析 v2
专门针对"低沉"问题进行深入分析
"""

import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import soundfile as sf
from pathlib import Path
from scipy import signal
import json


class TimbreAnalyzer:
    """音色深度分析器"""

    def __init__(self, audio_path: str, output_dir: str = "tests/analysis_output"):
        self.audio_path = audio_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 加载音频
        print("📂 加载音频...")
        self.y, self.sr = librosa.load(audio_path, sr=44100, mono=True)
        self.duration = len(self.y) / self.sr
        print(f"   时长: {self.duration:.1f}s, 采样率: {self.sr}Hz")

        # 分离成分
        print("🔍 分离谐波/打击乐成分...")
        self.harmonic, self.percussive = librosa.effects.hpss(self.y)

    def analyze_frequency_balance(self) -> dict:
        """分析频率平衡 - 关键！"""
        print("\n🎚️ 频率平衡分析...")

        # 1. 更细致的频段分析
        freqs = librosa.fft_frequencies(sr=self.sr)
        D = np.abs(librosa.stft(self.y))
        mean_spectrum = np.mean(D, axis=1)

        # 更细致的频段划分
        bands = {
            'sub_bass': (20, 60),      # 超低频
            'deep_bass': (60, 120),    # 深低频
            'bass': (120, 250),        # 低频
            'low_mid': (250, 500),     # 中低频
            'mid': (500, 1000),        # 中频
            'high_mid': (1000, 2000),  # 中高频
            'presence': (2000, 4000),  # 临场感
            'brilliance': (4000, 8000), # 明亮度
            'air': (8000, 20000),      # 空气感
        }

        results = {}
        total_energy = np.sum(mean_spectrum)

        print(f"\n   频段能量分布:")
        for name, (low, high) in bands.items():
            mask = (freqs >= low) & (freqs < high)
            energy = np.sum(mean_spectrum[mask])
            percentage = energy / total_energy * 100 if total_energy > 0 else 0
            avg_intensity = np.mean(mean_spectrum[mask]) if np.any(mask) else 0

            results[name] = {
                'energy': float(energy),
                'percentage': float(percentage),
                'avg_intensity': float(avg_intensity),
                'range': [low, high]
            }

            bar = '█' * int(percentage / 2)
            print(f"   {name:12s} ({low:5d}-{high:5d}Hz): {percentage:5.1f}% {bar}")

        # 判断音色倾向
        bass_energy = results['sub_bass']['percentage'] + results['deep_bass']['percentage'] + results['bass']['percentage']
        treble_energy = results['presence']['percentage'] + results['brilliance']['percentage'] + results['air']['percentage']
        mid_energy = results['mid']['percentage'] + results['high_mid']['percentage']

        print(f"\n   整体倾向:")
        print(f"   低频占比: {bass_energy:.1f}%")
        print(f"   中频占比: {mid_energy:.1f}%")
        print(f"   高频占比: {treble_energy:.1f}%")

        if bass_energy > 50:
            print(f"   ⚠️ 低音过重")
        if treble_energy < 10:
            print(f"   ⚠️ 高频不足")

        results['summary'] = {
            'bass_total': bass_energy,
            'mid_total': mid_energy,
            'treble_total': treble_energy
        }

        return results

    def analyze_harmonic_content(self) -> dict:
        """分析谐波内容 - 检测泛音结构"""
        print("\n🎹 谐波结构分析...")

        # 使用 YIN 检测基频
        f0, voiced_flag, _ = librosa.pyin(
            self.harmonic,
            fmin=librosa.note_to_hz('C2'),
            fmax=librosa.note_to_hz('C6')
        )

        valid_f0 = f0[~np.isnan(f0)]

        if len(valid_f0) == 0:
            return {}

        # 分析基频分布
        print(f"   基频统计:")
        print(f"   范围: {np.min(valid_f0):.1f} - {np.max(valid_f0):.1f} Hz")
        print(f"   平均: {np.mean(valid_f0):.1f} Hz")
        print(f"   中位数: {np.median(valid_f0):.1f} Hz")

        # 检测泛音
        # 使用 FFT 找主要峰值
        D = np.abs(librosa.stft(self.harmonic))
        mean_spec = np.mean(D, axis=1)
        freqs = librosa.fft_frequencies(sr=self.sr)

        # 找峰值
        peaks, properties = signal.find_peaks(mean_spec, height=np.max(mean_spec)*0.05, distance=50)
        peak_freqs = freqs[peaks]
        peak_amps = mean_spec[peaks]

        # 按幅度排序
        sorted_idx = np.argsort(peak_amps)[::-1]
        top_peaks = [(peak_freqs[i], peak_amps[i]) for i in sorted_idx[:20]]

        print(f"\n   主要频率成分 (前10):")
        for i, (freq, amp) in enumerate(top_peaks[:10]):
            note = librosa.hz_to_note(freq, cents=True) if 20 < freq < 4000 else 'N/A'
            rel_amp = amp / top_peaks[0][1] * 100
            print(f"   {i+1:2d}. {freq:7.1f} Hz {note:15s} 相对幅度: {rel_amp:5.1f}%")

        # 分析泛音与基频的比例
        if len(top_peaks) >= 2:
            fundamental = top_peaks[0][0]
            harmonics_ratio = []
            for freq, amp in top_peaks[1:6]:
                harmonic_num = round(freq / fundamental)
                if harmonic_num > 0 and harmonic_num <= 10:
                    ratio = amp / top_peaks[0][1]
                    harmonics_ratio.append((harmonic_num, ratio))

            print(f"\n   泛音比例 (相对于基频):")
            for h_num, ratio in harmonics_ratio[:5]:
                print(f"   第{h_num}泛音: {ratio*100:.1f}%")

        return {
            'fundamental_range': [float(np.min(valid_f0)), float(np.max(valid_f0))],
            'fundamental_mean': float(np.mean(valid_f0)),
            'top_peaks': [{'freq': float(f), 'amp': float(a)} for f, a in top_peaks],
            'harmonic_ratios': harmonics_ratio if len(top_peaks) >= 2 else []
        }

    def analyze_transients(self) -> dict:
        """分析瞬态特征 - 检测起音的明亮度"""
        print("\n⚡ 瞬态分析...")

        # 检测起音点
        onset_frames = librosa.onset.onset_detect(
            y=self.y, sr=self.sr,
            hop_length=512,
            pre_max=20, post_max=20,
            pre_avg=100, post_avg=100,
            delta=0.05, wait=10
        )

        onset_times = librosa.frames_to_time(onset_frames, sr=self.sr)
        print(f"   检测到 {len(onset_frames)} 个起音")

        if len(onset_frames) == 0:
            return {}

        # 分析每个起音的频谱特征
        transient_features = []
        hop_length = 512

        for onset_frame in onset_frames[:50]:  # 分析前50个
            # 取起音前后的样本
            start_frame = max(0, onset_frame - 5)
            end_frame = min(onset_frame + 10, len(self.y) // hop_length)

            if end_frame <= start_frame:
                continue

            start_sample = start_frame * hop_length
            end_sample = end_frame * hop_length
            end_sample = min(end_sample, len(self.y))

            if end_sample <= start_sample:
                continue

            transient = self.y[start_sample:end_sample]

            if len(transient) < 512:
                continue

            # 计算瞬态的频谱质心
            spec_cent = librosa.feature.spectral_centroid(y=transient, sr=self.sr)[0]
            spec_band = librosa.feature.spectral_bandwidth(y=transient, sr=self.sr)[0]

            transient_features.append({
                'spectral_centroid': float(np.mean(spec_cent)),
                'spectral_bandwidth': float(np.mean(spec_band))
            })

        if transient_features:
            avg_centroid = np.mean([t['spectral_centroid'] for t in transient_features])
            avg_bandwidth = np.mean([t['spectral_bandwidth'] for t in transient_features])

            print(f"   瞬态频谱质心: {avg_centroid:.1f} Hz")
            print(f"   瞬态频谱带宽: {avg_bandwidth:.1f} Hz")

            if avg_centroid < 1500:
                print(f"   ⚠️ 瞬态偏暗 (质心 < 1500Hz)")
            else:
                print(f"   ✓ 瞬态明亮")

        return {
            'onset_count': int(len(onset_frames)),
            'avg_spectral_centroid': avg_centroid if transient_features else 0,
            'transient_features': transient_features[:20]
        }

    def analyze_brightness_evolution(self) -> dict:
        """分析亮度随时间的变化"""
        print("\n📈 亮度演变分析...")

        # 计算短时频谱质心
        frame_length = 2048
        hop_length = 512

        spectral_centroids = librosa.feature.spectral_centroid(
            y=self.y, sr=self.sr,
            n_fft=frame_length,
            hop_length=hop_length
        )[0]

        times = librosa.frames_to_time(range(len(spectral_centroids)), sr=self.sr, hop_length=hop_length)

        # 分段统计
        segment_duration = 10  # 每10秒一段
        num_segments = int(self.duration / segment_duration)

        segment_brightness = []
        for i in range(num_segments):
            start_time = i * segment_duration
            end_time = (i + 1) * segment_duration

            start_frame = int(start_time * self.sr / hop_length)
            end_frame = int(end_time * self.sr / hop_length)
            end_frame = min(end_frame, len(spectral_centroids))

            if end_frame > start_frame:
                avg_brightness = np.mean(spectral_centroids[start_frame:end_frame])
                segment_brightness.append({
                    'time': f"{start_time}-{end_time}s",
                    'brightness': float(avg_brightness)
                })

        print(f"   分段亮度 (频谱质心):")
        for seg in segment_brightness[:10]:
            brightness = seg['brightness']
            bar = '█' * int(brightness / 100)
            print(f"   {seg['time']:12s}: {brightness:6.1f} Hz {bar}")

        # 统计
        overall_brightness = np.mean(spectral_centroids)
        brightness_variance = np.var(spectral_centroids)

        print(f"\n   整体亮度: {overall_brightness:.1f} Hz")
        print(f"   亮度变化: {brightness_variance:.1f}")

        if overall_brightness < 1000:
            print(f"   ⚠️ 整体偏暗")
        elif overall_brightness > 2000:
            print(f"   ✓ 整体明亮")
        else:
            print(f"   ~ 中等亮度")

        return {
            'overall_brightness': float(overall_brightness),
            'brightness_variance': float(brightness_variance),
            'segment_brightness': segment_brightness
        }

    def analyze_presence_brilliance(self) -> dict:
        """分析临场感和明亮度 (2-8kHz)"""
        print("\n✨ 临场感 & 明亮度分析 (2-8kHz)...")

        # 分析 2kHz-4kHz (临场感)
        # 分析 4kHz-8kHz (明亮度)

        freqs = librosa.fft_frequencies(sr=self.sr)
        D = np.abs(librosa.stft(self.y))
        mean_spec = np.mean(D, axis=1)

        presence_mask = (freqs >= 2000) & (freqs < 4000)
        brilliance_mask = (freqs >= 4000) & (freqs < 8000)

        presence_energy = np.sum(mean_spec[presence_mask])
        brilliance_energy = np.sum(mean_spec[brilliance_mask])
        total_energy = np.sum(mean_spec)

        presence_pct = presence_energy / total_energy * 100 if total_energy > 0 else 0
        brilliance_pct = brilliance_energy / total_energy * 100 if total_energy > 0 else 0

        print(f"   临场感 (2-4kHz): {presence_pct:.2f}%")
        print(f"   明亮度 (4-8kHz): {brilliance_pct:.2f}%")

        # 检测是否有高频内容
        if presence_pct < 5:
            print(f"   ⚠️ 缺乏临场感")
        if brilliance_pct < 2:
            print(f"   ⚠️ 缺乏明亮度")

        # 检测是否有"铃声"成分 (高-Q共振)
        high_freq = mean_spec[freqs > 2000]
        high_freq_freqs = freqs[freqs > 2000]

        if len(high_freq) > 0:
            peaks, _ = signal.find_peaks(high_freq, height=np.max(high_freq)*0.3, distance=20)
            if len(peaks) > 0:
                print(f"\n   高频共振峰 (可能的人工泛音/效果):")
                for i, peak in enumerate(peaks[:5]):
                    freq = high_freq_freqs[peak]
                    amp = high_freq[peak]
                    print(f"   {i+1}. {freq:.1f} Hz (幅度: {amp:.3e})")

        return {
            'presence_percentage': float(presence_pct),
            'brilliance_percentage': float(brilliance_pct),
            'high_freq_peaks': [{'freq': float(high_freq_freqs[p]), 'amp': float(high_freq[p])}
                               for p in peaks[:5]] if len(high_freq) > 0 and len(peaks) > 0 else []
        }

    def generate_detailed_report(self, all_results: dict):
        """生成详细报告和优化建议"""
        print("\n" + "="*70)
        print("🎯 针对'低沉'问题的优化建议")
        print("="*70)

        freq_balance = all_results.get('frequency_balance', {})
        summary = freq_balance.get('summary', {})

        brightness = all_results.get('brightness_evolution', {})
        presence = all_results.get('presence_brilliance', {})

        print("\n【问题诊断】")

        issues = []
        recommendations = []

        # 检查低频
        bass_total = summary.get('bass_total', 0)
        if bass_total > 50:
            issues.append(f"低频占比过高 ({bass_total:.1f}%)")
            recommendations.append("减少低频能量，降低 bass 音量")

        # 检查高频
        treble_total = summary.get('treble_total', 0)
        if treble_total < 10:
            issues.append(f"高频不足 ({treble_total:.1f}%)")
            recommendations.append("增加 2kHz 以上泛音，使用更明亮的波形")

        # 检查亮度
        overall_brightness = brightness.get('overall_brightness', 0)
        if overall_brightness < 1000:
            issues.append(f"整体频谱质心偏低 ({overall_brightness:.1f}Hz)")
            recommendations.append("提升频谱质心到 1500-2000Hz，添加高频谐波")

        # 检查临场感
        presence_pct = presence.get('presence_percentage', 0)
        if presence_pct < 5:
            issues.append(f"缺乏临场感 (2-4kHz 仅 {presence_pct:.1f}%)")
            recommendations.append("在 2-4kHz 添加共振峰，模拟明亮乐器的质感")

        if not issues:
            print("✓ 未发现明显的'低沉'问题")
        else:
            for i, issue in enumerate(issues, 1):
                print(f"{i}. {issue}")

        print("\n【优化建议】")
        for i, rec in enumerate(recommendations, 1):
            print(f"{i}. {rec}")

        # 具体的合成器参数建议
        print("\n【合成器参数调整】")

        print("""
1. 波形选择:
   - 当前: 可能正弦波/三角波比例过高
   - 建议: 增加锯齿波成分，特别是高频锯齿
   - 混合比例: 正弦 40% + 锯齿 50% + 方波 10%

2. 谐波结构:
   - 当前: 可能泛音衰减过快
   - 建议: 增强第3、5、7泛音
   - 添加 2kHz-4kHz 的人工泛音

3. 包络调整:
   - 缩短 Attack 到 0.03-0.05s (更清晰的起音)
   - 添加 Pluck 感 (快速 Attack + Decay)

4. 滤波器:
   - 提升 1kHz-4kHz ( presence 区域)
   - 轻微衰减 60-120Hz (深低频)

5. 音高范围:
   - 当前可能偏低
   - 建议整体音高 +3 到 +5 半音
   - 或者限制最低音在 C3 (48 MIDI) 以上
""")

        # 保存报告
        report_path = self.output_dir / 'timbre_analysis_v2.json'
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)

        print(f"\n💾 详细报告保存到: {report_path}")

    def visualize_frequency(self):
        """可视化频率分布"""
        print("\n📊 生成频率分析图表...")

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 1. 频谱图
        ax1 = axes[0, 0]
        D = librosa.amplitude_to_db(np.abs(librosa.stft(self.y)), ref=np.max)
        img = librosa.display.specshow(D, sr=self.sr, x_axis='time', y_axis='log', ax=ax1)
        ax1.set_title('对数频谱图 (Log Spectrogram)')
        ax1.set_ylim([20, 8000])  # 限制显示范围
        plt.colorbar(img, ax=ax1, format='%+2.0f dB')

        # 2. 平均频谱
        ax2 = axes[0, 1]
        freqs = librosa.fft_frequencies(sr=self.sr)
        mean_spec = np.mean(np.abs(librosa.stft(self.y)), axis=1)

        # 限制显示到 8kHz
        mask = freqs <= 8000
        ax2.semilogx(freqs[mask], 20 * np.log10(mean_spec[mask] + 1e-10))
        ax2.set_xlabel('频率 (Hz)')
        ax2.set_ylabel('幅度 (dB)')
        ax2.set_title('平均频谱')
        ax2.grid(True, alpha=0.3)

        # 标记频段
        for name, low, high in [('Bass', 60, 250), ('Mid', 500, 2000), ('Treble', 2000, 8000)]:
            ax2.axvspan(low, high, alpha=0.1)
            ax2.text(np.sqrt(low * high), ax2.get_ylim()[0] + 5, name, ha='center', fontsize=8)

        # 3. 频谱质心随时间变化
        ax3 = axes[1, 0]
        spectral_centroids = librosa.feature.spectral_centroid(y=self.y, sr=self.sr)[0]
        times = librosa.frames_to_time(range(len(spectral_centroids)), sr=self.sr)
        ax3.plot(times, spectral_centroids, alpha=0.7, color='orange')
        ax3.axhline(y=1000, color='r', linestyle='--', label='1000Hz 参考线')
        ax3.axhline(y=2000, color='g', linestyle='--', label='2000Hz 参考线')
        ax3.set_xlabel('时间 (s)')
        ax3.set_ylabel('频谱质心 (Hz)')
        ax3.set_title('亮度随时间变化')
        ax3.legend()
        ax3.set_ylim([0, 4000])

        # 4. 频段能量分布条形图
        ax4 = axes[1, 1]

        bands_data = [
            ('Sub', 20, 60), ('Deep', 60, 120), ('Bass', 120, 250),
            ('Low-Mid', 250, 500), ('Mid', 500, 1000), ('High-Mid', 1000, 2000),
            ('Presence', 2000, 4000), ('Brilliance', 4000, 8000)
        ]

        freqs = librosa.fft_frequencies(sr=self.sr)
        D = np.abs(librosa.stft(self.y))
        mean_spec = np.mean(D, axis=1)
        total_energy = np.sum(mean_spec)

        percentages = []
        labels = []
        for name, low, high in bands_data:
            mask = (freqs >= low) & (freqs < high)
            energy = np.sum(mean_spec[mask])
            pct = energy / total_energy * 100
            percentages.append(pct)
            labels.append(name)

        colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(labels)))
        bars = ax4.barh(labels, percentages, color=colors)
        ax4.set_xlabel('能量占比 (%)')
        ax4.set_title('频段能量分布')

        # 添加数值标签
        for bar, pct in zip(bars, percentages):
            ax4.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                    f'{pct:.1f}%', va='center', fontsize=8)

        plt.tight_layout()
        plt.savefig(self.output_dir / 'frequency_analysis_v2.png', dpi=150, bbox_inches='tight')
        print(f"   保存到: {self.output_dir / 'frequency_analysis_v2.png'}")
        plt.close()

    def analyze(self) -> dict:
        """执行完整分析"""
        print("="*70)
        print("BTC 视频音色深度分析 v2")
        print("针对'低沉'问题的专项分析")
        print("="*70)

        results = {
            'frequency_balance': self.analyze_frequency_balance(),
            'harmonic_content': self.analyze_harmonic_content(),
            'transients': self.analyze_transients(),
            'brightness_evolution': self.analyze_brightness_evolution(),
            'presence_brilliance': self.analyze_presence_brilliance()
        }

        self.visualize_frequency()
        self.generate_detailed_report(results)

        print("\n✅ 分析完成！")
        return results


def main():
    audio_path = Path(__file__).parent.parent / "images" / "videoplayback.mp4"

    if not audio_path.exists():
        # 尝试使用已提取的音频
        audio_path = Path(__file__).parent.parent / "tests" / "analysis_output" / "btc_audio.wav"

    if not audio_path.exists():
        print(f"❌ 未找到音频文件")
        return

    analyzer = TimbreAnalyzer(str(audio_path))
    results = analyzer.analyze()

    # 打印关键摘要
    print("\n" + "="*70)
    print("📋 关键发现摘要")
    print("="*70)

    summary = results.get('frequency_balance', {}).get('summary', {})
    brightness = results.get('brightness_evolution', {})
    presence = results.get('presence_brilliance', {})

    print(f"低频占比: {summary.get('bass_total', 0):.1f}%")
    print(f"中频占比: {summary.get('mid_total', 0):.1f}%")
    print(f"高频占比: {summary.get('treble_total', 0):.1f}%")
    print(f"整体亮度: {brightness.get('overall_brightness', 0):.0f} Hz")
    print(f"临场感 (2-4kHz): {presence.get('presence_percentage', 0):.2f}%")


if __name__ == "__main__":
    main()
