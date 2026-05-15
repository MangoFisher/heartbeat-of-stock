"""
BTC 视频音频特征分析器
从视频中提取音频并进行深度分析
用于指导合成器优化
"""

import numpy as np
import librosa
import librosa.display
import soundfile as sf
import matplotlib.pyplot as plt
import subprocess
import os
import json
from pathlib import Path


class BTCAudioAnalyzer:
    """BTC 视频音频特征分析器"""

    def __init__(self, video_path: str, output_dir: str = "tests/analysis_output"):
        self.video_path = video_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.audio_path = None
        self.y = None
        self.sr = None

    def extract_audio(self) -> str:
        """从视频中提取音频"""
        print(f"🎬 从视频提取音频: {self.video_path}")
        self.audio_path = self.output_dir / "btc_audio.wav"

        # 使用 ffmpeg 提取音频
        cmd = [
            'ffmpeg', '-i', str(self.video_path),
            '-vn', '-acodec', 'pcm_s16le',
            '-ar', '44100', '-ac', '1',
            '-y', str(self.audio_path)
        ]

        try:
            subprocess.run(cmd, capture_output=True, text=True, check=True)
            print(f"✅ 音频提取成功: {self.audio_path}")
            return str(self.audio_path)
        except subprocess.CalledProcessError as e:
            print(f"❌ 音频提取失败: {e}")
            raise

    def load_audio(self):
        """加载音频文件"""
        if self.audio_path is None:
            self.extract_audio()

        print(f"📂 加载音频: {self.audio_path}")
        self.y, self.sr = librosa.load(str(self.audio_path), sr=44100, mono=True)
        print(f"   采样率: {self.sr} Hz")
        print(f"   时长: {len(self.y)/self.sr:.2f} 秒")
        print(f"   样本数: {len(self.y)}")

    def analyze_tempo(self) -> dict:
        """分析节奏特征"""
        print("\n🥁 分析节奏特征...")

        # 提取节拍
        tempo, beat_frames = librosa.beat.beat_track(y=self.y, sr=self.sr)
        beat_times = librosa.frames_to_time(beat_frames, sr=self.sr)

        # 计算 BPM
        bpm = tempo if isinstance(tempo, (int, float)) else tempo[0]

        # 节拍间隔
        if len(beat_times) > 1:
            beat_intervals = np.diff(beat_times)
            avg_interval = np.mean(beat_intervals)
            interval_variance = np.var(beat_intervals)
        else:
            avg_interval = 0
            interval_variance = 0

        print(f"   BPM: {bpm:.1f}")
        print(f"   平均节拍间隔: {avg_interval:.3f} 秒")
        print(f"   节拍数量: {len(beat_frames)}")
        print(f"   节拍间隔方差: {interval_variance:.6f}")

        return {
            'bpm': float(bpm),
            'avg_beat_interval': float(avg_interval),
            'beat_count': int(len(beat_frames)),
            'interval_variance': float(interval_variance),
            'beat_times': beat_times.tolist()[:50]  # 只保存前50个
        }

    def analyze_pitch(self) -> dict:
        """分析音高特征"""
        print("\n🎵 分析音高特征...")

        # 使用 YIN 算法提取音高
        f0, voiced_flag, voiced_probs = librosa.pyin(
            self.y, fmin=librosa.note_to_hz('C2'),
            fmax=librosa.note_to_hz('C7')
        )

        # 过滤有效的音高
        valid_f0 = f0[~np.isnan(f0)]

        if len(valid_f0) > 0:
            # 转换为 MIDI 音高
            midi_pitches = librosa.hz_to_midi(valid_f0)

            print(f"   音高范围: {np.min(valid_f0):.1f} Hz - {np.max(valid_f0):.1f} Hz")
            print(f"   MIDI 范围: {np.min(midi_pitches):.1f} - {np.max(midi_pitches):.1f}")
            print(f"   平均音高: {np.mean(valid_f0):.1f} Hz")
            print(f"   音高标准差: {np.std(valid_f0):.1f} Hz")

            # 分析音高变化
            if len(midi_pitches) > 1:
                pitch_diff = np.diff(midi_pitches)
                avg_pitch_change = np.mean(np.abs(pitch_diff))
                max_pitch_jump = np.max(np.abs(pitch_diff))
                print(f"   平均音高变化: {avg_pitch_change:.2f} 半音")
                print(f"   最大音高跳跃: {max_pitch_jump:.2f} 半音")

            return {
                'f0_range': [float(np.min(valid_f0)), float(np.max(valid_f0))],
                'midi_range': [float(np.min(midi_pitches)), float(np.max(midi_pitches))],
                'avg_f0': float(np.mean(valid_f0)),
                'std_f0': float(np.std(valid_f0)),
                'f0_values': valid_f0[::100].tolist()[:100]  # 采样保存
            }
        else:
            print("   未检测到有效音高")
            return {}

    def analyze_timbre(self) -> dict:
        """分析音色特征"""
        print("\n🎨 分析音色特征...")

        # 提取频谱特征
        spectral_centroids = librosa.feature.spectral_centroid(y=self.y, sr=self.sr)[0]
        spectral_rolloff = librosa.feature.spectral_rolloff(y=self.y, sr=self.sr)[0]
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=self.y, sr=self.sr)[0]
        zero_crossing_rate = librosa.feature.zero_crossing_rate(self.y)[0]

        # MFCC (音色特征)
        mfccs = librosa.feature.mfcc(y=self.y, sr=self.sr, n_mfcc=13)

        print(f"   频谱质心: {np.mean(spectral_centroids):.1f} Hz")
        print(f"   频谱滚降: {np.mean(spectral_rolloff):.1f} Hz")
        print(f"   频谱带宽: {np.mean(spectral_bandwidth):.1f} Hz")
        print(f"   过零率: {np.mean(zero_crossing_rate):.4f}")
        print(f"   MFCC (前5个): {np.mean(mfccs[:5], axis=1).tolist()}")

        return {
            'spectral_centroid_mean': float(np.mean(spectral_centroids)),
            'spectral_centroid_std': float(np.std(spectral_centroids)),
            'spectral_rolloff_mean': float(np.mean(spectral_rolloff)),
            'spectral_bandwidth_mean': float(np.mean(spectral_bandwidth)),
            'zero_crossing_rate_mean': float(np.mean(zero_crossing_rate)),
            'mfcc_means': np.mean(mfccs, axis=1).tolist()
        }

    def analyze_harmonics(self) -> dict:
        """分析谐波特征"""
        print("\n🎹 分析谐波特征...")

        # 使用短时傅里叶变换
        D = np.abs(librosa.stft(self.y))

        # 找到主要的频率峰值
        freqs = librosa.fft_frequencies(sr=self.sr)

        # 分析频谱
        mean_spectrum = np.mean(D, axis=1)

        # 找到前10个峰值
        peak_indices = np.argsort(mean_spectrum)[-10:][::-1]
        peak_freqs = freqs[peak_indices]
        peak_amplitudes = mean_spectrum[peak_indices]

        print(f"   主要频率峰值:")
        for i, (freq, amp) in enumerate(zip(peak_freqs[:5], peak_amplitudes[:5])):
            print(f"     {i+1}. {freq:.1f} Hz ({librosa.hz_to_note(freq, cents=True) if freq > 20 else 'N/A'}) - 幅度: {amp:.2f}")

        return {
            'peak_frequencies': peak_freqs.tolist(),
            'peak_amplitudes': peak_amplitudes.tolist(),
            'mean_spectrum': mean_spectrum[::10].tolist()[:100]  # 采样
        }

    def analyze_dynamics(self) -> dict:
        """分析动态特征"""
        print("\n📊 分析动态特征...")

        # 计算 RMS 能量
        rms = librosa.feature.rms(y=self.y)[0]

        # 计算响度变化
        db = librosa.amplitude_to_db(rms, ref=np.max)

        print(f"   RMS 平均: {np.mean(rms):.4f}")
        print(f"   RMS 范围: {np.min(rms):.4f} - {np.max(rms):.4f}")
        print(f"   dB 范围: {np.min(db):.1f} - {np.max(db):.1f}")
        print(f"   动态范围: {np.max(db) - np.min(db):.1f} dB")

        return {
            'rms_mean': float(np.mean(rms)),
            'rms_range': [float(np.min(rms)), float(np.max(rms))],
            'db_range': [float(np.min(db)), float(np.max(db))],
            'dynamic_range_db': float(np.max(db) - np.min(db))
        }

    def generate_visualizations(self):
        """生成可视化图表"""
        print("\n📈 生成可视化图表...")

        fig, axes = plt.subplots(3, 2, figsize=(14, 10))

        # 1. 波形图
        ax1 = axes[0, 0]
        librosa.display.waveshow(self.y, sr=self.sr, ax=ax1)
        ax1.set_title('波形图 (Waveform)')
        ax1.set_xlabel('时间 (秒)')

        # 2. 频谱图
        ax2 = axes[0, 1]
        D = librosa.amplitude_to_db(np.abs(librosa.stft(self.y)), ref=np.max)
        img = librosa.display.specshow(D, sr=self.sr, x_axis='time', y_axis='log', ax=ax2)
        ax2.set_title('频谱图 (Spectrogram)')
        fig.colorbar(img, ax=ax2, format='%+2.0f dB')

        # 3. 色度图 (和弦分析)
        ax3 = axes[1, 0]
        chroma = librosa.feature.chroma_stft(y=self.y, sr=self.sr)
        img = librosa.display.specshow(chroma, y_axis='chroma', x_axis='time', ax=ax3)
        ax3.set_title('色度图 (Chroma) - 和弦分析')
        fig.colorbar(img, ax=ax3)

        # 4. MFCC
        ax4 = axes[1, 1]
        mfccs = librosa.feature.mfcc(y=self.y, sr=self.sr, n_mfcc=13)
        img = librosa.display.specshow(mfccs, x_axis='time', ax=ax4)
        ax4.set_title('MFCC (音色特征)')
        fig.colorbar(img, ax=ax4)

        # 5. 节拍检测
        ax5 = axes[2, 0]
        tempo, beat_frames = librosa.beat.beat_track(y=self.y, sr=self.sr)
        beat_times = librosa.frames_to_time(beat_frames, sr=self.sr)

        # 显示波形和节拍点
        times = np.arange(len(self.y)) / self.sr
        ax5.plot(times[:len(self.y)//10], self.y[:len(self.y)//10], alpha=0.5, label='波形')
        for beat_time in beat_times:
            if beat_time < times[len(self.y)//10]:
                ax5.axvline(beat_time, color='r', linestyle='--', alpha=0.5)
        bpm_val = tempo[0] if isinstance(tempo, np.ndarray) else tempo
        ax5.set_title(f'节拍检测 (BPM: {bpm_val:.1f})')
        ax5.set_xlabel('时间 (秒)')
        ax5.legend()

        # 6. 频谱质心
        ax6 = axes[2, 1]
        spectral_centroids = librosa.feature.spectral_centroid(y=self.y, sr=self.sr)[0]
        times = librosa.frames_to_time(range(len(spectral_centroids)), sr=self.sr)
        ax6.semilogy(times, spectral_centroids, label='频谱质心')
        ax6.set_ylabel('Hz')
        ax6.set_xlabel('时间 (秒)')
        ax6.set_title('频谱质心 (亮度指标)')

        plt.tight_layout()
        plt.savefig(self.output_dir / 'analysis_overview.png', dpi=150, bbox_inches='tight')
        print(f"   图表保存到: {self.output_dir / 'analysis_overview.png'}")
        plt.close()

    def generate_report(self, all_results: dict):
        """生成分析报告"""
        print("\n📝 生成分析报告...")

        report_path = self.output_dir / 'analysis_report.json'
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)

        print(f"   报告保存到: {report_path}")

        # 打印关键建议
        print("\n" + "="*60)
        print("💡 合成器优化建议")
        print("="*60)

        tempo = all_results.get('tempo', {})
        pitch = all_results.get('pitch', {})
        timbre = all_results.get('timbre', {})
        harmonics = all_results.get('harmonics', {})
        dynamics = all_results.get('dynamics', {})

        if tempo:
            print(f"\n1. 节奏参数:")
            print(f"   - BPM: {tempo.get('bpm', 'N/A'):.1f}")
            print(f"   - 建议每拍时长: {60/tempo.get('bpm', 120):.3f} 秒")

        if pitch:
            print(f"\n2. 音高参数:")
            midi_range = pitch.get('midi_range', [0, 0])
            print(f"   - 音域: {midi_range[0]:.1f} - {midi_range[1]:.1f} MIDI")
            print(f"   - 频率范围: {pitch.get('f0_range', [0, 0])[0]:.1f} - {pitch.get('f0_range', [0, 0])[1]:.1f} Hz")

        if timbre:
            print(f"\n3. 音色参数:")
            print(f"   - 频谱质心: {timbre.get('spectral_centroid_mean', 0):.1f} Hz (亮度指标)")
            print(f"   - 过零率: {timbre.get('zero_crossing_rate_mean', 0):.4f}")

        if dynamics:
            print(f"\n4. 动态参数:")
            print(f"   - 动态范围: {dynamics.get('dynamic_range_db', 0):.1f} dB")

        print("\n" + "="*60)

    def analyze(self) -> dict:
        """执行完整分析"""
        print("="*60)
        print("BTC 视频音频分析器")
        print("="*60)

        self.load_audio()

        results = {
            'tempo': self.analyze_tempo(),
            'pitch': self.analyze_pitch(),
            'timbre': self.analyze_timbre(),
            'harmonics': self.analyze_harmonics(),
            'dynamics': self.analyze_dynamics()
        }

        self.generate_visualizations()
        self.generate_report(results)

        print("\n✅ 分析完成！")
        return results


def main():
    # 视频文件路径
    video_path = Path(__file__).parent.parent / "images" / "videoplayback.mp4"

    if not video_path.exists():
        print(f"❌ 视频文件不存在: {video_path}")
        return

    # 创建分析器
    analyzer = BTCAudioAnalyzer(str(video_path))

    # 执行分析
    results = analyzer.analyze()

    print("\n🔍 分析结果摘要:")
    print(json.dumps({
        'bpm': results['tempo']['bpm'],
        'pitch_range_hz': results['pitch']['f0_range'],
        'spectral_centroid': results['timbre']['spectral_centroid_mean'],
        'dynamic_range': results['dynamics']['dynamic_range_db']
    }, indent=2))


if __name__ == "__main__":
    main()
