"""
BTC 视频音频深度综合分析器
使用多种分析技术提取音乐特征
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
from scipy import signal
from scipy.ndimage import gaussian_filter1d
import warnings
warnings.filterwarnings('ignore')


class ComprehensiveBTCAnalyzer:
    """BTC 视频音频深度分析器"""

    def __init__(self, video_path: str, output_dir: str = "tests/analysis_output"):
        self.video_path = video_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.audio_path = None
        self.y = None
        self.sr = None
        self.harmonic = None
        self.percussive = None

    def extract_audio(self) -> str:
        """从视频中提取音频"""
        print(f"🎬 提取音频: {self.video_path}")
        self.audio_path = self.output_dir / "btc_audio.wav"

        cmd = [
            'ffmpeg', '-i', str(self.video_path),
            '-vn', '-acodec', 'pcm_s16le',
            '-ar', '44100', '-ac', '1',
            '-y', str(self.audio_path)
        ]

        try:
            subprocess.run(cmd, capture_output=True, text=True, check=True)
            print(f"✅ 提取成功")
            return str(self.audio_path)
        except subprocess.CalledProcessError as e:
            print(f"❌ 失败: {e}")
            raise

    def load_audio(self):
        """加载音频并分离谐波/打击乐成分"""
        if self.audio_path is None:
            self.extract_audio()

        print(f"📂 加载音频...")
        self.y, self.sr = librosa.load(str(self.audio_path), sr=44100, mono=True)

        # 分离谐波和打击乐成分
        self.harmonic, self.percussive = librosa.effects.hpss(self.y)

        print(f"   采样率: {self.sr} Hz")
        print(f"   时长: {len(self.y)/self.sr:.2f} 秒")
        print(f"   总样本: {len(self.y)}")

    def analyze_rhythm_deep(self) -> dict:
        """深度节奏分析"""
        print("\n🥁 深度节奏分析...")

        # 1. 基本 BPM 检测（多种方法）
        # 方法1: librosa 默认
        tempo1, beat_frames1 = librosa.beat.beat_track(y=self.y, sr=self.sr)

        # 方法2: 只使用打击乐成分
        tempo2, beat_frames2 = librosa.beat.beat_track(y=self.percussive, sr=self.sr)

        # 方法3: 使用不同的起始点检测参数
        onset_env = librosa.onset.onset_strength(y=self.y, sr=self.sr)
        tempo3 = librosa.beat.tempo(onset_envelope=onset_env, sr=self.sr)[0]

        bpm_values = [float(t) if isinstance(t, (int, float)) else float(t[0])
                      for t in [tempo1, tempo2, tempo3]]
        avg_bpm = np.mean(bpm_values)

        print(f"   BPM (多种检测): {bpm_values}")
        print(f"   平均 BPM: {avg_bpm:.2f}")

        # 2. 节拍间隔分析（检测 swing/groove）
        beat_times = librosa.frames_to_time(beat_frames1, sr=self.sr)
        if len(beat_times) > 1:
            intervals = np.diff(beat_times)
            avg_interval = np.mean(intervals)

            # 检测 swing（奇偶拍间隔差异）
            if len(intervals) >= 4:
                even_intervals = intervals[::2]  # 第 1, 3, 5... 拍间隔
                odd_intervals = intervals[1::2]  # 第 2, 4, 6... 拍间隔

                swing_ratio = np.mean(odd_intervals) / np.mean(even_intervals) if np.mean(even_intervals) > 0 else 1.0
                print(f"   Swing 比例: {swing_ratio:.3f}")
                print(f"     (1.0 = 平直, >1.0 = 摇摆感)")
            else:
                swing_ratio = 1.0

            # 节拍稳定性
            interval_std = np.std(intervals)
            stability = 1.0 - min(interval_std / avg_interval, 1.0)
            print(f"   节拍稳定性: {stability:.3f}")
            print(f"   平均间隔: {avg_interval:.3f}s")
            print(f"   间隔方差: {interval_std:.6f}")
        else:
            swing_ratio = 1.0
            stability = 0.0
            intervals = []

        # 3. 起音检测 (Onset Detection)
        onset_frames = librosa.onset.onset_detect(y=self.y, sr=self.sr)
        onset_times = librosa.frames_to_time(onset_frames, sr=self.sr)

        # 分析起音密度
        onset_density = len(onset_times) / (len(self.y) / self.sr) * 60  # 每分钟起音数
        print(f"   起音数量: {len(onset_frames)}")
        print(f"   起音密度: {onset_density:.1f} 起音/分钟")

        # 4. 节奏复杂度分析（使用 onset 强度的熵）
        onset_strength = librosa.onset.onset_strength(y=self.y, sr=self.sr)
        # 归一化后计算熵
        onset_hist, _ = np.histogram(onset_strength, bins=20, density=True)
        onset_hist = onset_hist[onset_hist > 0]
        entropy = -np.sum(onset_hist * np.log2(onset_hist))
        print(f"   节奏复杂度 (熵): {entropy:.3f}")

        return {
            'bpm_methods': bpm_values,
            'bpm': float(avg_bpm),
            'beat_intervals': intervals[:100].tolist() if len(intervals) > 0 else [],
            'avg_interval': float(avg_interval) if len(intervals) > 0 else 0,
            'swing_ratio': float(swing_ratio),
            'stability': float(stability),
            'onset_count': int(len(onset_frames)),
            'onset_density': float(onset_density),
            'rhythm_complexity': float(entropy)
        }

    def analyze_melody_structure(self) -> dict:
        """旋律结构分析"""
        print("\n🎵 旋律结构分析...")

        # 使用谐波成分分析音高
        f0, voiced_flag, voiced_probs = librosa.pyin(
            self.harmonic,
            fmin=librosa.note_to_hz('C2'),
            fmax=librosa.note_to_hz('C7')
        )

        # 过滤有效音高
        valid_f0 = f0[~np.isnan(f0)]
        valid_voiced = voiced_flag[~np.isnan(f0)]

        if len(valid_f0) == 0:
            return {}

        # 转换为 MIDI
        midi_pitches = librosa.hz_to_midi(valid_f0)

        # 音域分析
        pitch_min = np.min(valid_f0)
        pitch_max = np.max(valid_f0)
        midi_min = np.min(midi_pitches)
        midi_max = np.max(midi_pitches)
        pitch_range = midi_max - midi_min

        print(f"   音高范围: {pitch_min:.1f} - {pitch_max:.1f} Hz")
        print(f"   MIDI 范围: {midi_min:.1f} - {midi_max:.1f} ({pitch_range:.1f} 半音)")
        print(f"   平均音高: {np.mean(valid_f0):.1f} Hz")
        print(f"   音高标准差: {np.std(valid_f0):.1f} Hz")

        # 音符检测（使用 MIDI 量化）
        midi_quantized = np.round(midi_pitches)
        unique_notes, counts = np.unique(midi_quantized, return_counts=True)

        # 最常使用的音符
        top_notes = sorted(zip(unique_notes, counts), key=lambda x: x[1], reverse=True)[:10]
        print(f"\n   最常使用的音符:")
        for note, count in top_notes:
            note_name = librosa.midi_to_note(int(note), cents=True)
            print(f"     {note_name}: {count} 帧 ({count/len(midi_quantized)*100:.1f}%)")

        # 音高变化分析
        if len(midi_pitches) > 1:
            pitch_changes = np.diff(midi_pitches)
            avg_change = np.mean(np.abs(pitch_changes))
            max_change = np.max(np.abs(pitch_changes))
            print(f"\n   平均音高变化: {avg_change:.2f} 半音")
            print(f"   最大跳跃: {max_change:.2f} 半音")

        # 检测音符持续时间（简单算法）
        note_durations = self._detect_note_durations(midi_quantized)
        if note_durations:
            print(f"   检测到的音符数量: {len(note_durations)}")
            print(f"   平均音符时长: {np.mean(note_durations):.3f}s")
            print(f"   音符时长范围: {np.min(note_durations):.3f}s - {np.max(note_durations):.3f}s")

        return {
            'pitch_range_hz': [float(pitch_min), float(pitch_max)],
            'midi_range': [float(midi_min), float(midi_max)],
            'pitch_range_semitones': float(pitch_range),
            'avg_pitch': float(np.mean(valid_f0)),
            'std_pitch': float(np.std(valid_f0)),
            'top_notes': [(int(n), int(c)) for n, c in top_notes],
            'note_durations': note_durations[:100] if note_durations else []
        }

    def _detect_note_durations(self, midi_quantized: np.ndarray) -> list:
        """检测音符持续时间"""
        durations = []
        hop_length = 512  # librosa 默认
        frame_duration = hop_length / self.sr

        current_note = None
        current_duration = 0

        for note in midi_quantized:
            if note != current_note:
                if current_note is not None and current_duration > 0:
                    durations.append(current_duration * frame_duration)
                current_note = note
                current_duration = 1
            else:
                current_duration += 1

        # 添加最后一个音符
        if current_note is not None and current_duration > 0:
            durations.append(current_duration * frame_duration)

        # 过滤太短和太长的
        return [d for d in durations if 0.05 < d < 5.0]

    def analyze_timbre_spectral(self) -> dict:
        """音色和频谱特征分析"""
        print("\n🎨 音色频谱分析...")

        # 1. 频谱特征随时间变化
        spectral_centroids = librosa.feature.spectral_centroid(y=self.y, sr=self.sr)[0]
        spectral_rolloff = librosa.feature.spectral_rolloff(y=self.y, sr=self.sr)[0]
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=self.y, sr=self.sr)[0]
        spectral_contrast = librosa.feature.spectral_contrast(y=self.y, sr=self.sr)
        zero_crossing_rate = librosa.feature.zero_crossing_rate(self.y)[0]

        print(f"   频谱质心: {np.mean(spectral_centroids):.1f} ± {np.std(spectral_centroids):.1f} Hz")
        print(f"   频谱滚降: {np.mean(spectral_rolloff):.1f} Hz")
        print(f"   频谱带宽: {np.mean(spectral_bandwidth):.1f} Hz")
        print(f"   过零率: {np.mean(zero_crossing_rate):.4f}")

        # 2. 频谱对比度（音色的"清晰度"）
        print(f"\n   频谱对比度 (各频段):")
        bands = ['低频', '次低频', '中低频', '中频', '中高频', '高频']
        for i, band in enumerate(bands[:spectral_contrast.shape[0]]):
            print(f"     {band}: {np.mean(spectral_contrast[i]):.2f} dB")

        # 3. MFCC 分析（音色指纹）
        mfccs = librosa.feature.mfcc(y=self.y, sr=self.sr, n_mfcc=13)
        mfcc_means = np.mean(mfccs, axis=1)
        mfcc_stds = np.std(mfccs, axis=1)

        print(f"\n   MFCC 特征 (前6个):")
        for i in range(min(6, len(mfcc_means))):
            print(f"     MFCC {i}: {mfcc_means[i]:.2f} ± {mfcc_stds[i]:.2f}")

        # 4. 分析波形包络特征（模拟 ADSR）
        envelope = self._analyze_envelope()
        print(f"\n   包络特征:")
        print(f"     起音时间 (Attack): {envelope['attack_time']:.3f}s")
        print(f"     衰减时间 (Decay): {envelope['decay_time']:.3f}s")
        print(f"     持续比例 (Sustain): {envelope['sustain_ratio']:.3f}")

        # 5. 分析不同频段的能量分布
        freqs = librosa.fft_frequencies(sr=self.sr)
        D = np.abs(librosa.stft(self.y))
        mean_spectrum = np.mean(D, axis=1)

        # 频段划分
        bands_freq = {
            'sub_bass': (20, 60),
            'bass': (60, 250),
            'low_mid': (250, 500),
            'mid': (500, 2000),
            'high_mid': (2000, 4000),
            'high': (4000, 8000),
            'very_high': (8000, 20000)
        }

        print(f"\n   各频段能量分布:")
        band_energies = {}
        for name, (low, high) in bands_freq.items():
            mask = (freqs >= low) & (freqs < high)
            energy = np.sum(mean_spectrum[mask])
            band_energies[name] = float(energy)
            total_energy = np.sum(mean_spectrum)
            percentage = energy / total_energy * 100 if total_energy > 0 else 0
            print(f"     {name} ({low}-{high}Hz): {percentage:.1f}%")

        return {
            'spectral_centroid': {
                'mean': float(np.mean(spectral_centroids)),
                'std': float(np.std(spectral_centroids))
            },
            'spectral_rolloff_mean': float(np.mean(spectral_rolloff)),
            'spectral_bandwidth_mean': float(np.mean(spectral_bandwidth)),
            'spectral_contrast': np.mean(spectral_contrast, axis=1).tolist(),
            'zero_crossing_rate': float(np.mean(zero_crossing_rate)),
            'mfcc_means': mfcc_means.tolist(),
            'mfcc_stds': mfcc_stds.tolist(),
            'envelope': envelope,
            'band_energies': band_energies
        }

    def _analyze_envelope(self) -> dict:
        """分析波形包络（估算 ADSR）"""
        # 使用希尔伯特变换提取包络
        analytic_signal = signal.hilbert(self.y)
        envelope = np.abs(analytic_signal)

        # 平滑包络
        envelope_smooth = gaussian_filter1d(envelope, sigma=100)

        # 归一化
        envelope_norm = envelope_smooth / np.max(envelope_smooth)

        # 估算起音时间 (从 10% 到 90%)
        threshold_low = 0.1
        threshold_high = 0.9

        try:
            attack_start = np.where(envelope_norm > threshold_low)[0][0]
            attack_end = np.where(envelope_norm[attack_start:] > threshold_high)[0][0] + attack_start
            attack_time = (attack_end - attack_start) / self.sr
        except IndexError:
            attack_time = 0.05

        # 估算衰减时间
        peak_idx = np.argmax(envelope_norm)
        sustain_level = np.mean(envelope_norm[int(len(envelope_norm) * 0.7):])  # 后30%的平均

        try:
            decay_end = np.where(envelope_norm[peak_idx:] < sustain_level + 0.1)[0][0] + peak_idx
            decay_time = (decay_end - peak_idx) / self.sr
        except IndexError:
            decay_time = 0.3

        return {
            'attack_time': float(attack_time),
            'decay_time': float(decay_time),
            'sustain_ratio': float(sustain_level)
        }

    def analyze_harmony_chords(self) -> dict:
        """和声与和弦分析"""
        print("\n🎹 和声与和弦分析...")

        # 1. 色度特征 (Chroma)
        chroma = librosa.feature.chroma_cqt(y=self.harmonic, sr=self.sr)
        chroma_mean = np.mean(chroma, axis=1)

        # 12 平均律的音符名称
        notes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

        print(f"   各音符出现强度:")
        note_strengths = [(notes[i], chroma_mean[i]) for i in range(12)]
        note_strengths.sort(key=lambda x: x[1], reverse=True)
        for note, strength in note_strengths[:7]:
            print(f"     {note}: {strength:.3f}")

        # 推测调性（最可能出现的音符）
        most_common = note_strengths[0][0]
        print(f"\n   推测主音: {most_common}")

        # 2. 检测和弦变化
        # 使用色度质心
        chroma_cens = librosa.feature.chroma_cens(y=self.y, sr=self.sr)

        # 3. 分析谐波泛音结构
        # 使用 FFT 找到基频和泛音
        D = np.abs(librosa.stft(self.harmonic))
        freqs = librosa.fft_frequencies(sr=self.sr)
        mean_spectrum = np.mean(D, axis=1)

        # 找到主要峰值
        peaks, properties = signal.find_peaks(mean_spectrum, height=np.max(mean_spectrum)*0.1)
        peak_freqs = freqs[peaks]
        peak_amplitudes = mean_spectrum[peaks]

        # 按幅度排序
        sorted_indices = np.argsort(peak_amplitudes)[::-1]
        top_peaks = [(peak_freqs[i], peak_amplitudes[i]) for i in sorted_indices[:10]]

        print(f"\n   主要频率峰值:")
        for i, (freq, amp) in enumerate(top_peaks[:5]):
            note = librosa.hz_to_note(freq, cents=True) if freq > 20 else 'N/A'
            print(f"     {i+1}. {freq:.1f} Hz ({note}) - amp: {amp:.3f}")

        # 4. 分析音色复杂度（谐波数量）
        harmonic_richness = len([p for p in peak_amplitudes if p > np.max(peak_amplitudes) * 0.3])
        print(f"\n   谐波丰富度: {harmonic_richness} 个主要泛音")

        return {
            'chroma_means': chroma_mean.tolist(),
            'key_suggestion': most_common,
            'top_peaks': [{'freq': float(f), 'amp': float(a)} for f, a in top_peaks],
            'harmonic_richness': int(harmonic_richness)
        }

    def analyze_dynamics_loudness(self) -> dict:
        """动态和响度分析"""
        print("\n📊 动态响度分析...")

        # 1. RMS 能量
        rms = librosa.feature.rms(y=self.y)[0]
        rms_db = librosa.amplitude_to_db(rms, ref=np.max)

        print(f"   RMS 平均: {np.mean(rms):.4f}")
        print(f"   RMS dB 范围: {np.min(rms_db):.1f} - {np.max(rms_db):.1f} dB")
        print(f"   动态范围: {np.max(rms_db) - np.min(rms_db):.1f} dB")

        # 2. 响度变化率
        rms_diff = np.diff(rms_db)
        avg_loudness_change = np.mean(np.abs(rms_diff))
        print(f"   平均响度变化: {avg_loudness_change:.2f} dB/frame")

        # 3. 分段响度分析
        segment_length = int(self.sr * 5)  # 5秒一段
        num_segments = len(self.y) // segment_length

        segment_loudness = []
        for i in range(num_segments):
            segment = self.y[i*segment_length:(i+1)*segment_length]
            seg_rms = np.sqrt(np.mean(segment**2))
            segment_loudness.append(seg_rms)

        if len(segment_loudness) > 1:
            loudness_variance = np.var(segment_loudness)
            print(f"   段落响度方差: {loudness_variance:.6f}")

        # 4. 峰值因子 (Crest factor)
        peak = np.max(np.abs(self.y))
        rms_avg = np.mean(rms)
        crest_factor = peak / rms_avg if rms_avg > 0 else 0
        print(f"   峰值因子: {crest_factor:.2f}")
        print(f"     (高 = 打击感强/清脆, 低 = 平滑/持续)")

        return {
            'rms_mean': float(np.mean(rms)),
            'rms_range_db': [float(np.min(rms_db)), float(np.max(rms_db))],
            'dynamic_range_db': float(np.max(rms_db) - np.min(rms_db)),
            'avg_loudness_change': float(avg_loudness_change),
            'crest_factor': float(crest_factor)
        }

    def generate_advanced_visualizations(self):
        """生成高级可视化图表"""
        print("\n📈 生成高级可视化...")

        fig = plt.figure(figsize=(16, 12))

        # 1. 波形 + 包络
        ax1 = plt.subplot(3, 3, 1)
        times = np.arange(len(self.y)) / self.sr
        ax1.plot(times[::1000], self.y[::1000], alpha=0.5, label='波形')
        # 绘制包络
        analytic = signal.hilbert(self.y)
        envelope = np.abs(analytic)
        envelope_smooth = gaussian_filter1d(envelope, sigma=1000)
        ax1.plot(times[::1000], envelope_smooth[::1000], 'r-', linewidth=1, label='包络')
        ax1.set_title('波形与包络')
        ax1.set_xlabel('时间 (s)')
        ax1.legend()

        # 2. 频谱图 (对数频率)
        ax2 = plt.subplot(3, 3, 2)
        D = librosa.amplitude_to_db(np.abs(librosa.stft(self.y)), ref=np.max)
        librosa.display.specshow(D, sr=self.sr, x_axis='time', y_axis='log', ax=ax2)
        ax2.set_title('对数频谱图')

        # 3. 色度图
        ax3 = plt.subplot(3, 3, 3)
        chroma = librosa.feature.chroma_cqt(y=self.y, sr=self.sr)
        librosa.display.specshow(chroma, y_axis='chroma', x_axis='time', ax=ax3)
        ax3.set_title('色度图 (和弦)')

        # 4. 音高轨迹
        ax4 = plt.subplot(3, 3, 4)
        f0, voiced_flag, _ = librosa.pyin(self.y, fmin=librosa.note_to_hz('C2'),
                                           fmax=librosa.note_to_hz('C7'))
        times_f0 = librosa.times_like(f0)
        ax4.plot(times_f0, f0, '.', markersize=1, alpha=0.5)
        ax4.set_ylim([0, 2000])
        ax4.set_title('音高轨迹')
        ax4.set_xlabel('时间 (s)')
        ax4.set_ylabel('频率 (Hz)')

        # 5. 节拍检测
        ax5 = plt.subplot(3, 3, 5)
        tempo, beat_frames = librosa.beat.beat_track(y=self.y, sr=self.sr)
        beat_times = librosa.frames_to_time(beat_frames, sr=self.sr)
        onset_env = librosa.onset.onset_strength(y=self.y, sr=self.sr)
        times_onset = librosa.times_like(onset_env)

        # 显示 onset 强度
        ax5.plot(times_onset[:len(onset_env)//5], onset_env[:len(onset_env)//5], label='Onset 强度')
        for beat in beat_times[:50]:  # 只显示前50个节拍
            if beat < times_onset[len(onset_env)//5]:
                ax5.axvline(beat, color='r', alpha=0.3, linestyle='--')
        ax5.set_title(f'节拍检测 (BPM: {tempo if isinstance(tempo, (int, float)) else tempo[0]:.1f})')
        ax5.set_xlabel('时间 (s)')

        # 6. 频谱质心
        ax6 = plt.subplot(3, 3, 6)
        spectral_centroids = librosa.feature.spectral_centroid(y=self.y, sr=self.sr)[0]
        times_cent = librosa.times_like(spectral_centroids)
        ax6.semilogy(times_cent, spectral_centroids, label='频谱质心')
        ax6.set_title('频谱质心 (亮度)')
        ax6.set_xlabel('时间 (s)')
        ax6.set_ylabel('Hz')

        # 7. MFCC
        ax7 = plt.subplot(3, 3, 7)
        mfccs = librosa.feature.mfcc(y=self.y, sr=self.sr, n_mfcc=13)
        librosa.display.specshow(mfccs, x_axis='time', ax=ax7)
        ax7.set_title('MFCC (音色)')

        # 8. 各频段能量
        ax8 = plt.subplot(3, 3, 8)
        freqs = librosa.fft_frequencies(sr=self.sr)
        D_mean = np.mean(np.abs(librosa.stft(self.y)), axis=1)

        bands = ['Sub', 'Bass', 'Low-Mid', 'Mid', 'High-Mid', 'High']
        band_edges = [20, 60, 250, 500, 2000, 4000, 8000]
        band_energies = []
        for i in range(len(band_edges)-1):
            mask = (freqs >= band_edges[i]) & (freqs < band_edges[i+1])
            band_energies.append(np.mean(D_mean[mask]) if np.any(mask) else 0)

        ax8.bar(bands, band_energies)
        ax8.set_title('各频段能量分布')
        ax8.set_ylabel('平均幅度')

        # 9. 响度变化
        ax9 = plt.subplot(3, 3, 9)
        rms = librosa.feature.rms(y=self.y)[0]
        times_rms = librosa.times_like(rms)
        rms_db = librosa.amplitude_to_db(rms, ref=np.max)
        ax9.plot(times_rms, rms_db, label='RMS dB')
        ax9.set_title('响度变化')
        ax9.set_xlabel('时间 (s)')
        ax9.set_ylabel('dB')

        plt.tight_layout()
        plt.savefig(self.output_dir / 'comprehensive_analysis.png', dpi=150, bbox_inches='tight')
        print(f"   保存到: {self.output_dir / 'comprehensive_analysis.png'}")
        plt.close()

    def generate_synthesis_guide(self, all_results: dict):
        """生成合成器优化指南"""
        print("\n" + "="*70)
        print("🎹 合成器参数优化建议")
        print("="*70)

        rhythm = all_results.get('rhythm', {})
        melody = all_results.get('melody', {})
        timbre = all_results.get('timbre', {})
        harmony = all_results.get('harmony', {})
        dynamics = all_results.get('dynamics', {})

        guide = {
            'rhythm': {},
            'melody': {},
            'envelope': {},
            'timbre': {},
            'harmony': {}
        }

        # 1. 节奏参数
        print("\n【1. 节奏参数】")
        if rhythm:
            bpm = rhythm.get('bpm', 112)
            print(f"   BPM: {bpm:.1f}")
            print(f"   拍长: {60/bpm:.3f}s")

            swing = rhythm.get('swing_ratio', 1.0)
            if abs(swing - 1.0) > 0.1:
                print(f"   Swing: {swing:.3f} (建议添加摇摆感)")
                guide['rhythm']['swing'] = swing
            else:
                print(f"   Swing: 平直 (straight)")
                guide['rhythm']['swing'] = 1.0

            guide['rhythm']['bpm'] = bpm
            guide['rhythm']['beat_duration'] = 60.0 / bpm
            guide['rhythm']['stability'] = rhythm.get('stability', 0.9)

        # 2. 旋律参数
        print("\n【2. 旋律参数】")
        if melody:
            midi_range = melody.get('midi_range', [36, 70])
            print(f"   音域: {midi_range[0]:.0f}-{midi_range[1]:.0f} MIDI")
            print(f"   对应音符: {librosa.midi_to_note(int(midi_range[0]))} - {librosa.midi_to_note(int(midi_range[1]))}")

            durations = melody.get('note_durations', [])
            if durations:
                print(f"   平均音符时长: {np.mean(durations):.3f}s")
                print(f"   音符时长范围: {np.min(durations):.3f}s - {np.max(durations):.3f}s")
                guide['melody']['avg_note_duration'] = float(np.mean(durations))

            guide['melody']['midi_min'] = int(midi_range[0])
            guide['melody']['midi_max'] = int(midi_range[1])

        # 3. 包络参数 (ADSR)
        print("\n【3. 包络参数 (ADSR)】")
        if timbre and 'envelope' in timbre:
            env = timbre['envelope']
            attack = env.get('attack_time', 0.05)
            decay = env.get('decay_time', 0.2)
            sustain = env.get('sustain_ratio', 0.7)

            print(f"   Attack: {attack:.3f}s")
            print(f"   Decay: {decay:.3f}s")
            print(f"   Sustain: {sustain:.2f} (占最大音量的比例)")

            guide['envelope'] = {
                'attack': attack,
                'decay': decay,
                'sustain': sustain,
                'release': 0.5  # 估计值
            }

        # 4. 音色参数
        print("\n【4. 音色参数】")
        if timbre:
            centroid = timbre.get('spectral_centroid', {}).get('mean', 1100)
            print(f"   频谱质心: {centroid:.0f} Hz")
            print(f"   建议: {'明亮' if centroid > 1500 else '温暖' if centroid > 800 else '低沉'}")

            zcr = timbre.get('zero_crossing_rate', 0.1)
            print(f"   过零率: {zcr:.4f}")
            print(f"   建议: {'使用锯齿波/方波' if zcr > 0.05 else '使用正弦波/三角波'}")

            guide['timbre']['spectral_centroid'] = centroid
            guide['timbre']['waveform'] = 'sawtooth' if zcr > 0.05 else 'sine'

            # 频段能量建议
            bands = timbre.get('band_energies', {})
            if bands:
                print(f"\n   频段能量分布建议:")
                if bands.get('bass', 0) > bands.get('high', 0):
                    print(f"   - 强调低频，添加 Sub Bass")
                if bands.get('mid', 0) > bands.get('bass', 0) * 0.5:
                    print(f"   - 中频丰富，主体饱满")

        # 5. 和声参数
        print("\n【5. 和声参数】")
        if harmony:
            key = harmony.get('key_suggestion', 'C')
            richness = harmony.get('harmonic_richness', 5)
            print(f"   推测调性: {key}")
            print(f"   谐波丰富度: {richness}")
            print(f"   建议: {'使用复杂波形(锯齿波)' if richness > 8 else '使用较纯波形'}")

            guide['harmony']['key'] = key
            guide['harmony']['harmonic_richness'] = richness

        # 6. 动态参数
        print("\n【6. 动态参数】")
        if dynamics:
            dyn_range = dynamics.get('dynamic_range_db', 20)
            crest = dynamics.get('crest_factor', 5)
            print(f"   动态范围: {dyn_range:.1f} dB")
            print(f"   峰值因子: {crest:.2f}")
            print(f"   建议: {'强对比度' if dyn_range > 25 else '中等动态'}")

        print("\n" + "="*70)

        # 保存优化指南
        guide_path = self.output_dir / 'synthesis_guide.json'
        with open(guide_path, 'w', encoding='utf-8') as f:
            json.dump(guide, f, indent=2, ensure_ascii=False)
        print(f"\n💾 优化指南保存到: {guide_path}")

        return guide

    def analyze(self) -> dict:
        """执行完整分析"""
        print("="*70)
        print("BTC 视频音频深度分析器")
        print("="*70)

        self.load_audio()

        results = {
            'rhythm': self.analyze_rhythm_deep(),
            'melody': self.analyze_melody_structure(),
            'timbre': self.analyze_timbre_spectral(),
            'harmony': self.analyze_harmony_chords(),
            'dynamics': self.analyze_dynamics_loudness()
        }

        self.generate_advanced_visualizations()
        guide = self.generate_synthesis_guide(results)
        results['synthesis_guide'] = guide

        # 保存完整报告
        report_path = self.output_dir / 'comprehensive_report.json'
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)
        print(f"\n💾 完整报告保存到: {report_path}")

        print("\n✅ 分析完成！")
        return results


def main():
    video_path = Path(__file__).parent.parent / "images" / "videoplayback.mp4"

    if not video_path.exists():
        print(f"❌ 视频文件不存在: {video_path}")
        return

    analyzer = ComprehensiveBTCAnalyzer(str(video_path))
    results = analyzer.analyze()

    # 打印关键摘要
    print("\n" + "="*70)
    print("📋 分析摘要")
    print("="*70)
    print(f"BPM: {results['rhythm']['bpm']:.1f}")
    print(f"音域: {results['melody'].get('midi_range', [0,0])}")
    print(f"频谱质心: {results['timbre']['spectral_centroid']['mean']:.0f} Hz")
    print(f"动态范围: {results['dynamics']['dynamic_range_db']:.1f} dB")
    print(f"Swing: {results['rhythm'].get('swing_ratio', 1.0):.3f}")


if __name__ == "__main__":
    main()
