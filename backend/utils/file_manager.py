"""
文件管理工具 - 处理MIDI和音频文件的保存、转换和管理
"""

import os
import tempfile
import uuid
from datetime import datetime
from typing import Optional, Dict, Any
import logging
import pretty_midi
import soundfile as sf
import numpy as np
from pathlib import Path


class FileManager:
    """文件管理器 - 处理音乐文件的创建、保存和转换"""
    
    def __init__(self, base_dir: Optional[str] = None):
        """
        初始化文件管理器
        
        Args:
            base_dir: 基础目录，默认使用临时目录
        """
        self.base_dir = base_dir or tempfile.gettempdir()
        self.files_dir = os.path.join(self.base_dir, "heartbeat_of_stock_files")
        
        # 确保目录存在
        Path(self.files_dir).mkdir(parents=True, exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        
        # 文件记录
        self.file_registry = {}
    
    def save_wav_file(self, source_path: str, filename: str = None, symbol: str = None) -> str:
        """
        保存/注册现有的WAV文件到管理目录

        Args:
            source_path: 源WAV文件路径
            filename: 目标文件名（可选，默认使用原文件名）
            symbol: 股票代码（用于生成文件名）

        Returns:
            保存的文件路径
        """
        try:
            if not os.path.exists(source_path):
                raise FileNotFoundError(f"源文件不存在: {source_path}")

            # 生成文件名
            if filename is None:
                if symbol:
                    filename = f"{symbol}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
                else:
                    filename = os.path.basename(source_path)

            if not filename.endswith('.wav'):
                filename += '.wav'

            unique_filename = f"{uuid.uuid4()}_{filename}"
            file_path = os.path.join(self.files_dir, unique_filename)

            # 复制文件到管理目录
            import shutil
            shutil.copy2(source_path, file_path)

            # 读取音频信息
            try:
                audio_data, sample_rate = sf.read(file_path)
                duration = len(audio_data) / sample_rate if len(audio_data.shape) == 1 else len(audio_data) / sample_rate
            except Exception:
                sample_rate = 44100
                duration = 0

            # 记录文件信息
            self.file_registry[file_path] = {
                "filename": unique_filename,
                "original_name": filename,
                "file_type": "audio",
                "created_at": datetime.now(),
                "file_size": os.path.getsize(file_path),
                "sample_rate": sample_rate,
                "duration": duration,
                "symbol": symbol
            }

            self.logger.info(f"WAV文件已保存: {file_path}")
            return file_path

        except Exception as e:
            self.logger.error(f"保存WAV文件失败: {str(e)}")
            raise
        """
        保存MIDI文件
        
        Args:
            midi_data: MIDI数据
            filename: 文件名
            
        Returns:
            保存的文件路径
        """
        try:
            # 生成唯一文件名
            if not filename.endswith('.mid'):
                filename += '.mid'
            
            unique_filename = f"{uuid.uuid4()}_{filename}"
            file_path = os.path.join(self.files_dir, unique_filename)
            
            # 保存MIDI文件
            midi_data.write(file_path)
            
            # 记录文件信息
            self.file_registry[file_path] = {
                "filename": unique_filename,
                "original_name": filename,
                "file_type": "midi",
                "created_at": datetime.now(),
                "file_size": os.path.getsize(file_path)
            }
            
            self.logger.info(f"MIDI文件已保存: {file_path}")
            return file_path
            
        except Exception as e:
            self.logger.error(f"保存MIDI文件失败: {str(e)}")
            raise
    
    def convert_to_audio(self, midi_data: pretty_midi.PrettyMIDI, filename: str, 
                        sample_rate: int = 44100) -> str:
        """
        将MIDI转换为音频文件
        
        Args:
            midi_data: MIDI数据
            filename: 音频文件名
            sample_rate: 采样率
            
        Returns:
            音频文件路径
        """
        try:
            # 生成唯一文件名
            if not filename.endswith('.mp3'):
                filename += '.mp3'
            
            unique_filename = f"{uuid.uuid4()}_{filename}"
            file_path = os.path.join(self.files_dir, unique_filename)
            
            # 合成音频
            audio_data = midi_data.synthesize(fs=sample_rate)
            
            # 保存为WAV文件（临时）
            temp_wav_path = file_path.replace('.mp3', '.wav')
            sf.write(temp_wav_path, audio_data, sample_rate)
            
            # 转换为MP3（如果需要）
            try:
                self._convert_wav_to_mp3(temp_wav_path, file_path)
                # 删除临时WAV文件
                os.remove(temp_wav_path)
            except Exception as e:
                self.logger.warning(f"MP3转换失败，使用WAV格式: {str(e)}")
                # 如果MP3转换失败，使用WAV文件
                file_path = temp_wav_path
                unique_filename = unique_filename.replace('.mp3', '.wav')
            
            # 记录文件信息
            self.file_registry[file_path] = {
                "filename": unique_filename,
                "original_name": filename,
                "file_type": "audio",
                "created_at": datetime.now(),
                "file_size": os.path.getsize(file_path),
                "sample_rate": sample_rate,
                "duration": len(audio_data) / sample_rate
            }
            
            self.logger.info(f"音频文件已保存: {file_path}")
            return file_path
            
        except Exception as e:
            self.logger.error(f"转换音频文件失败: {str(e)}")
            raise
    
    def _convert_wav_to_mp3(self, wav_path: str, mp3_path: str):
        """
        将WAV文件转换为MP3
        
        Args:
            wav_path: WAV文件路径
            mp3_path: MP3文件路径
        """
        try:
            # 尝试使用ffmpeg
            import subprocess
            
            cmd = [
                'ffmpeg', '-i', wav_path,
                '-codec:a', 'mp3',
                '-qscale:a', '2',  # 高质量
                '-y',  # 覆盖输出文件
                mp3_path
            ]
            
            subprocess.run(cmd, check=True, capture_output=True)
            
        except (subprocess.CalledProcessError, FileNotFoundError):
            # 如果ffmpeg不可用，尝试使用pydub
            try:
                from pydub import AudioSegment
                
                audio = AudioSegment.from_wav(wav_path)
                audio.export(mp3_path, format="mp3", bitrate="192k")
                
            except ImportError:
                # 如果pydub也不可用，抛出异常
                raise Exception("无法转换MP3：ffmpeg和pydub都不可用")
    
    def get_file_info(self, file_path: str) -> Dict[str, Any]:
        """
        获取文件信息
        
        Args:
            file_path: 文件路径
            
        Returns:
            文件信息字典
        """
        if file_path not in self.file_registry:
            # 如果文件不在注册表中，创建基本信息
            if os.path.exists(file_path):
                return {
                    "filename": os.path.basename(file_path),
                    "file_size": os.path.getsize(file_path),
                    "created_at": datetime.fromtimestamp(os.path.getctime(file_path)),
                    "file_type": self._detect_file_type(file_path)
                }
            else:
                raise FileNotFoundError(f"文件不存在: {file_path}")
        
        file_info = self.file_registry[file_path].copy()
        
        # 添加当前文件大小（可能已更改）
        if os.path.exists(file_path):
            file_info["current_size"] = os.path.getsize(file_path)
        
        return file_info
    
    def _detect_file_type(self, file_path: str) -> str:
        """检测文件类型"""
        ext = os.path.splitext(file_path)[1].lower()
        
        if ext in ['.mid', '.midi']:
            return 'midi'
        elif ext in ['.mp3', '.wav', '.flac', '.aac']:
            return 'audio'
        elif ext in ['.pdf', '.txt', '.doc']:
            return 'document'
        else:
            return 'unknown'
    
    def delete_file(self, file_path: str) -> bool:
        """
        删除文件
        
        Args:
            file_path: 文件路径
            
        Returns:
            是否删除成功
        """
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
                
                # 从注册表中移除
                if file_path in self.file_registry:
                    del self.file_registry[file_path]
                
                self.logger.info(f"文件已删除: {file_path}")
                return True
            else:
                self.logger.warning(f"文件不存在: {file_path}")
                return False
                
        except Exception as e:
            self.logger.error(f"删除文件失败: {str(e)}")
            return False
    
    def cleanup_old_files(self, max_age_hours: int = 24) -> int:
        """
        清理旧文件
        
        Args:
            max_age_hours: 最大文件年龄（小时）
            
        Returns:
            删除的文件数量
        """
        deleted_count = 0
        current_time = datetime.now()
        
        # 遍历所有文件
        for file_path in list(self.file_registry.keys()):
            file_info = self.file_registry[file_path]
            created_at = file_info["created_at"]
            
            # 计算文件年龄
            age_hours = (current_time - created_at).total_seconds() / 3600
            
            if age_hours > max_age_hours:
                if self.delete_file(file_path):
                    deleted_count += 1
        
        # 清理目录中的孤立文件
        try:
            for filename in os.listdir(self.files_dir):
                file_path = os.path.join(self.files_dir, filename)
                
                if os.path.isfile(file_path) and file_path not in self.file_registry:
                    # 检查文件年龄
                    file_age = (current_time - datetime.fromtimestamp(
                        os.path.getctime(file_path)
                    )).total_seconds() / 3600
                    
                    if file_age > max_age_hours:
                        os.remove(file_path)
                        deleted_count += 1
                        
        except Exception as e:
            self.logger.warning(f"清理孤立文件时出错: {str(e)}")
        
        self.logger.info(f"清理完成，删除了 {deleted_count} 个旧文件")
        return deleted_count
    
    def get_file_url(self, file_path: str, base_url: str = "http://localhost:8000") -> str:
        """
        获取文件的访问URL
        
        Args:
            file_path: 文件路径
            base_url: 基础URL
            
        Returns:
            文件访问URL
        """
        if file_path not in self.file_registry:
            raise FileNotFoundError(f"文件未在注册表中: {file_path}")
        
        filename = self.file_registry[file_path]["filename"]
        return f"{base_url}/files/{filename}"
    
    def create_download_package(self, midi_path: str, audio_path: Optional[str] = None) -> str:
        """
        创建下载包（ZIP文件）
        
        Args:
            midi_path: MIDI文件路径
            audio_path: 音频文件路径（可选）
            
        Returns:
            ZIP文件路径
        """
        import zipfile
        
        # 创建ZIP文件名
        zip_filename = f"music_package_{uuid.uuid4()}.zip"
        zip_path = os.path.join(self.files_dir, zip_filename)
        
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            # 添加MIDI文件
            if os.path.exists(midi_path):
                midi_info = self.get_file_info(midi_path)
                zipf.write(midi_path, midi_info["original_name"])
            
            # 添加音频文件
            if audio_path and os.path.exists(audio_path):
                audio_info = self.get_file_info(audio_path)
                zipf.write(audio_path, audio_info["original_name"])
            
            # 添加说明文件
            readme_content = self._generate_readme(midi_path, audio_path)
            zipf.writestr("README.txt", readme_content.encode('utf-8'))
        
        # 记录ZIP文件
        self.file_registry[zip_path] = {
            "filename": zip_filename,
            "original_name": zip_filename,
            "file_type": "package",
            "created_at": datetime.now(),
            "file_size": os.path.getsize(zip_path)
        }
        
        self.logger.info(f"下载包已创建: {zip_path}")
        return zip_path
    
    def _generate_readme(self, midi_path: str, audio_path: Optional[str] = None) -> str:
        """生成说明文件"""
        readme = "股票数据声化音乐作品\n"
        readme += "=" * 40 + "\n\n"
        
        if midi_path in self.file_registry:
            midi_info = self.file_registry[midi_path]
            readme += f"MIDI文件: {midi_info['original_name']}\n"
            readme += f"文件大小: {midi_info['file_size']} 字节\n"
            readme += f"创建时间: {midi_info['created_at'].strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        
        if audio_path and audio_path in self.file_registry:
            audio_info = self.file_registry[audio_path]
            readme += f"音频文件: {audio_info['original_name']}\n"
            readme += f"文件大小: {audio_info['file_size']} 字节\n"
            readme += f"时长: {audio_info.get('duration', '未知')} 秒\n"
            readme += f"采样率: {audio_info.get('sample_rate', '未知')} Hz\n"
            readme += f"创建时间: {audio_info['created_at'].strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        
        readme += "使用说明:\n"
        readme += "1. MIDI文件可以用任何音乐软件打开和编辑\n"
        readme += "2. 音频文件可以直接播放\n"
        readme += "3. 这些音乐是根据股票历史数据生成的\n"
        readme += "4. 每个段落代表不同的市场阶段\n\n"
        
        readme += "技术信息:\n"
        readme += "- 生成算法: 基于音乐理论和作曲技法\n"
        readme += "- 数据映射: 价格→音高, 成交量→节奏, 趋势→和声\n"
        readme += "- 四声部: 主旋律、和声、节奏、低音\n"
        
        return readme
    
    def get_storage_stats(self) -> Dict[str, Any]:
        """获取存储统计信息"""
        total_files = len(self.file_registry)
        total_size = sum(
            info["file_size"] for info in self.file_registry.values()
        )
        
        file_types = {}
        for info in self.file_registry.values():
            file_type = info["file_type"]
            file_types[file_type] = file_types.get(file_type, 0) + 1
        
        return {
            "total_files": total_files,
            "total_size_bytes": total_size,
            "total_size_mb": round(total_size / (1024 * 1024), 2),
            "file_types": file_types,
            "storage_dir": self.files_dir
        }
    
    def export_file_registry(self) -> Dict[str, Any]:
        """导出文件注册表"""
        return {
            "files": {
                path: {
                    **info,
                    "created_at": info["created_at"].isoformat()
                }
                for path, info in self.file_registry.items()
            },
            "exported_at": datetime.now().isoformat()
        }
