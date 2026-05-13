"""
数据模型定义 - 定义API相关的数据结构
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime
from enum import Enum


class StockSymbol(str, Enum):
    """支持的股票代码枚举"""
    AAPL = "AAPL"
    MSFT = "MSFT"
    GOOGL = "GOOGL"
    AMZN = "AMZN"
    TSLA = "TSLA"
    META = "META"
    NVDA = "NVDA"
    NFLX = "NFLX"


class MusicMood(str, Enum):
    """音乐情绪枚举"""
    BRIGHT = "bright"
    TENSE = "tense"
    MELANCHOLY = "melancholy"


class MusicStyle(str, Enum):
    """音乐风格枚举"""
    CLASSICAL = "classical"
    ELECTRONIC = "electronic"
    AMBIENT = "ambient"
    JAZZ = "jazz"


class SectionType(str, Enum):
    """音乐段落类型枚举"""
    EXPOSITION = "A"          # 呈示部
    DEVELOPMENT = "B"         # 发展部
    RECAPITULATION = "A_prime"  # 再现部


class StockDataRequest(BaseModel):
    """股票数据请求模型"""
    symbol: StockSymbol = Field(..., description="股票代码")
    start_date: datetime = Field(..., description="开始日期")
    end_date: datetime = Field(..., description="结束日期")
    music_style: Optional[MusicStyle] = Field(MusicStyle.CLASSICAL, description="音乐风格")
    tempo_preference: Optional[int] = Field(120, ge=60, le=180, description="速度偏好")


class MusicSectionResponse(BaseModel):
    """音乐段落响应模型"""
    section_type: SectionType = Field(..., description="段落类型")
    mood: MusicMood = Field(..., description="段落情绪")
    start_date: datetime = Field(..., description="开始日期")
    end_date: datetime = Field(..., description="结束日期")
    confidence: float = Field(..., ge=0.0, le=1.0, description="识别置信度")
    characteristics: Dict[str, Any] = Field(..., description="段落特征")


class MotifResponse(BaseModel):
    """音乐动机响应模型"""
    pattern_type: str = Field(..., description="动机模式类型")
    start_date: datetime = Field(..., description="开始日期")
    end_date: datetime = Field(..., description="结束日期")
    notes: List[int] = Field(..., description="MIDI音符序列")
    confidence: float = Field(..., ge=0.0, le=1.0, description="置信度")


class KeyLevelResponse(BaseModel):
    """关键价位响应模型"""
    support: List[float] = Field(..., description="支撑位列表")
    resistance: List[float] = Field(..., description="阻力位列表")


class SentimentResponse(BaseModel):
    """市场情绪响应模型"""
    overall_sentiment: float = Field(..., description="整体情绪分数")
    volatility_sentiment: float = Field(..., description="波动率情绪")
    volume_sentiment: float = Field(..., description="成交量情绪")
    trend_consistency: float = Field(..., description="趋势一致性")


class TechnicalIndicatorsResponse(BaseModel):
    """技术指标响应模型"""
    rsi: Optional[List[float]] = Field(None, description="RSI指标")
    macd: Optional[List[float]] = Field(None, description="MACD指标")
    macd_signal: Optional[List[float]] = Field(None, description="MACD信号线")
    bb_upper: Optional[List[float]] = Field(None, description="布林带上轨")
    bb_middle: Optional[List[float]] = Field(None, description="布林带中轨")
    bb_lower: Optional[List[float]] = Field(None, description="布林带下轨")


class MusicAnalysisResponse(BaseModel):
    """音乐分析响应模型"""
    sections: List[MusicSectionResponse] = Field(..., description="音乐段落列表")
    motifs: List[MotifResponse] = Field(..., description="音乐动机列表")
    key_levels: KeyLevelResponse = Field(..., description="关键价位")
    sentiment: SentimentResponse = Field(..., description="市场情绪")
    technical_indicators: TechnicalIndicatorsResponse = Field(..., description="技术指标")


class MusicGenerationRequest(BaseModel):
    """音乐生成请求模型"""
    symbol: StockSymbol = Field(..., description="股票代码")
    start_date: datetime = Field(..., description="开始日期")
    end_date: datetime = Field(..., description="结束日期")
    music_style: Optional[MusicStyle] = Field(MusicStyle.CLASSICAL, description="音乐风格")
    tempo_preference: Optional[int] = Field(120, ge=60, le=180, description="速度偏好")
    include_visualization: Optional[bool] = Field(True, description="是否包含可视化数据")


class MusicGenerationResponse(BaseModel):
    """音乐生成响应模型"""
    task_id: str = Field(..., description="任务ID")
    status: str = Field(..., description="生成状态")
    message: str = Field(..., description="状态消息")
    download_url: Optional[str] = Field(None, description="下载链接")
    visualization_data: Optional[Dict[str, Any]] = Field(None, description="可视化数据")
    estimated_time: Optional[int] = Field(None, description="预计完成时间(秒)")


class TaskStatusResponse(BaseModel):
    """任务状态响应模型"""
    task_id: str = Field(..., description="任务ID")
    status: str = Field(..., description="任务状态")
    progress: Optional[float] = Field(None, ge=0.0, le=100.0, description="进度百分比")
    message: str = Field(..., description="状态消息")
    result_url: Optional[str] = Field(None, description="结果链接")
    error: Optional[str] = Field(None, description="错误信息")


class ErrorResponse(BaseModel):
    """错误响应模型"""
    error_code: str = Field(..., description="错误代码")
    error_message: str = Field(..., description="错误消息")
    details: Optional[Dict[str, Any]] = Field(None, description="错误详情")


class HealthCheckResponse(BaseModel):
    """健康检查响应模型"""
    status: str = Field(..., description="服务状态")
    version: str = Field(..., description="版本号")
    uptime: float = Field(..., description="运行时间(秒)")
    memory_usage: Optional[float] = Field(None, description="内存使用率")
    cpu_usage: Optional[float] = Field(None, description="CPU使用率")


# 示例数据模型用于文档
class ExampleStockData(BaseModel):
    """示例股票数据模型"""
    date: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int


class MusicFileInfo(BaseModel):
    """音乐文件信息模型"""
    filename: str = Field(..., description="文件名")
    file_size: int = Field(..., description="文件大小(字节)")
    duration: float = Field(..., description="音频时长(秒)")
    format: str = Field(..., description="文件格式")
    tempo: int = Field(..., description="速度(BPM)")
    key_signature: str = Field(..., description="调号")
    time_signature: str = Field(..., description="拍号")


class VisualizationData(BaseModel):
    """可视化数据模型"""
    stock_chart: Dict[str, Any] = Field(..., description="股票图表数据")
    music_structure: Dict[str, Any] = Field(..., description="音乐结构数据")
    timeline_mapping: List[Dict[str, Any]] = Field(..., description="时间线映射数据")
    sentiment_timeline: List[Dict[str, Any]] = Field(..., description="情绪时间线")


class UserPreferences(BaseModel):
    """用户偏好设置模型"""
    default_style: MusicStyle = Field(MusicStyle.CLASSICAL, description="默认音乐风格")
    default_tempo: int = Field(120, ge=60, le=180, description="默认速度")
    audio_format: str = Field("mp3", description="音频格式偏好")
    visualization_enabled: bool = Field(True, description="是否启用可视化")
    auto_download: bool = Field(False, description="是否自动下载")


class UserProfile(BaseModel):
    """用户档案模型"""
    user_id: str = Field(..., description="用户ID")
    email: Optional[str] = Field(None, description="邮箱")
    created_at: datetime = Field(..., description="创建时间")
    last_active: datetime = Field(..., description="最后活跃时间")
    preferences: UserPreferences = Field(..., description="用户偏好")
    usage_count: int = Field(0, description="使用次数")
    subscription_tier: str = Field("free", description="订阅等级")
