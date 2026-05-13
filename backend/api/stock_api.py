"""
股票数据API - 处理股票数据获取和音乐生成相关的API端点
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import asyncio
import uuid
import logging
from fastapi import APIRouter, HTTPException, BackgroundTasks, Query
from fastapi.responses import FileResponse
import os
import tempfile

from ..models.stock_models import (
    StockDataRequest, MusicGenerationRequest, MusicGenerationResponse,
    TaskStatusResponse, MusicAnalysisResponse, ErrorResponse,
    StockSymbol, MusicStyle
)
from ..core.analyzer import TechnicalAnalyzer
from ..core.composer import MusicComposer
from ..core.stock_data_provider import stock_provider
from ..utils.file_manager import FileManager


# 创建路由器
router = APIRouter(prefix="/api", tags=["stock"])

# 共享文件管理器实例（避免多实例导致注册表不一致）
file_manager = FileManager()

# 全局任务存储（生产环境应使用数据库）
task_storage: Dict[str, Dict[str, Any]] = {}

# 日志配置
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@router.get("/health")
async def health_check():
    """健康检查端点"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "version": "1.0.0"
    }


@router.get("/stock/{symbol}/data")
async def get_stock_data(
    symbol: str,
    period: Optional[str] = Query("1y", description="数据周期 (1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, max)")
):
    """
    获取股票历史数据
    
    Args:
        symbol: 股票代码
        period: 数据周期
    
    Returns:
        股票数据字典
    """
    try:
        # 使用新的数据提供者获取数据
        stock_data = stock_provider.get_stock_data(symbol, period)
        
        if stock_data.empty:
            raise HTTPException(status_code=404, detail="No data found for the specified symbol and period")
        
        # 转换为API响应格式
        response_data = {
            "symbol": symbol,
            "period": period,
            "data_points": len(stock_data),
            "start_date": stock_data.index[0].strftime("%Y-%m-%d"),
            "end_date": stock_data.index[-1].strftime("%Y-%m-%d"),
            "prices": {
                "open": stock_data["Open"].tolist(),
                "high": stock_data["High"].tolist(),
                "low": stock_data["Low"].tolist(),
                "close": stock_data["Close"].tolist(),
                "volume": stock_data["Volume"].tolist()
            },
            "dates": stock_data.index.strftime("%Y-%m-%d").tolist()
        }
        
        return response_data
        
    except Exception as e:
        logger.error(f"Error fetching stock data: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to fetch stock data: {str(e)}")


@router.get("/stock/analyze")
async def analyze_stock_music_structure(
    symbol: str = Query(..., description="股票代码"),
    period: str = Query("1y", description="数据周期"),
    style: str = Query("classical", description="音乐风格"),
    generate_audio: bool = Query(False, description="是否生成音频文件")
):
    """
    分析股票数据的音乐结构
    
    Args:
        symbol: 股票代码
        period: 数据周期
        style: 音乐风格
        generate_audio: 是否生成音频文件
    
    Returns:
        音乐分析结果
    """
    try:
        # 获取股票数据
        stock_data = stock_provider.get_stock_data(symbol, period)
        
        if stock_data.empty:
            raise HTTPException(status_code=404, detail="No data found for the specified parameters")
        
        # 技术分析
        analyzer = TechnicalAnalyzer()
        analysis_result = analyzer.analyze_stock_data(stock_data)
        
        # 计算价格范围
        price_min = float(stock_data['Low'].min())
        price_max = float(stock_data['High'].max())
        price_avg = float(stock_data['Close'].mean())
        
        # 构建音乐计划
        music_plan = {
            "title": f"{symbol} 股票音乐",
            "composer": "AI Composer",
            "overall_mood": 'bright' if analysis_result['sentiment']['overall_sentiment'] > 0 else 'melancholy',
            "estimated_duration": len(stock_data) * 0.1,  # 每个数据点0.1分钟
            "complexity": "中等" if 0.3 < abs(analysis_result['sentiment']['overall_sentiment']) < 0.7 else "简单"
        }
        
        # 构建完整的分析结果，包含前端期望的字段
        enhanced_analysis = {
            **analysis_result,
            "data_points": len(stock_data),
            "price_range": {
                "min": price_min,
                "max": price_max,
                "avg": price_avg
            }
        }
        
        result = {
            "symbol": symbol,
            "analysis": enhanced_analysis,
            "music_plan": music_plan,
            "timestamp": datetime.now().isoformat()
        }
        
        # 如果需要生成音频
        if generate_audio:
            try:
                # 创作音乐（需要预处理后的数据）
                composer = MusicComposer()
                # 使用analyzer预处理数据，添加ma5, ma20, ma120等列
                preprocessed_data = analyzer._preprocess_data(stock_data.copy())
                midi_data = composer.compose_full_piece(preprocessed_data, symbol)
                
                # 保存文件
                # 使用模块级共享 file_manager
                
                # 保存MIDI
                midi_filename = f"{symbol}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mid"
                midi_path = file_manager.save_midi_file(midi_data, midi_filename)
                
                # 转换为音频
                audio_filename = f"{symbol}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
                audio_path = file_manager.convert_to_audio(midi_data, audio_filename)
                
                # 添加文件信息到结果
                result["files"] = {
                    "midi": {
                        "filename": os.path.basename(midi_path),
                        "path": midi_path,
                        "download_url": f"/api/files/download/{os.path.basename(midi_path)}"
                    },
                    "audio": {
                        "filename": os.path.basename(audio_path),
                        "path": audio_path,
                        "download_url": f"/api/files/download/{os.path.basename(audio_path)}"
                    }
                }
                
                logger.info(f"音频文件生成成功: {audio_path}")
                
            except Exception as e:
                logger.warning(f"音频生成失败: {str(e)}")
                result["audio_error"] = str(e)
        
        # 只对返回给前端的结果进行清理
        result["analysis"] = analyzer._sanitize_result(enhanced_analysis)
        
        return result
        
    except Exception as e:
        logger.error(f"Error analyzing stock music structure: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to analyze stock data: {str(e)}")


@router.get("/music/generate")
async def generate_music_from_stock(
    symbol: str = Query(..., description="股票代码"),
    period: str = Query("1y", description="数据周期"),
    style: str = Query("classical", description="音乐风格")
):
    """
    从股票数据生成音乐
    
    Args:
        symbol: 股票代码
        period: 数据周期
        style: 音乐风格
    
    Returns:
        生成任务响应
    """
    try:
        # 获取股票数据
        stock_data = stock_provider.get_stock_data(symbol, period)
        
        if stock_data.empty:
            raise HTTPException(status_code=404, detail="No data found for the specified parameters")
        
        # 技术分析
        analyzer = TechnicalAnalyzer()
        analysis_result = analyzer.analyze_stock_data(stock_data)
        
        # 音乐映射
        from ..core.mapper import MusicMapper
        mapper = MusicMapper()
        music_plan = mapper.generate_music_plan(analysis_result)
        
        # 返回结果
        return {
            "symbol": symbol,
            "analysis": analysis_result,
            "music_plan": music_plan,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error generating music from stock: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to generate music: {str(e)}")


@router.get("/music/status/{task_id}", response_model=TaskStatusResponse)
async def get_task_status(task_id: str):
    """
    获取任务状态
    
    Args:
        task_id: 任务ID
    
    Returns:
        任务状态响应
    """
    if task_id not in task_storage:
        raise HTTPException(status_code=404, detail="Task not found")
    
    task_info = task_storage[task_id]
    
    return TaskStatusResponse(
        task_id=task_id,
        status=task_info["status"],
        progress=task_info.get("progress"),
        message=task_info["message"],
        result_url=task_info.get("result_url"),
        error=task_info.get("error")
    )


@router.get("/music/download/{task_id}")
async def download_music_file(task_id: str):
    """
    下载生成的音乐文件
    
    Args:
        task_id: 任务ID
    
    Returns:
        音乐文件响应
    """
    if task_id not in task_storage:
        raise HTTPException(status_code=404, detail="Task not found")
    
    task_info = task_storage[task_id]
    
    if task_info["status"] != "completed":
        raise HTTPException(status_code=400, detail="Task not completed")
    
    file_path = task_info.get("file_path")
    if not file_path or not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")
    
    # 获取文件信息
    file_info = file_manager.get_file_info(file_path)
    
    return FileResponse(
        path=file_path,
        filename=file_info["filename"],
        media_type="audio/midi"
    )


@router.get("/music/stream/{task_id}")
async def stream_music_file(task_id: str):
    """
    流式播放音乐文件
    
    Args:
        task_id: 任务ID
    
    Returns:
        音频流响应
    """
    if task_id not in task_storage:
        raise HTTPException(status_code=404, detail="Task not found")
    
    task_info = task_storage[task_id]
    
    if task_info["status"] != "completed":
        raise HTTPException(status_code=400, detail="Task not completed")
    
    file_path = task_info.get("audio_file_path")
    if not file_path or not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Audio file not found")
    
    return FileResponse(
        path=file_path,
        filename=f"{task_info['request']['symbol']}_music.mp3",
        media_type="audio/mpeg"
    )


@router.get("/files/download/{filename}")
async def download_file(filename: str):
    """
    下载生成的文件（MIDI或音频）
    
    Args:
        filename: 文件名
    
    Returns:
        文件响应
    """
    try:
        # 查找文件
        file_path = None
        for registered_path, info in file_manager.file_registry.items():
            if info["filename"] == filename:
                file_path = registered_path
                break
        
        if not file_path or not os.path.exists(file_path):
            raise HTTPException(status_code=404, detail="File not found")
        
        # 确定文件类型
        file_info = file_manager.get_file_info(file_path)
        media_type = "audio/midi" if file_info["file_type"] == "midi" else "audio/wav"
        
        return FileResponse(
            path=file_path,
            filename=filename,
            media_type=media_type
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error downloading file: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to download file: {str(e)}")


@router.delete("/music/cleanup/{task_id}")
async def cleanup_task(task_id: str):
    """
    清理任务和临时文件
    
    Args:
        task_id: 任务ID
    
    Returns:
        清理结果
    """
    if task_id not in task_storage:
        raise HTTPException(status_code=404, detail="Task not found")
    
    task_info = task_storage[task_id]
    
    # 删除临时文件
    files_to_delete = []
    
    if task_info.get("file_path"):
        files_to_delete.append(task_info["file_path"])
    if task_info.get("audio_file_path"):
        files_to_delete.append(task_info["audio_file_path"])
    
    for file_path in files_to_delete:
        try:
            file_manager.delete_file(file_path)
        except Exception as e:
            logger.warning(f"Failed to delete file {file_path}: {str(e)}")
    
    # 删除任务记录
    del task_storage[task_id]
    
    return {"message": "Task and files cleaned up successfully"}


# 后台任务函数
async def _generate_music_background(task_id: str, request: MusicGenerationRequest):
    """
    后台音乐生成任务
    """
    try:
        # 更新任务状态
        task_storage[task_id].update({
            "status": "processing",
            "message": "正在获取股票数据",
            "progress": 10.0
        })
        
        # 获取股票数据
        ticker = yf.Ticker(request.symbol.value)
        stock_data = ticker.history(start=request.start_date, end=request.end_date)
        
        if stock_data.empty:
            raise ValueError("No data found for the specified parameters")
        
        # 更新进度
        task_storage[task_id].update({
            "message": "正在分析音乐结构",
            "progress": 30.0
        })
        
        # 创建音乐作曲器
        composer = MusicComposer()
        
        # 生成音乐
        task_storage[task_id].update({
            "message": "正在创作音乐",
            "progress": 50.0
        })
        
        midi_data = composer.compose_full_piece(stock_data, request.symbol.value)
        
        # 保存MIDI文件
        task_storage[task_id].update({
            "message": "正在保存文件",
            "progress": 80.0
        })
        
        # 保存MIDI文件
        midi_filename = f"{request.symbol.value}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mid"
        midi_file_path = file_manager.save_midi_file(midi_data, midi_filename)
        
        # 转换为音频文件（可选）
        audio_file_path = None
        try:
            audio_filename = f"{request.symbol.value}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp3"
            audio_file_path = file_manager.convert_to_audio(midi_data, audio_filename)
        except Exception as e:
            logger.warning(f"Failed to convert to audio: {str(e)}")
        
        # 完成任务
        task_storage[task_id].update({
            "status": "completed",
            "message": "音乐生成完成",
            "progress": 100.0,
            "file_path": midi_file_path,
            "audio_file_path": audio_file_path,
            "result_url": f"/api/music/download/{task_id}",
            "completed_at": datetime.now()
        })
        
    except Exception as e:
        logger.error(f"Error in background music generation: {str(e)}")
        task_storage[task_id].update({
            "status": "failed",
            "message": f"音乐生成失败: {str(e)}",
            "error": str(e),
            "failed_at": datetime.now()
        })


# 辅助函数
def _validate_symbol(symbol: str) -> bool:
    """验证股票代码"""
    try:
        # 尝试获取股票信息
        ticker = yf.Ticker(symbol)
        info = ticker.info
        # 更宽松的验证，只要有任何信息就认为有效
        return info is not None and len(info) > 0
    except:
        # 如果获取信息失败，尝试获取历史数据
        try:
            ticker = yf.Ticker(symbol)
            data = ticker.history(period="1d")
            return not data.empty
        except:
            return False


def _estimate_processing_time(request: MusicGenerationRequest) -> int:
    """估算处理时间（秒）"""
    # 基于日期范围估算
    date_range = (request.end_date - request.start_date).days
    
    # 基础时间 + 每天数据的处理时间
    base_time = 30  # 30秒基础时间
    per_day_time = 0.5  # 每天数据0.5秒
    
    estimated_time = base_time + (date_range * per_day_time)
    
    # 根据音乐风格调整
    if request.music_style == MusicStyle.JAZZ:
        estimated_time *= 1.2  # 爵士乐更复杂
    elif request.music_style == MusicStyle.AMBIENT:
        estimated_time *= 0.8  # 环境音乐较简单
    
    return int(estimated_time)


@router.get("/symbols/popular")
async def get_popular_symbols():
    """获取热门股票代码列表"""
    popular_symbols = [
        {"symbol": "AAPL", "name": "Apple Inc.", "sector": "Technology"},
        {"symbol": "MSFT", "name": "Microsoft Corporation", "sector": "Technology"},
        {"symbol": "GOOGL", "name": "Alphabet Inc.", "sector": "Technology"},
        {"symbol": "AMZN", "name": "Amazon.com Inc.", "sector": "Consumer Discretionary"},
        {"symbol": "TSLA", "name": "Tesla Inc.", "sector": "Consumer Discretionary"},
        {"symbol": "META", "name": "Meta Platforms Inc.", "sector": "Technology"},
        {"symbol": "NVDA", "name": "NVIDIA Corporation", "sector": "Technology"},
        {"symbol": "NFLX", "name": "Netflix Inc.", "sector": "Communication Services"}
    ]
    
    return {"symbols": popular_symbols}


@router.get("/music/styles")
async def get_music_styles():
    """获取支持的音乐风格"""
    styles = [
        {
            "id": "classical",
            "name": "古典音乐",
            "description": "基于古典音乐理论，适合表达复杂的情感变化",
            "instruments": ["钢琴", "弦乐", "木管"]
        },
        {
            "id": "electronic",
            "name": "电子音乐",
            "description": "现代电子音色，节奏感强，适合表现市场活跃度",
            "instruments": ["合成器", "电子鼓", "贝斯"]
        },
        {
            "id": "ambient",
            "name": "环境音乐",
            "description": "氛围感强，适合表现长期趋势和冥想",
            "instruments": ["合成器铺底", "环境音效", "轻柔打击乐"]
        },
        {
            "id": "jazz",
            "name": "爵士音乐",
            "description": "即兴性强，适合表现市场的不确定性和变化",
            "instruments": ["钢琴", "萨克斯", "贝斯", "鼓"]
        }
    ]
    
    return {"styles": styles}
