"""
股票数据声化音乐创作系统 - 主入口文件
FastAPI Web服务器
"""

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import logging
import os
from datetime import datetime
from contextlib import asynccontextmanager

from backend.api.stock_api import router as stock_router
from backend.utils.file_manager import FileManager


# 初始化文件管理器
file_manager = FileManager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    logger.info("股票数据声化音乐创作系统启动")
    logger.info(f"文件存储目录: {file_manager.files_dir}")
    deleted_count = file_manager.cleanup_old_files(max_age_hours=24)
    if deleted_count > 0:
        logger.info(f"清理了 {deleted_count} 个旧文件")
    yield
    logger.info("股票数据声化音乐创作系统关闭")
    stats = file_manager.get_storage_stats()
    logger.info(f"存储统计: {stats}")


# 创建FastAPI应用
app = FastAPI(
    title="股票数据声化音乐创作系统",
    description="基于音乐理论和作曲技法，将股票历史数据转化为具有完整音乐结构、情感表达和艺术价值的音乐作品",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境中应该限制具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 注册路由
app.include_router(stock_router)

# 静态文件服务（用于前端）
if os.path.exists("frontend"):
    app.mount("/static", StaticFiles(directory="frontend", html=True), name="static")


@app.get("/")
async def root():
    """根路径 - 重定向到前端页面"""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/static/index.html")


@app.get("/files/{filename}")
async def serve_file(filename: str):
    """提供文件下载服务"""
    try:
        # 查找文件
        files_dir = file_manager.files_dir
        file_path = os.path.join(files_dir, filename)
        
        if not os.path.exists(file_path):
            raise HTTPException(status_code=404, detail="文件不存在")
        
        # 获取文件信息
        file_info = file_manager.get_file_info(file_path)
        
        # 返回文件
        return FileResponse(
            path=file_path,
            filename=file_info["original_name"],
            media_type=_get_media_type(file_info["file_type"])
        )
        
    except Exception as e:
        logger.error(f"文件服务错误: {str(e)}")
        raise HTTPException(status_code=500, detail="文件服务错误")


def _get_media_type(file_type: str) -> str:
    """根据文件类型返回MIME类型"""
    media_types = {
        "midi": "audio/midi",
        "audio": "audio/wav",
        "wav": "audio/wav",
        "package": "application/zip",
        "document": "application/pdf"
    }
    return media_types.get(file_type, "application/octet-stream")


if __name__ == "__main__":
    # 开发环境配置
    config = {
        "host": "0.0.0.0",
        "port": 8000,
        "reload": True,
        "log_level": "info"
    }
    
    logger.info(f"启动服务器: http://{config['host']}:{config['port']}")
    logger.info(f"API文档: http://{config['host']}:{config['port']}/docs")
    
    uvicorn.run("main:app", **config)
