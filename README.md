# 股票数据声化音乐创作系统

基于音乐理论和作曲技法，将股票历史数据转化为具有完整音乐结构、情感表达和艺术价值的音乐作品。

## 核心特色

- **乐章化分段**：自动识别股票数据中的A段(呈示部)、B段(发展部)、A'段(再现部)
- **情感化映射**：根据乐段动态调整映射规则，实现真正的音乐情感表达
- **作曲级技法**：动机发展、调性设计、旋律轮廓等专业音乐技巧
- **四声部织体**：主旋律、和声、节奏、低音的交响乐思维

## 技术架构

- **后端**：FastAPI + Python
- **前端**：React + TypeScript
- **音乐处理**：music21 + mido + pretty_midi
- **数据源**：yfinance + baostock

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 启动后端服务
python main.py

# 访问Web界面
# http://localhost:8000
```

## 使用示例

输入股票代码(AAPL)、时间范围(2020-01-01 到 2022-12-31)，系统将：
1. 自动分析股票走势，识别音乐结构
2. 生成具有情感表达的四声部音乐
3. 提供音频播放和下载功能

## 项目结构

```
heartbeat-of-stock/
├── backend/                 # Python后端
│   ├── core/               # 核心算法
│   │   ├── analyzer.py     # 技术分析
│   │   ├── mapper.py       # 音乐映射
│   │   └── composer.py     # 音乐合成
│   ├── models/             # 数据模型
│   ├── api/                # API路由
│   └── utils/              # 工具函数
├── frontend/               # React前端
├── tests/                  # 测试文件
└── docs/                   # 文档
```
