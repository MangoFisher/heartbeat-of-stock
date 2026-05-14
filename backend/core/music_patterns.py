"""
音乐模式库 - 预定义的节奏型、旋律型、和声进行
基于真实音乐理论，提供音乐性强的模板
"""

from typing import List, Dict, Tuple
from dataclasses import dataclass
from enum import Enum


class PhrasePosition(Enum):
    """乐句位置"""
    BEGINNING = "beginning"   # 乐句开头 - 弱起或直接进入
    MIDDLE = "middle"         # 乐句中间 - 发展
    ENDING = "ending"         # 乐句结尾 - 收束


@dataclass
class RhythmPattern:
    """节奏型"""
    name: str
    pattern: List[Tuple[int, int, float]]  # (位置, 力度, 时值比例)
    subdivision: int  # 细分粒度 (16=十六分音符)
    description: str


@dataclass
class MelodicContour:
    """旋律轮廓"""
    name: str
    intervals: List[int]  # 相对前一个音的音程（半音数，正数=上行）
    description: str


@dataclass
class ChordProgression:
    """和弦进行"""
    name: str
    chords: List[Tuple[str, int]]  # (和弦符号, 时长-拍数)
    function: str  # 功能描述


# ===== 节奏型库 =====
RHYTHM_PATTERNS = {
    'bright': {
        'kick': [
            # 标准摇滚节奏
            RhythmPattern('rock_basic', [(0, 100, 1.0), (8, 90, 1.0)], 16, '标准摇滚'),
            RhythmPattern('rock_busy', [(0, 100, 1.0), (6, 70, 0.5), (8, 90, 1.0), (14, 70, 0.5)], 16, '活跃摇滚'),
        ],
        'snare': [
            RhythmPattern('backbeat', [(4, 100, 1.0), (12, 100, 1.0)], 16, '反拍'),
            RhythmPattern('fill_1', [(4, 100, 1.0), (7, 80, 0.5), (8, 90, 1.0), (10, 70, 0.5), (12, 100, 1.0)], 16, '填充1'),
        ],
        'hihat': [
            RhythmPattern('eighth', list(zip(range(0, 16, 2), [80]*8, [1.0]*8)), 16, '八分音符'),
            RhythmPattern('sixteenth', list(zip(range(16), [70]*16, [0.5]*16)), 16, '十六分音符'),
        ]
    },
    'tense': {
        'kick': [
            RhythmPattern('syncopated', [(0, 100, 1.0), (3, 80, 0.5), (6, 90, 1.0), (10, 70, 0.5), (13, 85, 1.0)], 16, '切分'),
        ],
        'snare': [
            RhythmPattern('offbeat', [(2, 90, 0.5), (6, 100, 1.0), (10, 90, 0.5), (14, 100, 1.0)], 16, '错位'),
        ],
        'hihat': [
            RhythmPattern('busy', list(zip(range(16), [60 + (i % 2)*20 for i in range(16)], [0.5]*16)), 16, '密集'),
        ]
    },
    'melancholy': {
        'kick': [
            RhythmPattern('sparse', [(0, 90, 2.0), (8, 70, 2.0)], 16, '稀疏'),
        ],
        'snare': [
            RhythmPattern('waltz', [(8, 80, 2.0)], 12, '华尔兹'),
        ],
        'hihat': [
            RhythmPattern('breathing', [(0, 60, 2.0), (4, 50, 2.0), (8, 60, 2.0), (12, 50, 2.0)], 16, '呼吸'),
        ]
    }
}


# ===== 旋律轮廓库 =====
MELODIC_CONTOURS = {
    'bright': [
        # 上行轮廓 - 积极
        MelodicContour('ascending_5', [2, 2, 1, 2], '上行五声音阶'),
        MelodicContour('leap_up', [4, 1, -2, 2], '大跳上行'),
        MelodicContour('stepwise_up', [2, 2, 2, 1], '级进上行'),
        # 环绕解决
        MelodicContour('neighbor_1', [2, -1, -1, 2], '邻音环绕'),
        MelodicContour('circular', [3, -1, -1, -1], '环绕下降'),
    ],
    'tense': [
        # 小二度 - 紧张
        MelodicContour('chromatic', [1, 1, -1, 1], '半音上行'),
        MelodicContour('tritone', [6, -1, -1, -2], '三全音'),
        MelodicContour('oscillate', [3, -2, 3, -2], '振荡'),
        MelodicContour('falling', [-2, -3, -1, -2], '下降'),
    ],
    'melancholy': [
        # 下行 - 悲伤
        MelodicContour('descending', [-2, -2, -1, -2], '下行'),
        MelodicContour('sigh', [-2, 1, -2, 1], '叹息'),
        MelodicContour('wave', [1, -3, 1, -3], '波浪'),
        MelodicContour('long_fall', [-1, -1, -2, -2], '长下行'),
    ]
}


# ===== 和弦进行库 =====
CHORD_PROGRESSIONS = {
    'bright': [
        # I-V-vi-IV - 流行经典
        ChordProgression('pop_standard', [('I', 2), ('V', 2), ('vi', 2), ('IV', 2)], '标准流行'),
        # I-vi-IV-V - 50年代
        ChordProgression('doo_wop', [('I', 2), ('vi', 2), ('IV', 2), ('V', 2)], '50年代'),
        # I-IV-V-I - 经典终止
        ChordProgression('authentic', [('I', 2), ('IV', 2), ('V', 2), ('I', 2)], '正格终止'),
        # I-v-IV-I - 现代流行
        ChordProgression('modern', [('I', 2), ('V', 2), ('IV', 2), ('I', 2)], '现代'),
    ],
    'tense': [
        # i-bVI-bIII-bVII - 弗里吉亚
        ChordProgression('phrygian', [('i', 2), ('bVI', 2), ('bIII', 2), ('bVII', 2)], '弗里吉亚'),
        # i-iv-VI-V - 紧张
        ChordProgression('tension', [('i', 2), ('iv', 2), ('bVI', 2), ('V', 2)], '张力'),
        # i-bII-i-V - 那不勒斯
        ChordProgression('neapolitan', [('i', 2), ('bII', 2), ('i', 2), ('V', 2)], '那不勒斯'),
        # 模进
        ChordProgression('sequence', [('i', 1), ('bVII', 1), ('bVI', 1), ('V', 1), ('i', 2)], '模进'),
    ],
    'melancholy': [
        # vi-IV-I-V - 情感
        ChordProgression('emotional', [('vi', 2), ('IV', 2), ('I', 2), ('V', 2)], '情感'),
        # i-VI-III-VII - 小调流行
        ChordProgression('minor_pop', [('i', 2), ('VI', 2), ('III', 2), ('VII', 2)], '小调流行'),
        # i-v-VI-i - 悲伤
        ChordProgression('sad', [('i', 3), ('v', 1), ('VI', 2), ('i', 2)], '悲伤'),
        # i-VII-VI-V -  descending
        ChordProgression('descending_bass', [('i', 2), ('VII', 2), ('VI', 2), ('V', 2)], '下降'),
    ]
}


# ===== 音阶定义 =====
SCALES = {
    'C_major': [60, 62, 64, 65, 67, 69, 71],  # C大调
    'C_minor': [60, 62, 63, 65, 67, 68, 70],  # C小调
    'C_pentatonic': [60, 62, 64, 67, 69],      # C五声音阶
    'A_minor': [57, 59, 60, 62, 64, 65, 67],   # A小调
    'A_phrygian': [57, 58, 60, 62, 64, 65, 67], # A弗里吉亚
}


# ===== 终止式定义 =====
CADENCES = {
    'perfect': {'chords': ['V', 'I'], 'description': '完全终止'},
    'plagal': {'chords': ['IV', 'I'], 'description': '变格终止'},
    'deceptive': {'chords': ['V', 'vi'], 'description': '阻碍终止'},
    'half': {'chords': ['I', 'V'], 'description': '半终止'},
    'phrygian': {'chords': ['iv', 'V'], 'description': '弗里吉亚终止'},
}


def get_rhythm_pattern(sentiment: str, instrument: str, intensity: str) -> RhythmPattern:
    """
    获取节奏型

    Args:
        sentiment: 情绪 ('bright', 'tense', 'melancholy')
        instrument: 乐器 ('kick', 'snare', 'hihat')
        intensity: 强度 ('sparse', 'normal', 'busy', 'intense')

    Returns:
        节奏型
    """
    patterns = RHYTHM_PATTERNS.get(sentiment, RHYTHM_PATTERNS['bright'])
    instrument_patterns = patterns.get(instrument, patterns['kick'])

    # 根据强度选择
    intensity_map = {
        'sparse': 0,
        'normal': min(1, len(instrument_patterns) - 1),
        'busy': min(2, len(instrument_patterns) - 1),
        'intense': min(3, len(instrument_patterns) - 1)
    }
    idx = intensity_map.get(intensity, 0)
    idx = min(idx, len(instrument_patterns) - 1)

    return instrument_patterns[idx] if idx < len(instrument_patterns) else instrument_patterns[0]


def get_melodic_contour(sentiment: str, position: PhrasePosition) -> MelodicContour:
    """
    获取旋律轮廓

    Args:
        sentiment: 情绪
        position: 乐句位置

    Returns:
        旋律轮廓
    """
    contours = MELODIC_CONTOURS.get(sentiment, MELODIC_CONTOURS['bright'])

    # 根据位置选择
    if position == PhrasePosition.BEGINNING:
        # 开头选择上行或稳定
        return contours[2] if len(contours) > 2 else contours[0]
    elif position == PhrasePosition.ENDING:
        # 结尾选择下行或环绕
        return contours[-1] if len(contours) > 1 else contours[0]
    else:
        # 中间随机选择
        import random
        return random.choice(contours)


def get_chord_progression(sentiment: str, variant: int = 0) -> ChordProgression:
    """
    获取和弦进行

    Args:
        sentiment: 情绪
        variant: 变体索引

    Returns:
        和弦进行
    """
    progressions = CHORD_PROGRESSIONS.get(sentiment, CHORD_PROGRESSIONS['bright'])
    idx = variant % len(progressions)
    return progressions[idx]


def get_scale(key: str, mode: str) -> List[int]:
    """获取音阶"""
    if mode == 'major':
        return SCALES.get(f'{key}_major', SCALES['C_major'])
    elif mode == 'minor':
        return SCALES.get(f'{key}_minor', SCALES['C_minor'])
    elif mode == 'pentatonic':
        return SCALES.get(f'{key}_pentatonic', SCALES['C_pentatonic'])
    elif mode == 'phrygian':
        return SCALES.get('A_phrygian', SCALES['A_phrygian'])
    else:
        return SCALES['C_major']


def resolve_chord_symbol(symbol: str, key: str, mode: str) -> List[int]:
    """
    解析和弦符号为音高

    Args:
        symbol: 和弦符号 (如 'I', 'V', 'vi')
        key: 调性根音
        mode: 调式

    Returns:
        和弦音列表（根音开始的相对音高）
    """
    # 罗马数字到音阶度数的映射
    degree_map = {
        'I': 0, 'i': 0, 'bII': 1, 'II': 1, 'ii': 1, 'bIII': 2, 'III': 2, 'iii': 2,
        'IV': 3, 'iv': 3, 'bV': 4, 'V': 4, 'v': 4, 'bVI': 5, 'VI': 5, 'vi': 5,
        'bVII': 6, 'VII': 6, 'vii': 6
    }

    # 获取音阶
    scale_pitches = get_scale(key, mode)
    degree = degree_map.get(symbol, 0)

    if degree >= len(scale_pitches):
        degree = degree % 7

    root = scale_pitches[degree]

    # 确定和弦类型
    is_minor = symbol.islower() and 'VII' not in symbol and 'III' not in symbol
    is_diminished = 'vii' in symbol.lower()
    is_augmented = '+' in symbol

    if is_diminished:
        chord_pitches = [root, root + 3, root + 6]
    elif is_augmented:
        chord_pitches = [root, root + 4, root + 8]
    elif is_minor:
        chord_pitches = [root, root + 3, root + 7]
    else:
        chord_pitches = [root, root + 4, root + 7]

    # 七和弦
    if '7' in symbol:
        if is_minor or symbol == 'V7':
            chord_pitches.append(root + 10)  # 小七度
        else:
            chord_pitches.append(root + 11)  # 大七度

    return chord_pitches
