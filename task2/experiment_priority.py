# experiment_priority.py
# 姓名：侯程罡    学号：202600192
# 程序简介：对照实验——把编码优先级从 r → i → d → p 改成 r → d → i → p，
#           看文件体积变化多少。用来回答"优先级顺序如果换一下会怎样"。
#
# 结论方向：两种顺序解出来的像素完全一样（解码器按首字符判断类型，不依赖顺序），
#           但 i（2~3 字符）比 d（4 字符）短，所以 i 优先严格更省。
#
# 用法：
#   python experiment_priority.py                 # 用内置合成图（256×256 模拟照片）
#   python experiment_priority.py 图片.ppm        # 用指定的 PPM 图片
#
# 说明：课程数据包里的 DelicateArch.ppm 等图片没有随仓库提交，
#       所以默认用脚本自己生成的合成图；换成真实照片时结论方向应当一致（i 优先更省）。

import sys  # 读命令行参数
import tempfile  # 临时目录，避免往项目目录写中间文件
from pathlib import Path  # 拼路径

import encoder  # 直接调用编码器里的函数（本文件没有副作用，可安全 import）
from test_roundtrip import photo_like_pixels, write_ppm  # 复用合成图生成函数

DEFAULT_WIDTH = 256  # 合成图默认宽
DEFAULT_HEIGHT = 256  # 合成图默认高


def measure(pixels, width, height, index_before_difference):
    """按指定优先级编码，统计 token 数与文件字节数。

    参数 pixels：像素列表 [(r, g, b), ...]。
    参数 width/height：宽、高，用于计算头部长度。
    参数 index_before_difference：True = r→i→d→p；False = r→d→i→p。
    返回：字典，含 bytes（按 OKTI 规则算出的文件字节数）、tokens（编码段数）、
          counts（各标记次数）、chars（编码字符数）。
    """
    tokens = encoder.encode_pixels(pixels, index_before_difference=index_before_difference)
    chars = sum(len(token) for token in tokens)  # 所有编码字符数
    header = len("okti\n") + len(str(width)) + 1 + len(str(height)) + 1  # 两行头部
    newlines = len(tokens)  # 每个编码占一行，行尾一个 \n

    counts = {"p": 0, "d": 0, "r": 0, "R": 0, "i": 0, "I": 0}
    for token in tokens:
        counts[token[0]] = counts[token[0]] + 1

    return {
        "bytes": header + chars + newlines,
        "tokens": len(tokens),
        "chars": chars,
        "counts": counts,
    }


def load_pixels(source_path):
    """读一张 PPM；没有给路径时生成一张合成图。

    参数 source_path：PPM 路径，None 表示用合成图。
    返回：三元组（宽, 高, 像素列表），以及图片来源说明。
    """
    if source_path is None:
        width, height = DEFAULT_WIDTH, DEFAULT_HEIGHT
        raw = photo_like_pixels(width, height)
        pixels = [(raw[i], raw[i + 1], raw[i + 2]) for i in range(0, len(raw), 3)]
        return width, height, pixels, "内置合成图（256×256，模拟照片）"

    with tempfile.TemporaryDirectory() as temp_dir:  # 借临时目录写一份再读，复用 encoder.read_ppm
        image = encoder.read_ppm(str(source_path))
    return image["width"], image["height"], image["pixels"], str(source_path)


def main():
    """跑两种优先级各一次，打印对比表。"""
    source_path = sys.argv[1] if len(sys.argv) > 1 else None
    width, height, pixels, source_note = load_pixels(source_path)

    print("=" * 74)
    print("编码优先级对照实验")
    print("图片：" + source_note)
    print("尺寸：%d x %d，共 %d 个像素" % (width, height, len(pixels)))
    print("=" * 74)

    index_first = measure(pixels, width, height, True)  # 规定的 r → i → d → p
    difference_first = measure(pixels, width, height, False)  # 对照的 r → d → i → p

    print("%-16s %14s %14s" % ("方案", "r → i → d → p", "r → d → i → p"))
    print("-" * 74)
    print("%-16s %14d %14d" % ("文件字节数", index_first["bytes"], difference_first["bytes"]))
    print("%-16s %14d %14d" % ("编码段数", index_first["tokens"], difference_first["tokens"]))
    print("%-16s %14d %14d" % ("d 的次数", index_first["counts"]["d"], difference_first["counts"]["d"]))
    print("%-16s %14d %14d" % ("i 的次数", index_first["counts"]["i"], difference_first["counts"]["i"]))
    print("%-16s %14d %14d" % ("I 的次数", index_first["counts"]["I"], difference_first["counts"]["I"]))
    print("-" * 74)

    delta = difference_first["bytes"] - index_first["bytes"]
    percent = delta / index_first["bytes"] * 100
    print("改成 d 优先后：%+d 字节（%+.1f%%）" % (delta, percent))
    print()
    print("说明：两种顺序都能正确解码（每个 token 首字符自带类型），")
    print("      差异只来自 d 固定 4 个字符、而 i/I 只需 2~3 个字符。")
    print("      所以文件变大的那一侧，变大的是同一批像素的写法，不是像素本身。")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    sys.exit(main())
