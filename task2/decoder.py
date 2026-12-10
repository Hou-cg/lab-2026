# decoder.py
# 姓名：侯程罡    学号：202600192
# 程序简介：把 OKTI 文本格式的图片解码回像素，并输出成 PPM（P6 二进制）文件。
#           同时支持两种 OKTI 写法：
#             ① 基础格式：每段编码占一行；
#             ② A+ 格式：所有编码连成一行（无换行），靠首字符判断长度来切开。
#           输出文件名 = 原文件名（去掉扩展名）+ "_decoded.ppm"。
#           遇到非法文件时会打印一条说明信息，然后结束程序（共处理 7 类错误）。

import os  # 用于取出文件名、拼接路径
import re  # 用于检查编码里的字符是不是十六进制数字
import sys  # 用于读取命令行参数

# ===== 常量（永不改变的值，放成常量可以避免"魔术数字"）=====
MAGIC_TOKEN = "okti"  # OKTI 文件第 1 行固定的内容
PPM_MAGIC_NUMBER = b"P6"  # PPM 二进制格式的标识，写在输出文件的开头
MAX_COLOR_VALUE = 255  # 每个颜色分量的最大值，写进 PPM 头部
COLOR_COMPONENT_COUNT = 3  # 每个像素由红、绿、蓝 3 个分量组成
DIFFERENCE_BIAS = 8  # 差值编码的偏移量：写出来的数字减 8 才是真实差值
MAX_SHORT_INDEX = 15  # 小写 i 只表示 0~15 的下标
MAX_COLOR_TABLE_SIZE = 256  # 颜色表最多保存 256 种颜色
INITIAL_COLOR = (0, 0, 0)  # 颜色表的初始内容与"上一个像素"的初始值：纯黑
OUTPUT_SUFFIX = "_decoded.ppm"  # 输出文件名要加的后缀
FULL_PIXEL_CHAR = "p"  # 完整 RGB 像素的标记字符
DIFFERENCE_CHAR = "d"  # 差值编码的标记字符
SHORT_RUN_CHAR = "r"  # 短 run 的标记字符
LONG_RUN_CHAR = "R"  # 长 run 的标记字符
SHORT_INDEX_CHAR = "i"  # 短索引的标记字符
LONG_INDEX_CHAR = "I"  # 长索引的标记字符
LEGAL_TOKEN_TYPES = (  # 所有合法的像素类型标记（用于检查非法类型）
    FULL_PIXEL_CHAR,  # p
    DIFFERENCE_CHAR,  # d
    SHORT_RUN_CHAR,  # r
    LONG_RUN_CHAR,  # R
    SHORT_INDEX_CHAR,  # i
    LONG_INDEX_CHAR,  # I
)
# 每种标记后面应该跟几位十六进制数字（用于检查编码格式是否合法）
TOKEN_HEX_DIGITS = {
    FULL_PIXEL_CHAR: 6,  # p + 6 位
    DIFFERENCE_CHAR: 3,  # d + 3 位
    SHORT_RUN_CHAR: 1,  # r + 1 位
    LONG_RUN_CHAR: 2,  # R + 2 位
    SHORT_INDEX_CHAR: 1,  # i + 1 位
    LONG_INDEX_CHAR: 2,  # I + 2 位
}
HEX_DIGIT_PATTERN = re.compile(r"[0-9a-fA-F]+\Z")  # 整串都必须是十六进制数字


def fail(message):
    """打印一条错误信息并结束程序。

    参数 message：要显示给用户的错误说明。
    返回：这个函数不会返回（结束整个程序）。
    """
    print(message)  # 先打印错误说明
    sys.exit(1)  # 用非零状态码退出，表示程序是异常结束的


def check_token_type(line, token):
    """检查一段编码的类型字符是否合法，不合法就报错并结束程序。

    参数 line：这一行内容（用于在错误信息里原样显示）。
    参数 token：这一行去掉两端空白后的编码字符串。
    返回：None（检查通过时什么都不返回）。
    """
    kind = token[0]  # 首字符就是像素类型
    if kind not in LEGAL_TOKEN_TYPES:  # 不在 p/d/r/R/i/I 这六种之内
        fail("错误：第 " + str(line) + " 行出现了非法的像素类型 "
             + repr(kind) + "，该行内容是：" + repr(token))  # 报出类型、行号和这一行的内容


def check_token_format(line_number, token):
    """检查编码的位数和十六进制数字是否合法（错误处理 5：编码格式非法）。

    参数 line_number：行号（从 1 开始数），用于在错误信息里定位。
    参数 token：这一行去掉两端空白后的编码字符串。
    返回：None（检查通过时什么都不返回）。
    """
    kind = token[0]  # 首字符已经由 check_token_type 检查过
    expected = TOKEN_HEX_DIGITS[kind]  # 这种标记应该跟几位十六进制数字
    digits = token[1:]  # 标记后面的部分
    if len(digits) != expected:  # 位数不对（例如把 pff0000 写成 pff）
        fail("错误：第 " + str(line_number) + " 行的编码 " + repr(token)
             + " 位数不对，类型 " + repr(kind) + " 后面应该跟 "
             + str(expected) + " 位十六进制数字，实际是 " + str(len(digits)) + " 位。")
    if not HEX_DIGIT_PATTERN.match(digits):  # 混进了 g、z、空格等非十六进制字符
        fail("错误：第 " + str(line_number) + " 行的编码 " + repr(token)
             + " 含有非十六进制字符。")


def is_well_formed(token):
    """判断一段字符串是不是"格式正确"的编码（只看类型和位数，不看语义是否成立）。

    参数 token：待检查的字符串。
    返回：True / False。
    """
    if not token or token[0] not in TOKEN_HEX_DIGITS:  # 空串，或首字符不是六种类型之一
        return False
    if len(token) - 1 != TOKEN_HEX_DIGITS[token[0]]:  # 位数不对（例如 p 后面不是 6 位）
        return False
    return bool(HEX_DIGIT_PATTERN.match(token[1:]))  # 后面必须全是十六进制数字


def split_compact_tokens(text):
    """把"没有换行"的连续编码切成 token 列表（A+ 格式）。

    每段编码的长度由首字符唯一决定（p=7、d=4、r/i=2、R/I=3 个字符），
    所以不需要分隔符也能切开。切不动时返回 None。

    参数 text：头部之后的全部内容；其中的空白字符会被忽略。
    返回：token 列表，或者 None（说明不是合法的无换行文件）。
    """
    characters = "".join(text.split())  # 去掉所有空白（换行、空格、制表符）
    if not characters:
        return None

    tokens = []  # 切出来的编码
    position = 0  # 当前切到第几个字符
    while position < len(characters):
        kind = characters[position]  # 这一段的首字符
        if kind not in TOKEN_HEX_DIGITS:  # 遇到不认识的类型字符
            return None
        length = 1 + TOKEN_HEX_DIGITS[kind]  # 这一段一共多少字符
        token = characters[position:position + length]  # 切下这一段
        if not is_well_formed(token):  # 长度不够或混进非十六进制字符
            return None
        tokens.append(token)
        position = position + length  # 移到下一段
    return tokens


def detect_compact_tokens(body_lines):
    """判断头部之后的内容是不是无换行格式；是就返回 token 列表，不是返回 None。

    判断依据：如果按行切开的每一段都"格式正确"，说明是基础格式；
    否则尝试按长度切开，能切开就认定是无换行格式。
    这样"某一行里挤了两个编码"这种畸形文件也能被正确切开，而不是直接报错。

    参数 body_lines：头部之后的所有行。
    返回：token 列表（无换行格式）或 None（按基础格式处理）。
    """
    per_line = [line.strip() for line in body_lines if line.strip()]
    if per_line and all(is_well_formed(token) for token in per_line):
        return None  # 每行都是一个合法编码 —— 基础格式
    return split_compact_tokens("".join(body_lines))


def consume_token(token, pixels, color_table, previous):
    """解码一段编码，把像素追加进结果，并维护颜色表和"上一个像素"。

    参数 token：一段编码。
    参数 pixels：像素列表，解出的像素直接追加进来。
    参数 color_table：颜色表（会被就地修改）。
    参数 previous：上一个像素。
    返回：这段编码解出的颜色（它将成为下一段的"上一个像素"）。
    """
    color, copies = decode_token(token, previous, color_table)  # 解出颜色和这段代表几个像素
    for _ in range(copies):  # 这段编码代表 copies 个颜色相同的像素
        pixels.append(color)
    if color not in color_table:  # 新颜色要插到颜色表最前面
        if len(color_table) >= MAX_COLOR_TABLE_SIZE:  # 再插就会超过 256 项
            color_table.pop()  # 先丢掉最后一项（最久没出现的颜色）
        color_table.insert(0, color)  # 插到表头
    return color  # 成为下一段的"上一个像素"


def read_okti_header(lines, start_index):
    """读取 OKTI 文件的头部（第 1 行 okti 与第 2 行的宽度和高度）。

    参数 lines：整个文件按行切好的列表。
    参数 start_index：从第几行开始读（通常是 0）。
    返回：一个二元组（图片信息字典, 像素编码开始的下一行下标）。
    """
    if lines[start_index] != MAGIC_TOKEN:  # 第 1 行必须是 okti
        fail("错误：这个文件不是 OKTI 文件，它的第 1 行是 "
             + repr(lines[start_index]) + "，而期望的是 " + repr(MAGIC_TOKEN) + "。")  # 显示实际读到的内容

    width_text, height_text = lines[start_index + 1].split()  # 第 2 行用空白隔开宽度和高度
    width = int(width_text)  # 转成整数
    height = int(height_text)  # 转成整数

    if width <= 0 or height <= 0:  # 宽度或高度不是正整数就说明尺寸非法
        fail("错误：图片尺寸非法，宽 = " + str(width) + "，高 = " + str(height)
             + "，两者都必须是大于 0 的正整数。")  # 报出实际读到的尺寸

    return {"width": width, "height": height}, start_index + 2  # 返回图片信息和编码起始行号


def read_okti_pixels(path):
    """读取一个 OKTI 文件并解出全部像素。

    参数 path：要读取的 .okti 文件路径。
    返回：一个字典，含 width（宽）、height（高）和 pixels（像素列表，
          每个像素是 (红, 绿, 蓝) 三个 0~255 的整数）。
    """
    if not os.path.exists(path):  # 先检查文件是否存在（错误处理 1）
        fail("错误：找不到文件 " + repr(path) + "，请检查文件名和路径是否正确。")  # 信息里带上文件名

    try:  # 打开文件也可能因为其他原因失败（例如没有读取权限）
        with open(path, "r", encoding="ascii") as okti_file:  # OKTI 是纯文本文件，用文本方式读
            lines = [line.rstrip("\n") for line in okti_file]  # 逐行读入并去掉行尾换行
    except UnicodeDecodeError:  # 文件里混进了中文标点等非 ASCII 字符
        fail("错误：文件 " + repr(path) + " 含有非 ASCII 字符，"
             "OKTI 编码只允许 0-9、a-f 和 p/d/r/R/i/I 这些字符。")
    except OSError:  # 文件存在却打不开
        fail("错误：文件 " + repr(path) + " 存在，但无法打开读取。")  # 同样报出文件名

    if len(lines) < 3:  # 至少要 3 行：okti、宽 高、一段像素编码（错误处理 2）
        fail("错误：文件 " + repr(path) + " 内容不完整（为空或缺少头部），"
             "至少需要 3 行：第一行 okti、第二行 宽 高、之后是像素编码。")

    image, next_line = read_okti_header(lines, 0)  # 先读头部两行
    pixels = []  # 用来按顺序存放解出来的像素
    color_table = [INITIAL_COLOR]  # 颜色表，按 OKTI 规定初始只含纯黑
    previous = INITIAL_COLOR  # "上一个像素"，按 OKTI 规定初始为纯黑
    wanted = image["width"] * image["height"]  # 一共需要多少个像素

    body_lines = lines[next_line:]  # 头部之后的内容
    compact_tokens = detect_compact_tokens(body_lines)  # 先判断是不是 A+ 的无换行格式

    if compact_tokens is not None:  # 无换行格式：已经切成 token 列表，逐段解码
        for token in compact_tokens:
            previous = consume_token(token, pixels, color_table, previous)
    else:  # 基础格式：一行一段，出错时能报出具体行号
        line_number = next_line  # 从编码第一行开始
        while line_number < len(lines):
            token = lines[line_number].strip()  # 取出这一行的编码（去掉两端空白）
            if token:  # 跳过空行（允许文件里有空行）
                check_token_type(line_number + 1, token)  # 错误处理 4：类型是否合法
                check_token_format(line_number + 1, token)  # 错误处理 5：位数与十六进制字符
                previous = consume_token(token, pixels, color_table, previous)
            line_number = line_number + 1  # 处理下一行

    # 解码结束前必须核对像素总数：编码有缺漏时不能静默输出一张缺像素的图。
    if len(pixels) != wanted:  # 宽 × 高 应该正好等于解出的像素个数
        fail("错误：像素数量与文件头部不一致，宽 × 高 = " + str(wanted)
             + "，实际解出 " + str(len(pixels)) + " 个像素。")

    image["pixels"] = pixels  # 把解出来的像素存进结果
    return image  # 返回图片数据


def decode_token(token, previous, color_table):
    """解码一段 OKTI 编码，算出它代表的颜色和像素个数。

    参数 token：一段编码字符串，例如 pff0000、d08f、r5、R20、i0、I11。
    参数 previous：上一个像素，形如 (红, 绿, 蓝)。
    参数 color_table：颜色表（列表），最新的颜色在最前面。
    返回：一个二元组（这段编码表示的颜色, 这段编码表示几个像素）。
    """
    kind = token[0]  # 首字符决定这段编码的类型

    if kind == FULL_PIXEL_CHAR:  # 完整 RGB：p + 6 位十六进制
        red = int(token[1:3], 16)  # 前两位是红
        green = int(token[3:5], 16)  # 中间两位是绿
        blue = int(token[5:7], 16)  # 最后两位是蓝
        return (red, green, blue), 1  # 表示 1 个像素

    if kind == DIFFERENCE_CHAR:  # 差值：d + 3 位十六进制，每位减 8 得到真实差值
        red_difference = int(token[1], 16) - DIFFERENCE_BIAS  # 红差
        green_difference = int(token[2], 16) - DIFFERENCE_BIAS  # 绿差
        blue_difference = int(token[3], 16) - DIFFERENCE_BIAS  # 蓝差
        red = previous[0] + red_difference  # 上一个像素的红加差值
        green = previous[1] + green_difference  # 绿同理
        blue = previous[2] + blue_difference  # 蓝同理
        for channel in (red, green, blue):  # 差值可能把某个通道推出 0~255
            if channel < 0 or channel > MAX_COLOR_VALUE:
                fail("错误：差值编码 " + repr(token) + " 还原出的颜色 ("
                     + str(red) + ", " + str(green) + ", " + str(blue)
                     + ") 超出 0~255 范围。")
        return (red, green, blue), 1  # 表示 1 个像素

    if kind == SHORT_RUN_CHAR or kind == LONG_RUN_CHAR:  # run：r/R 表示再复制 N 个上一个像素
        copies = int(token[1:], 16)  # 后面的十六进制数字就是"再复制几个"
        return previous, copies  # 颜色等于上一个像素，个数就是 N

    if kind == SHORT_INDEX_CHAR or kind == LONG_INDEX_CHAR:  # 颜色表索引：i/I + 下标
        position = int(token[1:], 16)  # 下标是十六进制的
        if position >= len(color_table):  # 引用了颜色表里还不存在的项
            fail("错误：编码 " + repr(token) + " 引用了颜色表第 " + str(position)
                 + " 项，但当前颜色表只有 " + str(len(color_table)) + " 项。")
        return color_table[position], 1  # 从颜色表里取出对应颜色，表示 1 个像素

    raise ValueError("无法识别的编码：" + token)  # 合法文件里不该走到这里


def output_path_for(input_path):
    """根据输入的 .okti 路径算出输出 .ppm 的路径。

    参数 input_path：输入的 .okti 文件路径。
    返回：输出文件的路径（与原文件同目录，文件名去掉扩展名后加 _decoded.ppm）。
    """
    directory = os.path.dirname(os.path.abspath(input_path))  # 取输入文件所在目录
    file_name = os.path.basename(input_path)  # 取文件名（含扩展名）
    base_name = os.path.splitext(file_name)[0]  # 去掉扩展名，只留主名
    return os.path.join(directory, base_name + OUTPUT_SUFFIX)  # 拼出输出路径


def write_ppm(image, path):
    """把像素写成 PPM（P6 二进制）文件。

    参数 image：含 width、height、pixels 的图片字典。
    参数 path：要写入的 .ppm 文件路径。
    返回：None（这个函数只负责写文件）。
    """
    header = b"%s\n%d %d\n%d\n" % (  # PPM 头部：标识、宽、高、颜色最大值
        PPM_MAGIC_NUMBER,  # P6
        image["width"],  # 宽度
        image["height"],  # 高度
        MAX_COLOR_VALUE)  # 255

    pixel_bytes = bytearray()  # 用来逐个堆放像素字节
    for red, green, blue in image["pixels"]:  # 按顺序取出每个像素
        pixel_bytes.append(red)  # 红
        pixel_bytes.append(green)  # 绿
        pixel_bytes.append(blue)  # 蓝

    with open(path, "wb") as ppm_file:  # 以二进制方式写入，因为像素不是文字
        ppm_file.write(header)  # 先写头部
        ppm_file.write(pixel_bytes)  # 再写像素数据


def main():
    """主程序：从命令行或用户输入取得文件名，解码并写出 PPM 文件。

    参数：无（输入文件名来自命令行参数或用户输入）。
    返回：None。
    """
    if len(sys.argv) == 2:  # 命令行恰好给了 1 个参数
        input_path = sys.argv[1]  # 就用它当要解码的 OKTI 文件名
    elif len(sys.argv) == 1:  # 没有给任何命令行参数
        input_path = input("请输入要解码的 OKTI 文件名：")  # 用 input 函数问用户要文件名
    else:  # 给了 2 个或更多参数
        print("错误：命令行参数太多，最多只能给一个 OKTI 文件名。")
        sys.exit(1)  # 结束程序，并用非零状态码表示是异常结束

    image = read_okti_pixels(input_path)  # 读入并解码
    print("解码完成：%d x %d，共 %d 个像素" % (
        image["width"], image["height"], len(image["pixels"])))  # 报告结果

    output_path = output_path_for(input_path)  # 算出输出文件名
    write_ppm(image, output_path)  # 写出 PPM 文件
    print("已写入：" + output_path)  # 提示输出位置


if __name__ == "__main__":  # 只有直接运行本文件时才执行，被 import 时不会自动跑
    main()  # 程序入口：调用 main 函数开始运行
