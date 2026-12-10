# test_roundtrip.py
# 姓名：侯程罡    学号：202600192
# 程序简介：encoder.py / decoder.py 的自动测试，不依赖课程数据包。
#
# 做三件事：
#   1. 自己生成一组覆盖 p、d、r/R、i/I 六种写法的 PPM 图片，
#      逐张执行「编码 → 解码 → 逐像素比对」，并做总数核验；
#   2. 每张图都用两种格式各跑一遍（每行一个 / A+ 无换行），比较体积并确认都能还原；
#   3. 构造 10 种非法输入，确认解码器给出可读提示（而不是抛异常堆栈）。
#
# 用法：
#   python test_roundtrip.py            # 测试结束后删除临时文件
#   python test_roundtrip.py --keep     # 保留 _test_tmp 目录里的中间文件
#
# 说明：编码器的输出文件名按作业要求固定为 output.okti（写在 encoder.py 同目录），
#       所以本测试串行执行，并在结束时清理该文件。

import random  # 生成随机噪声图
import subprocess  # 调用 encoder.py 和 decoder.py
import sys  # 取当前解释器路径、读命令行参数
from pathlib import Path  # 拼路径、清目录

BASE_DIR = Path(__file__).resolve().parent  # 本脚本所在目录（task2/）
ENCODER = BASE_DIR / "encoder.py"  # 编码器
DECODER = BASE_DIR / "decoder.py"  # 解码器
OKTI_PATH = BASE_DIR / "output.okti"  # 编码器固定的输出文件（基础格式）
COMPACT_OKTI_PATH = BASE_DIR / "output_compact.okti"  # 无换行格式的输出文件
WORK_DIR = BASE_DIR / "_test_tmp"  # 测试用临时目录


# ===== PPM 读写 =====

def write_ppm(path, width, height, pixels):
    """写一个 P6 二进制 PPM 文件。

    参数 path：输出路径。
    参数 width/height：宽、高。
    参数 pixels：字节串，长度必须是 width × height × 3。
    返回：None。
    """
    header = b"P6\n%d %d\n255\n" % (width, height)
    path.write_bytes(header + bytes(pixels))


def read_ppm_pixels(path):
    """读 PPM 文件，返回（宽, 高, 像素字节串），只取像素部分用于比对。

    参数 path：PPM 文件路径。
    返回：二元组（(宽, 高), 像素字节串）。
    """
    data = path.read_bytes()
    fields = []  # 依次收集 magic、宽、高、最大值
    position = 0

    while len(fields) < 4:  # PPM 头部一共 4 个字段
        while position < len(data) and data[position] in b" \t\r\n":  # 跳过字段间空白
            position = position + 1
        start = position
        while position < len(data) and data[position] not in b" \t\r\n":  # 读一个字段
            position = position + 1
        fields.append(data[start:position])

    width = int(fields[1])
    height = int(fields[2])
    pixels = data[position + 1:]  # 头部之后的一个字节起就是像素
    return (width, height), pixels


# ===== 测试图片生成 =====

def solid_pixels(width, height, color):
    """整张图都是同一种颜色（用来触发长重复 R）。"""
    return bytes(color) * (width * height)


def gradient_pixels(width, height):
    """横向缓慢渐变（相邻像素差在 ±8 内，用来触发 d）。"""
    values = bytearray()
    for y in range(height):
        for x in range(width):
            values.extend((100 + x % 16, 100 + y % 16, 128))
    return bytes(values)


def palette_pixels(width, height):
    """只用少量固定颜色（用来触发颜色表索引 i/I）。"""
    palette = [(11, 22, 33), (200, 30, 60), (5, 160, 90)]
    values = bytearray()
    for index in range(width * height):
        values.extend(palette[index % len(palette)])
    return bytes(values)


def noise_pixels(width, height, seed=2026):
    """随机噪声（相邻像素差很大，只能大量使用 p）。"""
    rng = random.Random(seed)
    return bytes(rng.randrange(256) for _ in range(width * height * 3))


def photo_like_pixels(width, height):
    """模拟照片：平滑渐变 + 少量噪点，混合触发四种写法。"""
    rng = random.Random(7)
    values = bytearray()
    for y in range(height):
        for x in range(width):
            base = (x * 2 + y) % 256
            jitter = rng.randrange(-2, 3)  # 小扰动，差值仍在 ±8 内
            values.extend((
                max(0, min(255, base + jitter)),
                max(0, min(255, 200 - y)),
                max(0, min(255, 60 + x)),
            ))
    return bytes(values)


def build_cases():
    """构造测试用例列表，覆盖每一种标记。"""
    return [
        {"name": "tiny_2x2_black", "width": 2, "height": 2,
         "pixels": solid_pixels(2, 2, (0, 0, 0)), "note": "全黑，命中初始颜色表 i0"},
        {"name": "single_1x1", "width": 1, "height": 1,
         "pixels": solid_pixels(1, 1, (255, 0, 0)), "note": "最小尺寸"},
        {"name": "runs_long_64x16", "width": 64, "height": 16,
         "pixels": solid_pixels(64, 16, (0, 0, 255)), "note": "1024 个同色像素，触发 R255 拆分"},
        {"name": "runs_short_8x16", "width": 8, "height": 16,
         "pixels": solid_pixels(8, 16, (7, 7, 7)), "note": "短重复，触发小写 r"},
        {"name": "differences_12x10", "width": 12, "height": 10,
         "pixels": gradient_pixels(12, 10), "note": "缓慢渐变，触发 d"},
        {"name": "indices_256x256", "width": 256, "height": 256,
         "pixels": palette_pixels(256, 256), "note": "三种颜色循环，触发 i/I"},
        {"name": "noise_32x32", "width": 32, "height": 32,
         "pixels": noise_pixels(32, 32), "note": "随机噪声，几乎全是 p（最坏情况）"},
        {"name": "photo_like_256x256", "width": 256, "height": 256,
         "pixels": photo_like_pixels(256, 256), "note": "模拟照片，四种写法混合"},
    ]


# ===== 运行外部脚本 =====

def run_script(script, arguments, log_path):
    """用当前解释器运行一个脚本，输出重定向到文件（不用管道）。

    参数 script：要运行的 .py 路径。
    参数 arguments：参数列表，例如 [图片路径] 或 [图片路径, "--compact"]。
    参数 log_path：stdout 与 stderr 写到这里。
    返回：二元组（返回码, 输出文本）。
    """
    with open(log_path, "w", encoding="utf-8") as log_file:
        completed = subprocess.run(
            [sys.executable, str(script)] + [str(item) for item in arguments],
            stdout=log_file,
            stderr=subprocess.STDOUT,
            timeout=600,
        )
    text = log_path.read_text(encoding="utf-8", errors="replace")
    return completed.returncode, text


def parse_okti(path):
    """读 .okti 文件，统计每种标记的次数、r/R 覆盖的像素数和文件字节数。

    参数 path：.okti 文件路径。
    返回：字典，含 counts（各标记次数）、run_pixels（r/R 数字之和）、
          total_pixels（按语义算出的像素总数）、bytes（文件字节数）。
    """
    raw = path.read_bytes()
    lines = raw.decode("ascii").split("\n")
    tokens = [line for line in lines[2:] if line]  # 前两行是头部

    counts = {"p": 0, "d": 0, "r": 0, "R": 0, "i": 0, "I": 0}
    run_pixels = 0
    for token in tokens:
        counts[token[0]] = counts[token[0]] + 1
        if token[0] in "rR":
            run_pixels = run_pixels + int(token[1:], 16)

    total_pixels = counts["p"] + counts["d"] + counts["i"] + counts["I"] + run_pixels
    return {
        "counts": counts,
        "run_pixels": run_pixels,
        "total_pixels": total_pixels,
        "bytes": len(raw),
        "lines": len(tokens),
    }


def run_one_case(case):
    """跑一个正常用例：基础格式与 A+ 无换行格式各编码一次，分别解码、逐像素比对。

    参数 case：build_cases() 里的一项。
    返回：结果字典，两个格式都通过才算这一项通过。
    """
    name = case["name"]
    width = case["width"]
    height = case["height"]
    pixels = case["pixels"]
    source = WORK_DIR / (name + ".ppm")
    write_ppm(source, width, height, pixels)
    expected_pixels = width * height

    measured = {}
    for compact in (False, True):  # 两种写法都要验证
        mode = "compact" if compact else "perline"
        arguments = [source] + (["--compact"] if compact else [])
        code, text = run_script(ENCODER, arguments, WORK_DIR / (name + "_" + mode + "_encode.log"))
        if code != 0:
            return {"name": name, "note": case["note"], "ok": False,
                    "detail": mode + " 编码失败：" + text.strip().splitlines()[-1]}

        okti_file = COMPACT_OKTI_PATH if compact else OKTI_PATH  # 两种格式输出到不同文件
        # 无换行格式整份文件只有一行，按行统计标记没有意义；
        # 它与基础格式的编码序列完全相同，所以标记统计只在基础格式上做。
        stats = None if compact else parse_okti(okti_file)
        size = okti_file.stat().st_size
        decoded = okti_file.with_name(okti_file.stem + "_decoded.ppm")  # 解码器输出名
        code, text = run_script(DECODER, [okti_file], WORK_DIR / (name + "_" + mode + "_decode.log"))
        if code != 0:
            return {"name": name, "note": case["note"], "ok": False,
                    "detail": mode + " 解码失败：" + text.strip().splitlines()[-1]}

        (out_width, out_height), out_pixels = read_ppm_pixels(decoded)
        diff = sum(1 for a, b in zip(pixels, out_pixels) if a != b)
        diff = diff + abs(len(pixels) - len(out_pixels))
        measured[mode] = {
            "stats": stats,
            "bytes": size,
            "diff": diff,
            "size_ok": (out_width, out_height) == (width, height),
        }

    perline = measured["perline"]
    compact_result = measured["compact"]
    count_ok = perline["stats"]["total_pixels"] == expected_pixels
    saving = 0.0
    if perline["bytes"]:
        saving = (perline["bytes"] - compact_result["bytes"]) / perline["bytes"]

    return {
        "name": name,
        "note": case["note"],
        "ok": (count_ok and perline["diff"] == 0 and compact_result["diff"] == 0
               and perline["size_ok"] and compact_result["size_ok"]),
        "detail": "" if (count_ok and perline["diff"] == 0 and compact_result["diff"] == 0)
                  else "总数或像素不一致（基础 %d / 无换行 %d）"
                       % (perline["diff"], compact_result["diff"]),
        "width": width,
        "height": height,
        "count_ok": count_ok,
        "count": perline["stats"]["total_pixels"],
        "expected": expected_pixels,
        "diff": perline["diff"],
        "compact_diff": compact_result["diff"],
        "counts": perline["stats"]["counts"],
        "run_pixels": perline["stats"]["run_pixels"],
        "bytes": perline["bytes"],
        "compact_bytes": compact_result["bytes"],
        "saving": saving,
    }


def build_bad_okti_cases():
    """构造非法 .okti 用例，验证解码器的错误提示。"""
    return [
        {"name": "首行不是 okti", "filename": "bad_magic.okti",
         "content": "hello\n2 2\npff0000\n", "expect": "不是 OKTI 文件"},
        {"name": "尺寸非法", "filename": "bad_size.okti",
         "content": "okti\n0 2\npff0000\n", "expect": "尺寸非法"},
        {"name": "非法像素类型", "filename": "bad_type.okti",
         "content": "okti\n1 1\nx0\n", "expect": "非法的像素类型"},
        {"name": "位数不足", "filename": "bad_length.okti",
         "content": "okti\n1 1\npff000\n", "expect": "位数不对"},
        {"name": "非十六进制字符", "filename": "bad_hex.okti",
         "content": "okti\n1 1\npzz0000\n", "expect": "非十六进制字符"},
        {"name": "颜色表索引越界", "filename": "bad_index.okti",
         "content": "okti\n1 1\ni1\n", "expect": "颜色表"},
        {"name": "差值超出颜色范围", "filename": "bad_diff.okti",
         "content": "okti\n1 1\nd0ff\n", "expect": "超出 0~255"},
        {"name": "像素数量不足", "filename": "bad_short.okti",
         "content": "okti\n2 2\npff0000\n", "expect": "像素数量"},
        {"name": "空文件", "filename": "bad_empty.okti",
         "content": "", "expect": "内容不完整"},
    ]


def run_bad_cases():
    """逐个跑非法用例，返回结果列表。"""
    results = []
    for case in build_bad_okti_cases():
        path = WORK_DIR / case["filename"]
        path.write_text(case["content"], encoding="ascii")
        code, text = run_script(DECODER, [path], WORK_DIR / (case["filename"] + ".log"))
        crashed = "Traceback" in text  # 有没有抛异常堆栈
        expect_hit = case["expect"] in text
        results.append({
            "name": case["name"],
            "exit": code,
            "expect_hit": expect_hit,
            "crashed": crashed,
            "first_line": text.strip().splitlines()[0] if text.strip() else "(无输出)",
        })

    missing = WORK_DIR / "not_exists.okti"
    code, text = run_script(DECODER, [missing], WORK_DIR / "missing.log")
    results.append({
        "name": "文件不存在",
        "exit": code,
        "expect_hit": "找不到文件" in text,
        "crashed": "Traceback" in text,
        "first_line": text.strip().splitlines()[0] if text.strip() else "(无输出)",
    })
    return results


def main():
    """主流程：跑正常用例和非法用例，打印表格。"""
    keep = "--keep" in sys.argv[1:]
    WORK_DIR.mkdir(exist_ok=True)

    print("=" * 96)
    print("encoder.py / decoder.py 往返测试（合成图片，不依赖课程数据包）")
    print("=" * 96)

    rows = []
    for case in build_cases():  # 串行执行：编码器输出文件名是固定的
        row = run_one_case(case)
        rows.append(row)
        status = "通过" if row["ok"] else "失败"
        if row["ok"]:
            print("  [%s] %-22s %4d x %-4d %s" % (
                status, row["name"], case["width"], case["height"], row["note"]))
        else:
            print("  [%s] %-22s %s" % (status, row["name"], row.get("detail", "")))

    print()
    print("-" * 108)
    print("| 测试图 | 尺寸 | p | d | i | I | r | R | 总数核验 | 每行一个 | 无换行 | 省下 | 差异(两种) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")

    all_ok = True
    for row in rows:
        if not row["ok"]:
            all_ok = False
            continue
        counts = row["counts"]
        print("| %s | %d×%d | %d | %d | %d | %d | %d | %d | %d = %d | %d | %d | %.1f%% | %d / %d |" % (
            row["name"], row["width"], row["height"],
            counts["p"], counts["d"], counts["i"], counts["I"], counts["r"], counts["R"],
            row["count"], row["expected"], row["bytes"], row["compact_bytes"],
            row["saving"] * 100, row["diff"], row["compact_diff"]))

    print()
    print("-" * 96)
    bad_rows = run_bad_cases()
    print("非法输入测试：")
    for row in bad_rows:
        ok = row["exit"] != 0 and row["expect_hit"] and not row["crashed"]
        if not ok:
            all_ok = False
        print("  [%s] %-16s exit=%d  提示命中=%s  异常堆栈=%s  | %s" % (
            "通过" if ok else "失败", row["name"], row["exit"],
            row["expect_hit"], row["crashed"], row["first_line"]))

    print()
    print("=" * 96)
    passed = sum(1 for row in rows if row["ok"])
    bad_passed = sum(1 for row in bad_rows
                     if row["exit"] != 0 and row["expect_hit"] and not row["crashed"])
    print("正常用例 %d/%d 通过（基础格式 + A+ 无换行格式各一次）；非法用例 %d/%d 通过" % (
        passed, len(rows), bad_passed, len(bad_rows)))
    print("=" * 96)

    for path in (OKTI_PATH, COMPACT_OKTI_PATH):  # 清理编码器的两个固定输出
        path.unlink(missing_ok=True)
        path.with_name(path.stem + "_decoded.ppm").unlink(missing_ok=True)
    if not keep:
        for item in WORK_DIR.glob("*"):
            item.unlink(missing_ok=True)
        WORK_DIR.rmdir()
    else:
        print("中间文件保留在：" + str(WORK_DIR))

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
