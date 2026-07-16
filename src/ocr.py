"""
OCR 识别模块
================================
用 PaddleOCR 把发票图片转成文字。

PaddleOCR 是什么？
  百度开源的 OCR 工具，中文识别效果业界领先。
  本地运行，免费，不依赖云服务。

工作原理：
  图片(像素) → 检测(找到文字区域) → 识别(认出文字) → 输出文字

运行（测试）：
  python src/ocr.py
"""
from paddleocr import PaddleOCR
import os
import sys

# 让脚本能 import src 包
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class OCR:
    """OCR 识别器：封装 PaddleOCR，提供简洁接口"""

    def __init__(self, lang="ch"):
        """
        初始化 OCR 引擎。
        首次使用会自动下载模型（约几百 MB，存在用户目录，之后复用）。

        参数 lang: 语言，'ch' 表示中文（默认带英文）
        """
        print("⏳ 初始化 OCR 引擎（首次会下载模型，请稍等）...")
        # use_angle_cls=True：识别文字方向（发票可能歪着）
        # lang='ch'：中英文混合识别
        self.ocr = PaddleOCR(use_angle_cls=True, lang=lang)
        print("✅ OCR 引擎就绪\n")

    def recognize(self, image_path):
        """
        识别图片中的文字。

        参数 image_path: 图片路径
        返回: 所有文字拼成的字符串（方便后续 LLM 处理）
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图片不存在: {image_path}")

        print(f"🔍 正在识别: {image_path}")
        result = self.ocr.ocr(image_path, cls=True)

        # result 结构比较复杂，我们把识别出的文字逐行提取出来
        lines = []
        for idx in range(len(result)):
            res = result[idx]
            if res is None:
                continue
            for line in res:
                # line 格式: [坐标点列表, (文字, 置信度)]
                text = line[1][0]      # 文字内容
                confidence = line[1][1]  # 置信度（0-1）
                lines.append(text)

        full_text = "\n".join(lines)
        print(f"✅ 识别完成，共 {len(lines)} 行文字\n")
        return full_text


# ====== 测试代码 ======
if __name__ == "__main__":
    # 测试：如果有真实图片就识别图片，没有就用文字样本说明
    print("=" * 50)
    print("OCR 模块测试")
    print("=" * 50)

    samples_dir = os.path.join(os.path.dirname(__file__), "..", "data", "samples")

    # 找一张图片测试
    test_images = []
    for f in os.listdir(samples_dir):
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            test_images.append(os.path.join(samples_dir, f))

    if not test_images:
        print("\n⚠️ data/samples 目录下没有图片文件")
        print("   目前只有文字样本 sample_invoice_text.txt")
        print("   要测试真实 OCR，请放一张发票图片到 data/samples/")
        print("\n   不过没关系，我们先验证 OCR 引擎能正常初始化：")
        ocr = OCR()
        print("✅ 引擎初始化成功！放张图片进来就能识别。")
    else:
        ocr = OCR()
        for img in test_images[:1]:  # 只测第一张
            text = ocr.recognize(img)
            print("─── 识别结果 ───")
            print(text)
