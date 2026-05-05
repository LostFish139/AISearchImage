import os
import csv
import requests
from urllib.parse import urlparse
from pathlib import Path
import time
import random
import re

# === 配置项 ===
CSV_FILE = 'data.csv'                # 输入 CSV 文件
OUTPUT_DIR = 'downloaded_images'     # 图片保存目录
FAILED_URLS_FILE = 'failed_urls.txt' # 记录失败 URL 的文件
TARGET_COUNT = 15000                 # 目标成功数量
TIMEOUT = 15                         # 请求超时（秒）
DELAY_MIN = 0.3                      # 最小延迟（秒）
DELAY_MAX = 1.0                      # 最大延迟（秒）
MAX_RETRIES = 1                      # 重试次数

# 创建输出目录
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)


def safe_filename(text):
    """将 caption 转为合法文件名"""
    return re.sub(r'[<>:"/\\|?*]', '_', text.strip())[:100]


def get_filename_from_url(url, caption=None):
    """从 URL 或 caption 生成安全文件名"""
    if not caption:
        parsed = urlparse(url)
        filename = os.path.basename(parsed.path)
        if not filename or '.' not in filename:
            filename = 'image_' + str(hash(url)) + '.jpg'
        return filename

    base_name = safe_filename(caption)
    ext = '.jpg'
    url_lower = url.lower()
    if url_lower.endswith('.png'):
        ext = '.png'
    elif url_lower.endswith('.gif'):
        ext = '.gif'
    elif url_lower.endswith('.webp'):
        ext = '.webp'

    return f"{base_name}{ext}"


def download_image(url, save_path, max_retries=MAX_RETRIES):
    """带重试机制的图片下载"""
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    }

    for attempt in range(max_retries):
        try:
            response = requests.get(url, headers=headers, timeout=TIMEOUT)
            response.raise_for_status()

            content_type = response.headers.get('content-type', '').lower()
            if 'image' not in content_type:
                return False

            with open(save_path, 'wb') as f:
                f.write(response.content)
            return True

        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(random.uniform(1, 3))
            else:
                return False
    return False


def load_failed_urls():
    """加载已失败的 URL 到 set 中"""
    if os.path.exists(FAILED_URLS_FILE):
        with open(FAILED_URLS_FILE, 'r', encoding='utf-8') as f:
            return set(line.strip() for line in f if line.strip())
    return set()


def log_failed_url(url):
    """追加写入失败 URL 到文件"""
    with open(FAILED_URLS_FILE, 'a', encoding='utf-8') as f:
        f.write(url + '\n')


def main():
    # 加载失败 URL 集合
    failed_urls = load_failed_urls()
    print(f"🚫 已记录 {len(failed_urls)} 个失败 URL，将跳过。")

    # 统计已成功下载的数量
    existing_files = set(os.listdir(OUTPUT_DIR))
    success = len(existing_files)
    print(f"📁 已存在 {success} 张图片，目标为 {TARGET_COUNT} 张。")

    if success >= TARGET_COUNT:
        print("🎉 已达到目标数量，无需继续下载。")
        return

    # 打开 CSV
    with open(CSV_FILE, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)

        if 'image_url' not in reader.fieldnames:
            raise ValueError("CSV 中缺少 'image_url' 列")
        if 'caption' not in reader.fieldnames:
            print("⚠️ 未找到 'caption' 列，将使用默认名称")

        total_processed = 0

        for row in reader:
            if success >= TARGET_COUNT:
                print("\n🎯 已成功下载 15000 张图片，提前终止！")
                break

            url = row['image_url'].strip()
            caption = row.get('caption', '').strip()

            # 跳过无效 URL
            if not url or not url.startswith(('http://', 'https://')):
                continue

            # 跳过已知失败的 URL
            if url in failed_urls:
                print(f"⏭️ 跳过已知失败 URL: {url}")
                continue

            # 生成文件名和路径
            filename = get_filename_from_url(url, caption)
            save_path = os.path.join(OUTPUT_DIR, filename)

            # 跳过已成功下载的
            if os.path.exists(save_path):
                print(f"✅ 已存在: {filename}")
                continue

            # 尝试下载
            if download_image(url, save_path):
                success += 1
                print(f"📥 成功 ({success}/{TARGET_COUNT}): {filename}")
            else:
                # 记录失败
                failed_urls.add(url)
                log_failed_url(url)
                print(f"❌ 新增失败 URL 已记录: {url}")

            # 随机延迟防反爬
            time.sleep(random.uniform(DELAY_MIN, DELAY_MAX))
            total_processed += 1

            # 每 100 行打印一次进度
            if total_processed % 100 == 0:
                print(f"\n📊 进度: 处理 {total_processed} 行 | 成功 {success}/{TARGET_COUNT}")

    print(f"\n🎉 完成！共成功下载 {success} 张图片（目标 {TARGET_COUNT}）。")


if __name__ == '__main__':
    main()