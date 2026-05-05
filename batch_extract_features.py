# [file name]: simple_batch_extract.py
import os
import glob
import json
import numpy as np
from tqdm import tqdm
from dinov2_numpy import Dinov2Numpy
from preprocess_image import center_crop


class SimpleBatchExtractor:
    """
    最简单的批量特征提取器
    图片文件名 -> 特征文件名.npy（一一对应）
    支持断点继续
    """

    def __init__(self, model_weights="vit-dinov2-base.npz", checkpoint_file="checkpoint.json"):
        """
        初始化提取器

        参数:
        - model_weights: 模型权重文件路径
        - checkpoint_file: 断点记录文件
        """
        print("🚀 初始化特征提取器...")
        print(f"加载模型权重: {model_weights}")
        self.weights = np.load(model_weights)
        self.vit = Dinov2Numpy(self.weights)

        # 断点相关
        self.checkpoint_file = checkpoint_file
        self.processed_images = set()
        self.failed_images = []

        # 加载已有断点
        self.load_checkpoint()

    def load_checkpoint(self):
        """加载断点记录"""
        if os.path.exists(self.checkpoint_file):
            try:
                with open(self.checkpoint_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.processed_images = set(data.get('processed', []))
                    self.failed_images = data.get('failed', [])
                print(f"📁 加载断点: 已处理 {len(self.processed_images)} 张图片")
                print(f"📁 失败记录: {len(self.failed_images)} 张图片")
            except Exception as e:
                print(f"⚠️ 加载断点失败: {e}")
                self.processed_images = set()
                self.failed_images = []
        else:
            print("🆕 未找到断点文件，从头开始")

    def save_checkpoint(self):
        """保存断点记录"""
        checkpoint_data = {
            'processed': list(self.processed_images),
            'failed': self.failed_images,
            'total_processed': len(self.processed_images),
            'total_failed': len(self.failed_images)
        }

        try:
            with open(self.checkpoint_file, 'w', encoding='utf-8') as f:
                json.dump(checkpoint_data, f, indent=2, ensure_ascii=False)
            # print(f"💾 检查点已保存: 已处理 {len(self.processed_images)} 张图片")
        except Exception as e:
            print(f"❌ 保存检查点失败: {e}")

    def clear_checkpoint(self):
        """清除断点记录（重新开始）"""
        if os.path.exists(self.checkpoint_file):
            os.remove(self.checkpoint_file)
        self.processed_images = set()
        self.failed_images = []
        print("🧹 检查点已清除")

    def extract_features(self, image_folder, output_folder="features",
                         extensions=None, skip_existing=True):
        """
        批量提取特征

        参数:
        - image_folder: 图片文件夹路径
        - output_folder: 特征保存文件夹
        - extensions: 图片扩展名列表
        - skip_existing: 是否跳过已存在的特征文件
        """
        # 默认支持的图片格式
        if extensions is None:
            extensions = ['jpg', 'jpeg', 'png', 'bmp', 'gif', 'tiff', 'webp']

        # 创建输出文件夹
        os.makedirs(output_folder, exist_ok=True)

        # 获取所有图片文件
        print(f"🔍 扫描文件夹: {image_folder}")
        all_images = []
        for ext in extensions:
            pattern = f"*.{ext}"
            full_pattern = os.path.join(image_folder, '**', pattern)
            images = glob.glob(full_pattern, recursive=True)
            all_images.extend(images)

        print(f"📸 找到 {len(all_images)} 张图片")

        # 排序确保顺序一致
        all_images = sorted(all_images)

        # 过滤已处理的图片（如果启用断点继续）
        if skip_existing:
            images_to_process = []
            for img_path in all_images:
                # 检查是否已在断点记录中
                if img_path in self.processed_images:
                    # 检查特征文件是否已存在
                    feature_path = self.get_feature_path(img_path, output_folder)
                    if os.path.exists(feature_path):
                        continue  # 已处理且特征文件存在，跳过
                    else:
                        # 特征文件丢失，重新处理
                        print(f"⚠️ 特征文件丢失，重新处理: {os.path.basename(img_path)}")
                        images_to_process.append(img_path)
                else:
                    images_to_process.append(img_path)

            print(f"📋 需要处理: {len(images_to_process)} 张图片")
            all_images = images_to_process

        if not all_images:
            print("✅ 所有图片已处理完成!")
            return

        # 开始处理
        success_count = 0
        failed_count = 0

        print("\n" + "=" * 50)
        print("🚀 开始提取特征...")
        print("=" * 50)

        # 使用进度条
        pbar = tqdm(all_images, desc="处理进度")

        for img_path in pbar:
            try:
                # 获取图片基本信息
                img_name = os.path.basename(img_path)
                pbar.set_postfix({"当前": img_name[:20]})

                # 检查是否已处理（双重检查）
                if img_path in self.processed_images:
                    feature_path = self.get_feature_path(img_path, output_folder)
                    if os.path.exists(feature_path):
                        continue

                # 预处理图片
                pixel_values = center_crop(img_path)

                # 提取特征
                feature = self.vit(pixel_values)
                feature_flat = feature.flatten()

                # 归一化（可选，推荐）
                feature_flat = feature_flat / np.linalg.norm(feature_flat)

                # 生成特征文件名（保持一一对应）
                feature_filename = f"{img_name}.npy"
                feature_path = os.path.join(output_folder, feature_filename)

                # 保存特征文件
                np.save(feature_path, feature_flat)

                # 记录处理成功的图片
                self.processed_images.add(img_path)
                success_count += 1

                # 定期保存检查点（每10张或最后一张）
                if success_count % 10 == 0 or success_count == len(all_images):
                    self.save_checkpoint()

                # 显示进度
                if success_count % 100 == 0:
                    print(f"✅ 已处理 {success_count} 张图片")

            except Exception as e:
                print(f"\n❌ 处理失败: {img_path}")
                print(f"   错误: {e}")

                # 记录失败信息
                self.failed_images.append({
                    'path': img_path,
                    'error': str(e),
                    'time': tqdm.format_interval(pbar.format_dict['elapsed'])
                })

                failed_count += 1
                continue

        pbar.close()

        # 保存最终检查点
        self.save_checkpoint()

        # 显示统计信息
        print("\n" + "=" * 50)
        print("📊 处理结果统计")
        print("=" * 50)
        print(f"✅ 成功处理: {success_count} 张图片")
        print(f"❌ 处理失败: {failed_count} 张图片")
        print(f"📁 特征保存到: {output_folder}/")
        print(f"📝 断点记录: {self.checkpoint_file}")

        # 保存失败详情
        if self.failed_images:
            failed_file = "failed_images.json"
            with open(failed_file, 'w', encoding='utf-8') as f:
                json.dump(self.failed_images, f, indent=2, ensure_ascii=False)
            print(f"📝 失败详情保存到: {failed_file}")

        # 验证特征文件
        self.validate_features(output_folder, all_images)

    def get_feature_path(self, img_path, output_folder):
        """根据图片路径生成特征文件路径"""
        img_name = os.path.basename(img_path)
        return os.path.join(output_folder, f"{img_name}.npy")

    def validate_features(self, features_folder, original_images):
        """验证特征文件是否一一对应"""
        print("\n🔍 验证特征文件...")

        # 获取所有特征文件
        feature_files = glob.glob(os.path.join(features_folder, "*.npy"))
        feature_names = [os.path.basename(f) for f in feature_files]
        feature_names_without_ext = [os.path.splitext(f)[0] for f in feature_names]

        # 获取所有原始图片名
        original_names = [os.path.basename(img) for img in original_images]

        print(f"📁 特征文件数量: {len(feature_files)}")
        print(f"📸 原始图片数量: {len(original_names)}")

        # 检查对应关系
        missing_features = []
        for img_name in original_names:
            feature_name = f"{img_name}.npy"
            if feature_name not in feature_names:
                missing_features.append(img_name)

        if missing_features:
            print(f"⚠️ 缺少 {len(missing_features)} 个特征文件:")
            for img in missing_features[:5]:  # 只显示前5个
                print(f"   - {img}")
            if len(missing_features) > 5:
                print(f"   ... 还有 {len(missing_features) - 5} 个")
        else:
            print("✅ 所有图片都有对应的特征文件!")

        # 检查特征文件质量
        if feature_files:
            print("\n📊 特征文件质量检查:")
            sample_features = []
            for i, f_path in enumerate(feature_files[:5]):  # 检查前5个
                try:
                    feature = np.load(f_path)
                    sample_features.append(feature)
                    norm = np.linalg.norm(feature)
                    print(f"  {os.path.basename(f_path)}: 形状={feature.shape}, 范数={norm:.4f}")
                except Exception as e:
                    print(f"  ❌ 加载失败 {os.path.basename(f_path)}: {e}")

            # 检查特征向量是否相似（不应该太相似）
            if len(sample_features) >= 2:
                from sklearn.metrics.pairwise import cosine_similarity
                similarities = cosine_similarity(sample_features)
                avg_similarity = np.mean(similarities[np.triu_indices(len(sample_features), 1)])
                print(f"  前{len(sample_features)}个特征平均相似度: {avg_similarity:.4f}")

        return len(missing_features) == 0

    def list_features(self, features_folder, show_details=False):
        """列出所有特征文件"""
        print(f"\n📋 特征文件列表 ({features_folder}):")

        feature_files = sorted(glob.glob(os.path.join(features_folder, "*.npy")))

        if not feature_files:
            print("  没有找到特征文件")
            return

        print(f"  总共 {len(feature_files)} 个特征文件")

        if show_details:
            for i, f_path in enumerate(feature_files[:10]):  # 只显示前10个
                try:
                    feature = np.load(f_path)
                    norm = np.linalg.norm(feature)
                    print(f"  {i + 1:3d}. {os.path.basename(f_path)}: 形状={feature.shape}, 范数={norm:.4f}")
                except:
                    print(f"  {i + 1:3d}. {os.path.basename(f_path)}: 加载失败")

            if len(feature_files) > 10:
                print(f"  ... 还有 {len(feature_files) - 10} 个文件")
        else:
            for i, f_path in enumerate(feature_files[:5]):
                print(f"  {os.path.basename(f_path)}")
            if len(feature_files) > 5:
                print(f"  ... 还有 {len(feature_files) - 5} 个文件")


def main():
    """主函数 - 使用示例"""
    import argparse

    parser = argparse.ArgumentParser(description="批量提取图片特征向量")
    parser.add_argument("--image-folder", default="downloaded_images", help="图片文件夹路径")
    parser.add_argument("--output-folder", default="features", help="特征保存文件夹")
    parser.add_argument("--checkpoint", default="checkpoint.json", help="断点记录文件")
    parser.add_argument("--clear", action="store_true", help="清除断点重新开始")
    parser.add_argument("--list", action="store_true", help="列出已有特征文件")
    parser.add_argument("--validate", action="store_true", help="验证特征文件")

    args = parser.parse_args()

    # 创建提取器
    extractor = SimpleBatchExtractor(
        model_weights="vit-dinov2-base.npz",
        checkpoint_file=args.checkpoint
    )

    # 如果指定清除断点
    if args.clear:
        extractor.clear_checkpoint()
        print("断点已清除，将从头开始处理")

    # 如果只是列出特征文件
    if args.list:
        extractor.list_features(args.output_folder, show_details=True)
        return

    # 如果只是验证
    if args.validate:
        # 获取所有图片用于验证
        all_images = []
        for ext in ['jpg', 'jpeg', 'png', 'bmp', 'gif', 'tiff', 'webp']:
            pattern = os.path.join(args.image_folder, '**', f"*.{ext}")
            all_images.extend(glob.glob(pattern, recursive=True))

        extractor.validate_features(args.output_folder, all_images)
        return

    # 开始提取特征
    print("=" * 60)
    print("🤖 AI图搜图 - 批量特征提取")
    print("=" * 60)

    # 支持的图片格式
    extensions = ['jpg', 'jpeg', 'png', 'bmp']

    extractor.extract_features(
        image_folder=args.image_folder,
        output_folder=args.output_folder,
        extensions=extensions,
        skip_existing=True  # 启用断点继续
    )

    print("\n🎉 处理完成!")
    print(f"特征文件保存在: {args.output_folder}/")
    print(f"每个特征文件与原始图片同名，扩展名为 .npy")


if __name__ == "__main__":
    main()