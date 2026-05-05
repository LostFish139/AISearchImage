import numpy as np

from dinov2_numpy import Dinov2Numpy
from preprocess_image import center_crop
# 假设你在 preprocess_image.py 中定义了 resize_short_side 函数
from preprocess_image import resize_short_side

# 加载权重和模型
weights = np.load("vit-dinov2-base.npz")
vit = Dinov2Numpy(weights)

# 加载参考特征
reference_feat = np.load("./demo_data/cat_dog_feature.npy")
ref_cat_feat = reference_feat[0]  # 猫参考特征
ref_dog_feat = reference_feat[1]  # 狗参考特征


# 余弦相似度函数
def cosine_similarity(a, b):
    a = a.flatten()
    b = b.flatten()
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


print("=" * 80)
print("Debug: 两种预处理方法对比")
print("=" * 80)

# 测试两种预处理方法
preprocess_methods = [
    ("center_crop", center_crop),
    ("resize_short_side", resize_short_side)
]

# 存储所有特征用于比较
features = {}

for method_name, preprocess_func in preprocess_methods:
    print(f"\n🔍 使用方法: {method_name}")
    print("-" * 60)

    try:
        # 处理猫图片
        print(f"处理猫图片...")
        cat_pixel_values = preprocess_func("./demo_data/cat.jpg")
        print(f"  输入图像形状: {cat_pixel_values.shape}")

        # 检查尺寸
        H, W = cat_pixel_values.shape[2], cat_pixel_values.shape[3]
        patch_size = 14
        print(f"  高度: {H}, 宽度: {W}")
        print(f"  高度是{patch_size}的倍数: {H % patch_size == 0} (余数: {H % patch_size})")
        print(f"  宽度是{patch_size}的倍数: {W % patch_size == 0} (余数: {W % patch_size})")

        cat_feat = vit(cat_pixel_values)
        cat_feat_flat = cat_feat.flatten()
        print(f"  猫特征形状: {cat_feat.shape} -> 展平后: {cat_feat_flat.shape}")

        # 处理狗图片
        print(f"\n处理狗图片...")
        dog_pixel_values = preprocess_func("./demo_data/dog.jpg")
        print(f"  输入图像形状: {dog_pixel_values.shape}")

        H, W = dog_pixel_values.shape[2], dog_pixel_values.shape[3]
        print(f"  高度: {H}, 宽度: {W}")
        print(f"  高度是{patch_size}的倍数: {H % patch_size == 0} (余数: {H % patch_size})")
        print(f"  宽度是{patch_size}的倍数: {W % patch_size == 0} (余数: {W % patch_size})")

        dog_feat = vit(dog_pixel_values)
        dog_feat_flat = dog_feat.flatten()
        print(f"  狗特征形状: {dog_feat.shape} -> 展平后: {dog_feat_flat.shape}")

        # 与参考特征比较
        cat_sim_ref = cosine_similarity(cat_feat_flat, ref_cat_feat)
        dog_sim_ref = cosine_similarity(dog_feat_flat, ref_dog_feat)

        # 计算猫狗特征相似度
        cat_dog_sim = cosine_similarity(cat_feat_flat, dog_feat_flat)

        print(f"\n📊 结果:")
        print(f"  猫特征与参考相似度: {cat_sim_ref:.6f}")
        print(f"  狗特征与参考相似度: {dog_sim_ref:.6f}")
        print(f"  猫狗特征间相似度: {cat_dog_sim:.6f}")

        # 保存特征用于方法间比较
        features[method_name] = {
            "cat": cat_feat_flat,
            "dog": dog_feat_flat,
            "cat_sim_ref": cat_sim_ref,
            "dog_sim_ref": dog_sim_ref,
            "cat_dog_sim": cat_dog_sim,
            "image_shape_cat": cat_pixel_values.shape,
            "image_shape_dog": dog_pixel_values.shape
        }

    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback

        traceback.print_exc()

print("\n" + "=" * 80)
print("方法间对比分析")
print("=" * 80)

if len(features) == 2:
    print("\n🔀 两种方法提取特征的一致性:")
    print("-" * 60)

    # 计算两种方法对同一图片的特征相似度
    cat_methods_sim = cosine_similarity(
        features["center_crop"]["cat"],
        features["resize_short_side"]["cat"]
    )
    dog_methods_sim = cosine_similarity(
        features["center_crop"]["dog"],
        features["resize_short_side"]["dog"]
    )

    print(f"猫特征 - 两种方法相似度: {cat_methods_sim:.6f}")
    print(f"狗特征 - 两种方法相似度: {dog_methods_sim:.6f}")

    print("\n📈 与参考特征的一致性对比:")
    print("-" * 60)
    print(f"{'指标':<25} {'center_crop':<15} {'resize_short_side':<15} {'差异':<10}")
    print(
        f"{'猫特征与参考相似度':<25} {features['center_crop']['cat_sim_ref']:.6f}  {features['resize_short_side']['cat_sim_ref']:.6f}  {features['resize_short_side']['cat_sim_ref'] - features['center_crop']['cat_sim_ref']:+.6f}")
    print(
        f"{'狗特征与参考相似度':<25} {features['center_crop']['dog_sim_ref']:.6f}  {features['resize_short_side']['dog_sim_ref']:.6f}  {features['resize_short_side']['dog_sim_ref'] - features['center_crop']['dog_sim_ref']:+.6f}")

    print("\n🎯 猫狗区分能力对比:")
    print("-" * 60)
    print(f"center_crop 猫狗相似度: {features['center_crop']['cat_dog_sim']:.6f}")
    print(f"resize_short_side 猫狗相似度: {features['resize_short_side']['cat_dog_sim']:.6f}")

    print("\n📐 图像尺寸对比:")
    print("-" * 60)
    print(f"center_crop - 猫: {features['center_crop']['image_shape_cat'][2:]} (固定224×224)")
    print(f"center_crop - 狗: {features['center_crop']['image_shape_dog'][2:]} (固定224×224)")
    print(f"resize_short_side - 猫: {features['resize_short_side']['image_shape_cat'][2:]}")
    print(f"resize_short_side - 狗: {features['resize_short_side']['image_shape_dog'][2:]}")

    print("\n✅ 验证结果:")
    print("-" * 60)

    # 检查与参考特征的一致性
    REF_SIM_THRESHOLD = 0.999

    for method in ["center_crop", "resize_short_side"]:
        cat_pass = features[method]["cat_sim_ref"] > REF_SIM_THRESHOLD
        dog_pass = features[method]["dog_sim_ref"] > REF_SIM_THRESHOLD

        if cat_pass and dog_pass:
            print(f"{method}: ✅ 通过 (与参考特征相似度 > {REF_SIM_THRESHOLD})")
        else:
            print(f"{method}: ⚠️ 部分通过 (猫: {cat_pass}, 狗: {dog_pass})")

    # 检查两种方法之间的一致性
    METHOD_SIM_THRESHOLD = 0.9

    print(f"\n🔄 两种方法之间的一致性:")
    if cat_methods_sim > METHOD_SIM_THRESHOLD and dog_methods_sim > METHOD_SIM_THRESHOLD:
        print(f"✅ 两种方法提取的特征高度一致 (> {METHOD_SIM_THRESHOLD})")
    elif cat_methods_sim > 0.8 and dog_methods_sim > 0.8:
        print(f"⚠️ 两种方法提取的特征有中等程度的一致性 (0.8-0.9)")
    else:
        print(f"❌ 两种方法提取的特征差异较大 (< 0.8)")

    print(f"\n💡 结论:")
    print(
        f"1. center_crop 方法与参考特征高度一致 ({features['center_crop']['cat_sim_ref']:.6f}, {features['center_crop']['dog_sim_ref']:.6f})")
    print(f"2. 两种预处理方法提取的特征相似度: 猫={cat_methods_sim:.6f}, 狗={dog_methods_sim:.6f}")
    print(
        f"3. resize_short_side 产生的图像尺寸: 猫={features['resize_short_side']['image_shape_cat'][2:]}, 狗={features['resize_short_side']['image_shape_dog'][2:]}")

elif len(features) == 1:
    print(f"\n⚠️ 只有一种方法成功:")
    method_name = list(features.keys())[0]
    print(f"  成功的方法: {method_name}")
    print(f"  猫特征与参考相似度: {features[method_name]['cat_sim_ref']:.6f}")
    print(f"  狗特征与参考相似度: {features[method_name]['dog_sim_ref']:.6f}")

else:
    print("\n❌ 两种方法都失败了")

print("\n" + "=" * 80)
print("Debug 完成")
print("=" * 80)