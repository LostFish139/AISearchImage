# AI 图像搜索系统

基于 DINOv2 的图像相似度搜索系统，使用 Django 框架构建 Web 界面，支持通过上传图片或选择示例图片进行相似图像搜索。

## 项目简介

本项目实现了一个基于深度学习的图像检索系统，使用 Meta 的 DINOv2 模型提取图像特征，通过计算余弦相似度来查找相似图片。系统提供了友好的 Web 界面，支持多种搜索方式和搜索历史记录功能。

## 主要功能

1. **图像搜索**
   - 上传图片搜索相似图像
   - 从示例图片库中选择图片进行搜索
   - 支持搜索历史记录查看和重做

2. **图像处理**
   - 自动下载和存储图片
   - 批量提取图像特征
   - 支持断点续传

3. **系统功能**
   - 搜索历史记录
   - 系统状态监控
   - API 接口支持

## 技术栈

- **后端框架**: Django 4.x
- **深度学习模型**: DINOv2 (Meta)
- **图像处理**: PIL, NumPy
- **特征提取**: 自定义 NumPy 实现
- **数据库**: SQLite

## 项目结构

```
AISearchImage/
├── AISearchImage/          # Django 项目配置
│   ├── settings.py         # 项目设置
│   ├── urls.py            # 主路由配置
│   └── wsgi.py            # WSGI 配置
├── image_search/          # 图像搜索应用
│   ├── models.py          # 数据模型
│   ├── views.py           # 视图函数
│   ├── urls.py            # 路由配置
│   └── migrations/        # 数据库迁移文件
├── templates/             # HTML 模板
├── static/                # 静态文件
│   ├── css/              # 样式文件
│   ├── js/               # JavaScript 文件
│   └── images/           # 图片资源
├── GetData.py             # 图片下载脚本
├── batch_extract_features.py  # 批量特征提取
├── dinov2_numpy.py        # DINOv2 模型 NumPy 实现
├── preprocess_image.py    # 图像预处理
└── debug.py               # 调试脚本
```

## 安装与运行

### 环境要求

- Python 3.8+
- Django 4.x
- NumPy
- PIL (Pillow)
- SciPy
- tqdm
- scikit-learn

### 安装步骤

1. 克隆项目到本地
```bash
git clone [repository-url]
cd AISearchImage
```

2. 安装依赖
```bash
pip install -r requirements.txt
```

3. 数据库迁移
```bash
python manage.py migrate
```

4. 运行开发服务器
```bash
python manage.py runserver
```

5. 访问系统
打开浏览器访问 `http://127.0.0.1:8000/`

## 使用说明

### 1. 准备数据

#### 下载图片
使用 `GetData.py` 下载图片数据：
```bash
python GetData.py
```

#### 提取特征
使用 `batch_extract_features.py` 批量提取图像特征：
```bash
python batch_extract_features.py
```

### 2. 图像搜索

#### 上传图片搜索
1. 访问首页
2. 点击"上传图片搜索"
3. 选择或拖拽图片上传
4. 查看搜索结果

#### 示例图片搜索
1. 访问首页
2. 点击"示例图片搜索"
3. 从示例图片库中选择图片
4. 查看搜索结果

### 3. 查看搜索历史
1. 访问首页
2. 点击"搜索历史"
3. 查看历史搜索记录
4. 可重新执行历史搜索

## 核心模块说明

### 1. 图像特征提取 (dinov2_numpy.py)

实现了 DINOv2 模型的 NumPy 版本，包括：
- Embeddings 层
- Transformer Block
- Multi-Head Attention
- Layer Normalization
- GELU 激活函数

### 2. 图像预处理 (preprocess_image.py)

提供两种图像预处理方法：
- `center_crop`: 中心裁剪到固定尺寸 (224x224)
- `resize_short_side`: 保持宽高比调整短边

### 3. 批量特征提取 (batch_extract_features.py)

支持批量提取图像特征，具有以下特性：
- 断点续传功能
- 进度显示
- 失败记录
- 特征验证

### 4. 图像搜索 (image_search/views.py)

实现图像搜索的核心逻辑：
- 上传图片处理
- 特征提取
- 相似度计算
- 结果排序和展示

## 模型说明

本项目使用 Meta 的 DINOv2 模型进行图像特征提取。DINOv2 是一种自监督学习的视觉 Transformer 模型，能够生成高质量的图像特征表示，无需人工标注数据。

模型配置：
- 模型类型: ViT-base
- 隐藏层维度: 768
- 注意力头数: 12
- Transformer 层数: 12
- Patch 大小: 14x14

## 性能优化

1. **特征缓存**: 提取的特征保存为 .npy 文件，避免重复计算
2. **批量处理**: 支持批量特征提取，提高处理效率
3. **断点续传**: 长时间任务支持中断后继续
4. **相似度计算**: 使用余弦相似度进行高效相似度匹配

## 注意事项

1. **模型文件**: 需要下载 DINOv2 模型权重文件 `vit-dinov2-base.npz` 并放在项目根目录
2. **数据文件**: `data.csv` 包含图片 URL 和描述信息
3. **特征文件**: 提取的特征保存在 `features/` 目录
4. **下载图片**: 下载的图片保存在 `downloaded_images/` 目录

## 许可证

本项目仅供学习和研究使用。

## 贡献

欢迎提交 Issue 和 Pull Request。

## 联系方式

如有问题或建议，请通过 Issue 联系。
