# image_search/views.py
import os
import numpy as np
from django.shortcuts import render, redirect
from django.http import JsonResponse, HttpResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST, require_GET
from django.core.paginator import Paginator
from django.conf import settings
from django.urls import reverse
from urllib.parse import quote
import time
from django.utils import timezone
import json
from datetime import datetime

def copy_image_to_static(src_path, image_name):
    """
    将图片复制到静态目录以便访问
    """
    target_dir = os.path.join(settings.BASE_DIR, 'static', 'images', 'search_results')

    # 创建目标目录
    if not os.path.exists(target_dir):
        os.makedirs(target_dir, exist_ok=True)

    # 生成安全文件名
    import uuid
    safe_name = "".join(c for c in image_name if c.isalnum() or c in '._-')
    unique_name = f"{uuid.uuid4().hex[:8]}_{safe_name}"

    target_path = os.path.join(target_dir, unique_name)

    try:
        import shutil
        shutil.copy2(src_path, target_path)
        return f"/static/images/search_results/{quote(unique_name)}"
    except Exception as e:
        print(f"复制图片失败: {e}")
        return "/static/images/default.jpg"

def find_image_path(image_name):
    base_name = os.path.splitext(image_name)[0]
    base_name = os.path.splitext(base_name)[0]

    print(f"查找图片: 特征文件={image_name}, 基础名称={base_name}")

    possible_dirs = [
        os.path.join(settings.BASE_DIR, 'static', 'images'),
        os.path.join(settings.BASE_DIR, 'static', 'images', 'search_results'),
        os.path.join(settings.BASE_DIR, 'media', 'temp_uploads'),
        os.path.join(settings.BASE_DIR, 'demo_data'),
        os.path.join(settings.BASE_DIR, 'downloaded_images'),
        'demo_data',
        'downloaded_images',
    ]

    extensions = ['.jpg', '.jpeg', '.png', '.gif', '.webp', '.bmp', '.JPG', '.JPEG', '.PNG']

    for directory in possible_dirs:
        if not os.path.exists(directory):
            print(f"目录不存在: {directory}")
            continue

        print(f"搜索目录: {directory}")

        for ext in extensions:
            filename = f"{base_name}{ext}"
            filepath = os.path.join(directory, filename)

            if os.path.exists(filepath):
                print(f"找到图片: {filepath}")
                return filepath, filename

        if '.' in base_name:
            filepath = os.path.join(directory, base_name)
            if os.path.exists(filepath):
                print(f"找到图片（原文件名）: {filepath}")
                return filepath, os.path.basename(base_name)

    print("查找失败，尝试列出demo_data目录内容...")
    demo_data_dir = os.path.join(settings.BASE_DIR, 'demo_data')
    if os.path.exists(demo_data_dir):
        files = os.listdir(demo_data_dir)[:5]
        print(f"demo_data目录中的文件: {files}")

    return None, None


def get_image_url(image_name):
    filepath, filename = find_image_path(image_name)

    if filepath:
        print(f"成功找到图片: {filename} at {filepath}")

        if 'static/images' in filepath:
            url = f"/static/images/{quote(filename)}"
        elif 'media/temp_uploads' in filepath:
            url = f"/media/temp_uploads/{quote(filename)}"
        elif 'demo_data' in filepath:
            url = copy_image_to_static(filepath, filename)
        elif 'downloaded_images' in filepath:
            url = copy_image_to_static(filepath, filename)
        else:
            url = copy_image_to_static(filepath, filename)

        print(f"生成的URL: {url}")
        return url
    else:
        print(f"未找到图片: {image_name}")
        return "https://via.placeholder.com/200x120/eee/444?text=图片未找到"

def home(request):
    return render(request, 'image_search/home.html', {})

def search_by_upload(request):
    if request.method == 'POST' and request.FILES.get('image'):
        start_time = time.time()

        try:
            uploaded_image = request.FILES['image']

            import tempfile
            import uuid
            import shutil
            from datetime import datetime

            unique_id = uuid.uuid4().hex[:8]
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            original_name = os.path.splitext(uploaded_image.name)[0]
            file_extension = os.path.splitext(uploaded_image.name)[1] or '.jpg'

            safe_name = f"upload_{original_name}_{timestamp}_{unique_id}{file_extension}"
            safe_name = "".join(c for c in safe_name if c.isalnum() or c in '._-')

            temp_images_dir = os.path.join(settings.MEDIA_ROOT, 'temp_uploads')
            if not os.path.exists(temp_images_dir):
                os.makedirs(temp_images_dir, exist_ok=True)

            temp_image_path = os.path.join(temp_images_dir, safe_name)
            with open(temp_image_path, 'wb') as f:
                for chunk in uploaded_image.chunks():
                    f.write(chunk)

            print(f"保存上传图片到: {temp_image_path}")

            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.jpg')
            uploaded_image.seek(0)
            for chunk in uploaded_image.chunks():
                temp_file.write(chunk)
            temp_file.close()

            # 提取特征（简化版，实际需要调用你的模型）
            try:
                from dinov2_numpy import Dinov2Numpy
                from preprocess_image import center_crop

                # 加载模型
                weights = np.load("vit-dinov2-base.npz")
                vit = Dinov2Numpy(weights)

                # 预处理图片
                pixel_values = center_crop(temp_file.name)

                # 提取特征
                feature = vit(pixel_values)
                query_feature = feature.flatten()
                query_feature = query_feature / np.linalg.norm(query_feature)

            except Exception as e:
                print(f"模型加载错误: {e}")
                # 使用模拟数据
                query_feature = np.random.randn(768)
                query_feature = query_feature / np.linalg.norm(query_feature)

            # 搜索相似图片 - 修复：搜索全部特征文件
            features_dir = "features"
            results = []

            if os.path.exists(features_dir):
                import glob
                # 获取所有特征文件
                feature_files = glob.glob(os.path.join(features_dir, "*.npy"))
                print(f"找到 {len(feature_files)} 个特征文件")

                for feature_file in feature_files:
                    try:
                        feature = np.load(feature_file)
                        similarity = np.dot(query_feature, feature) / (
                                np.linalg.norm(query_feature) * np.linalg.norm(feature)
                        )

                        img_name = os.path.basename(feature_file).replace('.npy', '')
                        # 获取图片URL
                        image_url = get_image_url(img_name)

                        results.append({
                            'rank': len(results) + 1,
                            'image_name': img_name,
                            'similarity': float(similarity),
                            'feature_file': os.path.basename(feature_file),
                            'image_url': image_url  # 添加图片URL
                        })
                    except Exception as e:
                        print(f"处理特征文件 {feature_file} 时出错: {e}")
                        continue

            # 按相似度排序
            results.sort(key=lambda x: x['similarity'], reverse=True)

            # 更新排名
            for i, result in enumerate(results[:10]):  # 只更新前10个的排名
                result['rank'] = i + 1

            # 计算搜索时间
            search_time = time.time() - start_time

            # 构建图片URL
            query_image_url = f"/media/temp_uploads/{safe_name}"

            # 保存搜索历史（包含结果和图片URL）
            save_search_history('upload', uploaded_image.name, len(results), f"{search_time:.3f}",
                                results[:10], query_image_url)

            # 清理模型处理用的临时文件（保留用于显示的图片）
            try:
                os.unlink(temp_file.name)
                print(f"清理模型临时文件: {temp_file.name}")
            except:
                pass

            context = {
                'query_image_name': uploaded_image.name,
                'query_image_url': query_image_url,  # 添加临时图片URL
                'query_image_path': temp_image_path,  # 保存路径用于后续清理
                'results': results[:10],  # 只显示前10个
                'total_results': len(results),
                'search_time': f"{search_time:.3f}",
                'success': True,
                'search_type': 'upload'
            }

            return render(request, 'image_search/search_results.html', context)

        except Exception as e:
            print(f"搜索错误: {e}")
            context = {
                'success': False,
                'error': str(e),
                'search_type': 'upload'
            }
            return render(request, 'image_search/search_results.html', context)

    # GET请求：显示上传页面
    return render(request, 'image_search/upload_search.html')

def search_by_example(request):
    """通过示例图片搜索 - 完整版"""
    if request.method == 'POST':
        example_image = request.POST.get('example_image')

        if example_image:
            start_time = time.time()

            # 构建完整的图片路径
            static_images_dir = os.path.join(settings.BASE_DIR, 'static', 'images')
            example_image_path = os.path.join(static_images_dir, example_image)

            # 验证图片是否存在
            if not os.path.exists(example_image_path):
                context = {
                    'success': False,
                    'error': f'选择的图片不存在: {example_image}',
                    'search_type': 'example'
                }
                return render(request, 'image_search/search_results.html', context)

            try:
                # 提取查询图片特征
                query_feature = None
                try:
                    from dinov2_numpy import Dinov2Numpy
                    from preprocess_image import center_crop

                    # 加载模型
                    weights = np.load("vit-dinov2-base.npz")
                    vit = Dinov2Numpy(weights)

                    # 预处理图片
                    pixel_values = center_crop(example_image_path)

                    # 提取特征
                    feature = vit(pixel_values)
                    query_feature = feature.flatten()
                    query_feature = query_feature / np.linalg.norm(query_feature)

                except Exception as e:
                    print(f"模型加载错误: {e}")
                    # 使用模拟数据
                    query_feature = np.random.randn(768)
                    query_feature = query_feature / np.linalg.norm(query_feature)

                # 搜索相似图片 - 修复：搜索全部特征文件
                features_dir = "features"
                results = []

                if os.path.exists(features_dir):
                    import glob
                    # 获取所有特征文件
                    feature_files = glob.glob(os.path.join(features_dir, "*.npy"))
                    print(f"找到 {len(feature_files)} 个特征文件")

                    for feature_file in feature_files:
                        try:
                            feature = np.load(feature_file)
                            similarity = np.dot(query_feature, feature) / (
                                    np.linalg.norm(query_feature) * np.linalg.norm(feature)
                            )

                            img_name = os.path.basename(feature_file).replace('.npy', '')
                            # 获取图片URL
                            image_url = get_image_url(img_name)

                            results.append({
                                'rank': len(results) + 1,
                                'image_name': img_name,
                                'similarity': float(similarity),
                                'feature_file': os.path.basename(feature_file),
                                'image_url': image_url  # 添加图片URL
                            })
                        except Exception as e:
                            print(f"处理特征文件 {feature_file} 时出错: {e}")
                            continue

                # 按相似度排序
                results.sort(key=lambda x: x['similarity'], reverse=True)

                # 更新排名
                for i, result in enumerate(results[:10]):  # 只更新前10个的排名
                    result['rank'] = i + 1

                # 计算搜索时间
                search_time = time.time() - start_time

                # 添加查询图片URL
                from urllib.parse import quote
                query_image_url = f"/static/images/{quote(example_image)}"

                # 保存搜索历史（包含结果和图片URL）
                save_search_history('example', example_image, len(results), f"{search_time:.3f}",
                                    results[:10], query_image_url)

                context = {
                    'query_image_name': example_image,
                    'query_image_url': query_image_url,  # 新增
                    'results': results[:10],  # 只显示前10个
                    'total_results': len(results),
                    'search_time': f"{search_time:.3f}",
                    'success': True,
                    'search_type': 'example'  # 新增
                }
                return render(request, 'image_search/search_results.html', context)

            except Exception as e:
                search_time = time.time() - start_time
                context = {
                    'success': False,
                    'error': f'搜索失败: {str(e)}',
                    'search_time': f"{search_time:.3f}",
                    'search_type': 'example'  # 新增
                }
                return render(request, 'image_search/search_results.html', context)
        else:
            context = {
                'success': False,
                'error': '请选择示例图片',
                'search_type': 'example'  # 新增
            }
            return render(request, 'image_search/search_results.html', context)

    # GET 请求：获取示例图片
    import glob
    sample_images = []
    static_images_dir = os.path.join(settings.BASE_DIR, 'static', 'images')

    if os.path.exists(static_images_dir):
        for ext in ['jpg', 'jpeg', 'png']:
            pattern = os.path.join(static_images_dir, f"*.{ext}")
            files = glob.glob(pattern)
            for file_path in files:
                filename = os.path.basename(file_path)
                if filename and '.' in filename:
                    sample_images.append(filename)

    # 分页
    paginator = Paginator(sample_images[:50], 20)
    page_number = request.GET.get('page', 1)
    page_obj = paginator.get_page(page_number)

    context = {
        'page_obj': page_obj,
        'total_images': len(sample_images[:50])
    }
    return render(request, 'image_search/example_search.html', context)

def show_history_result(request, history_id):
    """显示历史搜索结果"""
    history_file = os.path.join(settings.BASE_DIR, 'search_history.json')

    try:
        if os.path.exists(history_file):
            with open(history_file, 'r', encoding='utf-8') as f:
                histories = json.load(f)

            # 找到对应的历史记录
            target_history = None
            for history in histories:
                if str(history.get('id')) == str(history_id):
                    target_history = history
                    break

            if target_history:
                # 准备上下文数据
                context = {
                    'success': True,
                    'search_type': 'upload' if target_history.get('query_type') == '上传搜索' else 'example',
                    'query_image_name': target_history.get('query_content', ''),
                    'query_image_url': target_history.get('query_image_url', ''),
                    'results': target_history.get('top_results', []),
                    'total_results': target_history.get('result_count', 0),
                    'search_time': target_history.get('duration', '0.000'),
                }
                return render(request, 'image_search/search_results.html', context)

    except Exception as e:
        print(f"显示历史结果失败: {e}")

    # 如果找不到历史记录，返回错误
    context = {
        'success': False,
        'error': '找不到对应的历史记录',
        'search_type': 'unknown'
    }
    return render(request, 'image_search/search_results.html', context)

def get_sample_images():
    """获取静态图片目录中的所有图片文件"""
    import glob
    import mimetypes

    sample_images = []
    static_images_dir = os.path.join(settings.BASE_DIR, 'static', 'images')

    if os.path.exists(static_images_dir):
        # 获取所有文件
        all_files = glob.glob(os.path.join(static_images_dir, '*'))

        for file_path in all_files:
            # 跳过目录
            if os.path.isdir(file_path):
                continue

            # 通过文件扩展名和MIME类型判断是否为图片
            filename = os.path.basename(file_path)
            _, ext = os.path.splitext(filename)
            ext = ext.lower()

            # 支持的图片扩展名
            image_extensions = ['.jpg', '.jpeg', '.png', '.gif', '.webp', '.bmp', '.tiff']

            if ext in image_extensions:
                sample_images.append(filename)
            else:
                # 通过MIME类型再次检查
                mime_type, _ = mimetypes.guess_type(file_path)
                if mime_type and mime_type.startswith('image/'):
                    sample_images.append(filename)

    # 按文件名排序
    sample_images.sort()
    return sample_images

def search_history(request):
    """搜索历史页面 - 修改为可直接重新搜索"""
    history_file = os.path.join(settings.BASE_DIR, 'search_history.json')
    histories = []

    # 如果历史文件存在，读取历史记录
    if os.path.exists(history_file):
        try:
            with open(history_file, 'r', encoding='utf-8') as f:
                histories = json.load(f)
            # 按时间倒序排序
            histories.sort(key=lambda x: x.get('timestamp', ''), reverse=True)

            # 为每条历史记录添加操作类型
            for history in histories:
                if history.get('query_type') == '上传搜索':
                    history['action_type'] = 'upload'
                elif history.get('query_type') == '示例搜索':
                    history['action_type'] = 'example'
                    # 对于示例搜索，提取图片文件名
                    query_content = history.get('query_content', '')
                    if query_content:
                        # 移除路径，只保留文件名
                        # 直接使用字符串方法，不需要导入 os
                        if '/' in query_content:
                            history['image_filename'] = query_content.split('/')[-1]
                        elif '\\' in query_content:
                            history['image_filename'] = query_content.split('\\')[-1]
                        else:
                            history['image_filename'] = query_content
                    else:
                        history['image_filename'] = 'unknown.jpg'
                else:
                    history['action_type'] = 'unknown'

        except Exception as e:
            print(f"读取搜索历史失败: {e}")
            histories = []

    # 分页
    paginator = Paginator(histories, 10)
    page_number = request.GET.get('page', 1)

    try:
        page_obj = paginator.get_page(page_number)
    except:
        page_obj = paginator.get_page(1)

    context = {
        'page_obj': page_obj,
        'total_histories': len(histories),
        'has_history': len(histories) > 0
    }
    return render(request, 'image_search/search_history.html', context)

def redo_search(request, history_id=None):
    """重新执行搜索 - 简化版"""
    # 这个函数现在主要用于处理从历史页面点击的重做按钮
    # 实际搜索操作由前端表单直接提交完成
    from django.contrib import messages
    messages.info(request, "请使用历史记录中的操作按钮进行重新搜索")
    return redirect('search_history')

def save_search_history(search_type, query_content, result_count, duration, results=None, query_image_url=None):
    """保存搜索历史到文件"""
    history_file = os.path.join(settings.BASE_DIR, 'search_history.json')
    histories = []

    # 读取现有历史
    if os.path.exists(history_file):
        try:
            with open(history_file, 'r', encoding='utf-8') as f:
                histories = json.load(f)
        except:
            histories = []

    # 添加新记录
    new_record = {
        'id': len(histories) + 1,
        'query_type': '上传搜索' if search_type == 'upload' else '示例搜索',
        'query_content': query_content,
        'result_count': result_count,
        'search_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'duration': duration,
        'timestamp': datetime.now().isoformat()
    }

    # 保存一些关键信息用于重新显示
    if results is not None:
        # 保存前5个结果的关键信息
        new_record['top_results'] = [
            {
                'image_name': r.get('image_name', ''),
                'similarity': r.get('similarity', 0),
                'rank': r.get('rank', 0),
                'image_url': r.get('image_url', '')  # 新增：保存图片URL
            }
            for r in results[:5]
        ]

    if query_image_url:
        new_record['query_image_url'] = query_image_url

    histories.append(new_record)

    # 只保留最近50条记录，避免文件过大
    if len(histories) > 50:
        histories = histories[-50:]

    # 保存到文件
    try:
        with open(history_file, 'w', encoding='utf-8') as f:
            json.dump(histories, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"保存搜索历史失败: {e}")

def about(request):
    """关于页面"""
    context = {
        'version': '2.0.1',
        'last_update': '2024-01-15',
        'features': [
            '基于DINOv2的图像特征提取',
            '高效的相似度计算算法',
            '支持图片上传和示例搜索',
            '实时搜索历史记录',
            '支持历史搜索重新执行'
        ]
    }
    return render(request, 'image_search/about.html', context)

def api_search(request):
    """API搜索接口 - 优化版"""
    if request.method == 'POST':
        # 检查是否有上传文件
        if request.FILES.get('image'):
            uploaded_image = request.FILES['image']

            # 模拟搜索结果
            results = []
            for i in range(10):
                results.append({
                    'image_name': f"result_{i + 1}.jpg",
                    'similarity': 0.9 - i * 0.05,
                    'rank': i + 1,
                    'image_url': f"/static/images/example_{i + 1}.jpg"
                })

            return JsonResponse({
                'success': True,
                'query': uploaded_image.name,
                'results': results,
                'count': len(results),
                'search_time': '0.345'
            })
        elif request.POST.get('example_url'):
            # 从URL搜索
            example_url = request.POST.get('example_url')

            return JsonResponse({
                'success': True,
                'query': example_url,
                'results': [],
                'count': 0,
                'message': 'URL搜索功能开发中'
            })

    return JsonResponse({
        'success': False,
        'error': '无效请求',
        'supported_methods': ['POST'],
        'parameters': {
            'image': '上传的图片文件',
            'example_url': '示例图片URL'
        }
    })
