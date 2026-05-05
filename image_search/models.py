from django.db import models
import os
from django.conf import settings


class ImageFeature(models.Model):
    """图片特征向量模型"""
    image_name = models.CharField(max_length=255, unique=True, verbose_name="图片名称")
    image_path = models.CharField(max_length=500, verbose_name="图片路径")
    feature_file = models.CharField(max_length=500, verbose_name="特征文件")
    feature_dim = models.IntegerField(default=768, verbose_name="特征维度")
    created_at = models.DateTimeField(auto_now_add=True, verbose_name="创建时间")

    class Meta:
        verbose_name = "图片特征"
        verbose_name_plural = "图片特征"
        ordering = ['-created_at']

    def __str__(self):
        return self.image_name

    def get_feature_path(self):
        """获取特征文件完整路径"""
        return os.path.join(settings.BASE_DIR, 'features', self.feature_file)

    def get_image_url(self):
        """获取图片URL（假设图片在static/images目录下）"""
        # 这里需要根据你的实际图片存储位置调整
        # 如果图片在downloaded_images目录，可以这样映射
        return f"/static/images/{self.image_name}"

    def get_absolute_image_path(self):
        """获取图片的绝对路径"""
        return os.path.join(settings.BASE_DIR, 'downloaded_images', self.image_name)


class SearchHistory(models.Model):
    """搜索历史记录"""
    query_image_name = models.CharField(max_length=255, verbose_name="查询图片")
    results_count = models.IntegerField(default=0, verbose_name="结果数量")
    search_time = models.DateTimeField(auto_now_add=True, verbose_name="搜索时间")
    user_ip = models.GenericIPAddressField(null=True, blank=True, verbose_name="用户IP")

    class Meta:
        verbose_name = "搜索历史"
        verbose_name_plural = "搜索历史"
        ordering = ['-search_time']

    def __str__(self):
        return f"{self.query_image_name} - {self.search_time}"