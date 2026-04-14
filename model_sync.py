#!/usr/bin/env python3
"""
模型/数据集同步工具
支持从 HuggingFace、ModelScope、通用URL 下载资源，并通过S3协议上传到网盘
"""

import os
import sys
import tempfile
import shutil
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse
import logging

import click
from click.core import Context

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 配置文件路径
CONFIG_DIR = Path.home() / '.config' / 'model_sync'
CONFIG_FILE = CONFIG_DIR / 'config.toml'


def get_config_dir() -> Path:
    """获取配置目录"""
    config_dir = os.environ.get('MODEL_SYNC_CONFIG_DIR')
    if config_dir:
        return Path(config_dir)
    return CONFIG_DIR


def get_config_file() -> Path:
    """获取配置文件路径"""
    return get_config_dir() / 'config.toml'


def load_config() -> dict:
    """加载配置文件"""
    config_path = get_config_file()
    if not config_path.exists():
        return {}
    
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib
    
    try:
        with open(config_path, 'rb') as f:
            return tomllib.load(f)
    except Exception as e:
        logger.warning(f"加载配置文件失败: {e}")
        return {}


def save_config(config: dict):
    """保存配置文件"""
    config_dir = get_config_dir()
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = get_config_file()
    
    try:
        import tomli_w
    except ImportError:
        # 如果没有tomli_w，使用手动写入
        with open(config_path, 'w') as f:
            f.write("# model_sync 配置文件\n\n")
            if 's3' in config:
                f.write("[s3]\n")
                for key, value in config['s3'].items():
                    f.write(f'{key} = "{value}"\n')
                f.write("\n")
            if 'huggingface' in config:
                f.write("[huggingface]\n")
                for key, value in config['huggingface'].items():
                    f.write(f'{key} = "{value}"\n')
                f.write("\n")
            if 'modelscope' in config:
                f.write("[modelscope]\n")
                for key, value in config['modelscope'].items():
                    f.write(f'{key} = "{value}"\n')
                f.write("\n")
            if 'defaults' in config:
                f.write("[defaults]\n")
                for key, value in config['defaults'].items():
                    f.write(f'{key} = "{value}"\n')
        return
    
    with open(config_path, 'wb') as f:
        tomli_w.dump(config, f)


def get_s3_config(ctx: Context, **kwargs) -> dict:
    """获取S3配置，优先级：命令行参数 > 配置文件 > 环境变量"""
    config = load_config()
    s3_config = config.get('s3', {})
    
    result = {
        'endpoint_url': kwargs.get('endpoint') or s3_config.get('endpoint_url') or os.environ.get('AWS_ENDPOINT_URL'),
        'aws_access_key_id': kwargs.get('access_key') or s3_config.get('access_key') or os.environ.get('AWS_ACCESS_KEY_ID'),
        'aws_secret_access_key': kwargs.get('secret_key') or s3_config.get('secret_key') or os.environ.get('AWS_SECRET_ACCESS_KEY'),
        'region_name': kwargs.get('region') or s3_config.get('region') or os.environ.get('AWS_DEFAULT_REGION'),
        'default_bucket': s3_config.get('default_bucket', ''),
        'default_path': s3_config.get('default_path', ''),
    }
    
    return result


def get_hf_config(**kwargs) -> dict:
    """获取HuggingFace配置"""
    config = load_config()
    hf_config = config.get('huggingface', {})
    
    return {
        'token': kwargs.get('token') or hf_config.get('token') or os.environ.get('HF_TOKEN'),
        'mirror': kwargs.get('mirror') or hf_config.get('mirror') or os.environ.get('HF_ENDPOINT'),
    }


def build_s3_url(s3_url: Optional[str], s3_config: dict, suffix: str = '') -> str:
    """构建完整的S3 URL"""
    if s3_url:
        if not s3_url.startswith('s3://'):
            # 如果只是bucket或路径，自动补全
            if '/' in s3_url:
                return f"s3://{s3_url}"
            else:
                default_path = s3_config.get('default_path', '')
                path = f"{default_path}/{s3_url}".strip('/') if default_path else s3_url
                return f"s3://{s3_config.get('default_bucket', '')}/{path}"
        return s3_url
    
    # 使用默认配置
    bucket = s3_config.get('default_bucket')
    base_path = s3_config.get('default_path', '')
    
    if not bucket:
        raise ValueError("未指定S3地址，请通过命令行参数或配置文件设置默认bucket")
    
    path = f"{base_path}/{suffix}".strip('/') if base_path else suffix
    if path:
        return f"s3://{bucket}/{path}"
    return f"s3://{bucket}"


def parse_s3_url(s3_url: str) -> tuple[str, str]:
    """解析S3 URL，返回bucket和key"""
    if not s3_url.startswith('s3://'):
        raise ValueError(f"Invalid S3 URL: {s3_url}, must start with s3://")
    
    parsed = urlparse(s3_url)
    bucket = parsed.netloc
    key = parsed.path.lstrip('/')
    return bucket, key


def download_from_huggingface(
    repo_id: str,
    local_dir: str,
    repo_type: str = "model",
    revision: Optional[str] = None,
    token: Optional[str] = None,
    mirror: Optional[str] = None,
    allow_patterns: Optional[list[str]] = None,
    ignore_patterns: Optional[list[str]] = None,
) -> str:
    """从HuggingFace下载模型或数据集
    
    Args:
        mirror: HuggingFace镜像地址，如 https://hf-mirror.com
    """
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise ImportError("请安装 huggingface_hub: pip install huggingface_hub")
    
    # 设置镜像源
    if mirror:
        os.environ['HF_ENDPOINT'] = mirror
        logger.info(f"使用镜像源: {mirror}")
    
    logger.info(f"正在从HuggingFace下载 {repo_type}: {repo_id}")
    
    local_path = Path(local_dir) / repo_id.replace('/', '_')
    
    snapshot_download(
        repo_id=repo_id,
        repo_type=repo_type,
        revision=revision,
        local_dir=str(local_path),
        token=token,
        allow_patterns=allow_patterns,
        ignore_patterns=ignore_patterns,
    )
    
    logger.info(f"HuggingFace下载完成: {local_path}")
    return str(local_path)


def download_from_modelscope(
    model_id: str,
    local_dir: str,
    revision: Optional[str] = None,
    include_patterns: Optional[list[str]] = None,
    exclude_patterns: Optional[list[str]] = None,
) -> str:
    """从ModelScope下载模型"""
    try:
        from modelscope.hub.snapshot_download import snapshot_download
    except ImportError:
        raise ImportError("请安装 modelscope: pip install modelscope")
    
    logger.info(f"正在从ModelScope下载模型: {model_id}")
    
    local_path = Path(local_dir) / model_id.replace('/', '_')
    
    snapshot_download(
        model_id=model_id,
        revision=revision,
        local_dir=str(local_path),
        allow_file_pattern=include_patterns,
        ignore_file_pattern=exclude_patterns,
    )
    
    logger.info(f"ModelScope下载完成: {local_path}")
    return str(local_path)


def stream_download_upload_modelscope(
    model_id: str,
    s3_url: str,
    s3_config: dict,
    revision: Optional[str] = None,
    resume: bool = False,
) -> str:
    """逐文件下载ModelScope模型并上传到S3，节省本地空间
    
    Args:
        resume: 是否启用断点续传，跳过已上传的文件
    """
    try:
        from modelscope.hub.api import HubApi
        from modelscope.hub.file_download import model_file_download
    except ImportError:
        raise ImportError("请安装 modelscope: pip install modelscope")
    
    import tempfile
    import requests
    from tqdm import tqdm
    
    logger.info(f"正在从ModelScope获取模型信息: {model_id}")
    
    # 获取模型信息和文件列表
    api = HubApi()
    model_info = api.get_model(model_id)
    
    # 从ModelInfos中获取safetensor文件列表
    files = []
    if 'ModelInfos' in model_info and 'safetensor' in model_info['ModelInfos']:
        safetensor_info = model_info['ModelInfos']['safetensor']
        if 'files' in safetensor_info:
            files = [f['name'] for f in safetensor_info['files']]
    
    # 添加常见的配置文件
    common_files = [
        'config.json', 'tokenizer.json', 'tokenizer_config.json',
        'vocab.json', 'merges.txt', 'special_tokens_map.json',
        'generation_config.json', 'model.safetensors.index.json',
        'README.md', 'LICENSE', 'configuration.json'
    ]
    
    # 检查这些文件是否存在
    for cf in common_files:
        if cf not in files:
            try:
                file_url = f"https://modelscope.cn/models/{model_id}/resolve/master/{cf}"
                resp = requests.head(file_url, timeout=5)
                if resp.status_code == 200:
                    files.append(cf)
            except:
                pass
    
    logger.info(f"模型包含 {len(files)} 个文件: {files}")
    
    if not files:
        raise ValueError("无法获取模型文件列表")
    
    # S3配置
    bucket, key_prefix = parse_s3_url(s3_url)
    endpoint_url = s3_config.get('endpoint_url')
    region = s3_config.get('region_name') or 'us-east-1'
    access_key = s3_config.get('aws_access_key_id')
    secret_key = s3_config.get('aws_secret_access_key')
    
    if not endpoint_url or not access_key or not secret_key:
        raise ValueError("S3配置不完整，请检查endpoint_url, access_key, secret_key")
    
    # 如果启用resume，列出已上传的文件
    existing_files = set()
    if resume:
        logger.info("检查已上传的文件...")
        existing_files = _list_s3_files(bucket, key_prefix, endpoint_url, access_key, secret_key, region)
        if existing_files:
            logger.info(f"已上传 {len(existing_files)} 个文件: {list(existing_files)[:5]}...")
        else:
            logger.info("没有已上传的文件")
    
    # 创建临时目录
    tmp_dir = tempfile.mkdtemp(prefix='model_sync_stream_')
    
    uploaded_files = []
    skipped_files = []
    
    for i, file_path in enumerate(files):
        logger.info(f"[{i+1}/{len(files)}] 处理文件: {file_path}")
        
        # 如果resume且文件已存在，跳过
        if resume and file_path in existing_files:
            logger.info(f"文件已存在，跳过: {file_path}")
            skipped_files.append(file_path)
            continue
        
        # 直接从ModelScope下载文件
        local_file = os.path.join(tmp_dir, os.path.basename(file_path))
        file_url = f"https://modelscope.cn/models/{model_id}/resolve/master/{file_path}"
        
        logger.info(f"下载: {file_url}")
        
        # 添加重试机制
        max_retries = 5
        retry_count = 0
        download_success = False
        
        while retry_count < max_retries and not download_success:
            try:
                if retry_count > 0:
                    logger.info(f"第 {retry_count + 1} 次重试下载: {file_path}")
                
                response = requests.get(file_url, stream=True, timeout=300)
                response.raise_for_status()
                
                total_size = int(response.headers.get('content-length', 0))
                
                with open(local_file, 'wb') as f:
                    with tqdm(total=total_size, unit='B', unit_scale=True, desc=f'下载 {os.path.basename(file_path)}') as pbar:
                        for chunk in response.iter_content(chunk_size=8192):
                            if chunk:
                                f.write(chunk)
                                pbar.update(len(chunk))
                
                # 验证下载完整性
                downloaded_size = os.path.getsize(local_file)
                if total_size > 0 and downloaded_size != total_size:
                    raise Exception(f"下载不完整: {downloaded_size} != {total_size}")
                
                download_success = True
            except Exception as e:
                retry_count += 1
                if retry_count < max_retries:
                    import time
                    wait_time = retry_count * 5  # 递增等待时间
                    logger.warning(f"下载失败 {file_path}: {e}，{wait_time}秒后重试...")
                    time.sleep(wait_time)
                    # 删除不完整的文件
                    if os.path.exists(local_file):
                        os.remove(local_file)
                else:
                    logger.error(f"下载失败，已重试{max_retries}次: {file_path}: {e}")
                    continue
        
        if not download_success or not os.path.exists(local_file):
            logger.error(f"文件下载失败，跳过: {file_path}")
            continue
        
        file_size = os.path.getsize(local_file)
        logger.info(f"文件大小: {file_size / 1024 / 1024:.1f}MB")
        
        # 上传到S3
        s3_key = f"{key_prefix}/{file_path}" if key_prefix else file_path
        s3_key = s3_key.lstrip('/')
        
        _upload_single_file(
            local_file, bucket, s3_key, 
            endpoint_url, access_key, secret_key, region
        )
        
        uploaded_files.append(file_path)
        logger.info(f"上传成功: s3://{bucket}/{s3_key}")
        
        # 删除本地文件释放空间
        os.remove(local_file)
        logger.info(f"已删除本地文件，释放空间")
    
    # 清理临时目录
    shutil.rmtree(tmp_dir, ignore_errors=True)
    
    final_s3_path = f"s3://{bucket}/{key_prefix}"
    if skipped_files:
        logger.info(f"上传完成: {len(uploaded_files)} 新上传, {len(skipped_files)} 跳过")
    logger.info(f"所有文件上传完成: {final_s3_path}")
    return final_s3_path


def _sign_request(
    method: str,
    bucket: str,
    s3_key: str,
    endpoint_url: str,
    access_key: str,
    secret_key: str,
    region: str,
    query_string: str = '',
    extra_headers: dict = None
) -> dict:
    """生成AWS V4签名头"""
    import hashlib
    import hmac
    import datetime
    
    now = datetime.datetime.utcnow()
    amz_date = now.strftime('%Y%m%dT%H%M%SZ')
    date_stamp = now.strftime('%Y%m%d')
    payload_hash = 'UNSIGNED-PAYLOAD'
    
    host = endpoint_url.replace('https://', '').replace('http://', '')
    
    canonical_uri = f'/{bucket}/{s3_key}'
    
    # 构建规范头
    headers_dict = {
        'host': host,
        'x-amz-content-sha256': payload_hash,
        'x-amz-date': amz_date,
    }
    if extra_headers:
        for k, v in extra_headers.items():
            headers_dict[k.lower()] = str(v)
    
    sorted_headers = sorted(headers_dict.items())
    canonical_headers = ''.join(f'{k}:{v}\n' for k, v in sorted_headers)
    signed_headers = ';'.join(k for k, _ in sorted_headers)
    
    canonical_request = f'{method}\n{canonical_uri}\n{query_string}\n{canonical_headers}\n{signed_headers}\n{payload_hash}'
    
    algorithm = 'AWS4-HMAC-SHA256'
    credential_scope = f'{date_stamp}/{region}/s3/aws4_request'
    string_to_sign = f'{algorithm}\n{amz_date}\n{credential_scope}\n{hashlib.sha256(canonical_request.encode()).hexdigest()}'
    
    def sign(key, msg):
        return hmac.new(key, msg.encode(), hashlib.sha256).digest()
    
    k_date = sign(('AWS4' + secret_key).encode(), date_stamp)
    k_region = sign(k_date, region)
    k_service = sign(k_region, 's3')
    k_signing = sign(k_service, 'aws4_request')
    signature = hmac.new(k_signing, string_to_sign.encode(), hashlib.sha256).hexdigest()
    
    result_headers = {
        'Host': host,
        'X-Amz-Date': amz_date,
        'X-Amz-Content-SHA256': payload_hash,
        'Authorization': f'{algorithm} Credential={access_key}/{credential_scope}, SignedHeaders={signed_headers}, Signature={signature}'
    }
    if extra_headers:
        result_headers.update(extra_headers)
    
    return result_headers


def _upload_single_file(
    file_path: str, 
    bucket: str, 
    s3_key: str,
    endpoint_url: str,
    access_key: str,
    secret_key: str,
    region: str,
    max_single_size: int = 100 * 1024 * 1024  # 100MB
):
    """上传单个文件到S3，支持分块上传"""
    import requests
    from tqdm import tqdm
    import xml.etree.ElementTree as ET
    import uuid
    
    file_size = os.path.getsize(file_path)
    filename = os.path.basename(file_path)
    
    # 如果文件小于100MB，使用普通上传
    if file_size <= max_single_size:
        headers = _sign_request('PUT', bucket, s3_key, endpoint_url, access_key, secret_key, region)
        url = f'{endpoint_url}/{bucket}/{s3_key}'
        
        with open(file_path, 'rb') as f:
            with tqdm(total=file_size, unit='B', unit_scale=True, desc=f'上传 {filename}') as pbar:
                def read_chunk():
                    while True:
                        chunk = f.read(8 * 1024 * 1024)
                        if not chunk:
                            break
                        pbar.update(len(chunk))
                        yield chunk
                
                response = requests.put(url, data=read_chunk(), headers=headers, timeout=300)
        
        if response.status_code not in [200, 201, 204]:
            raise Exception(f'上传失败: {response.status_code} - {response.text}')
        return
    
    # 大文件使用分块上传
    logger.info(f"文件大于100MB，使用分块上传: {filename}")
    
    part_size = 100 * 1024 * 1024  # 每块100MB
    total_parts = (file_size + part_size - 1) // part_size
    
    # 1. 初始化分块上传
    upload_id = str(uuid.uuid4())
    
    # 使用POST请求初始化
    url = f'{endpoint_url}/{bucket}/{s3_key}?uploads'
    headers = _sign_request('POST', bucket, s3_key, endpoint_url, access_key, secret_key, region, query_string='uploads=')
    
    response = requests.post(url, headers=headers, timeout=30)
    if response.status_code != 200:
        raise Exception(f'初始化分块上传失败: {response.status_code} - {response.text}')
    
    # 解析获取 upload_id
    try:
        root = ET.fromstring(response.text)
        upload_id = root.find('{http://s3.amazonaws.com/doc/2006-03-01/}UploadId').text
    except:
        upload_id = response.text.strip()
    
    logger.info(f"分块上传ID: {upload_id}, 共 {total_parts} 块")
    
    # 2. 上传各个分块
    parts = []
    with open(file_path, 'rb') as f:
        with tqdm(total=file_size, unit='B', unit_scale=True, desc=f'分块上传 {filename}') as pbar:
            for part_num in range(1, total_parts + 1):
                part_data = f.read(part_size)
                if not part_data:
                    break
                
                part_url = f'{endpoint_url}/{bucket}/{s3_key}?partNumber={part_num}&uploadId={upload_id}'
                query_str = f'partNumber={part_num}&uploadId={upload_id}'
                part_headers = _sign_request('PUT', bucket, s3_key, endpoint_url, access_key, secret_key, region, query_string=query_str)
                
                resp = requests.put(part_url, data=part_data, headers=part_headers, timeout=300)
                
                if resp.status_code != 200:
                    raise Exception(f'上传分块 {part_num} 失败: {resp.status_code} - {resp.text}')
                
                # 获取ETag
                etag = resp.headers.get('ETag', '').strip('"')
                parts.append((part_num, etag))
                
                pbar.update(len(part_data))
    
    # 3. 完成分块上传
    complete_url = f'{endpoint_url}/{bucket}/{s3_key}?uploadId={upload_id}'
    complete_xml = f'''<?xml version="1.0" encoding="UTF-8"?>
<CompleteMultipartUpload xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
{chr(10).join(f'<Part><PartNumber>{p[0]}</PartNumber><ETag>{p[1]}</ETag></Part>' for p in parts)}
</CompleteMultipartUpload>'''
    
    complete_headers = _sign_request('POST', bucket, s3_key, endpoint_url, access_key, secret_key, region, query_string=f'uploadId={upload_id}')
    complete_headers['Content-Type'] = 'application/xml'
    
    resp = requests.post(complete_url, data=complete_xml.encode(), headers=complete_headers, timeout=30)
    
    if resp.status_code not in [200, 204]:
        raise Exception(f'完成分块上传失败: {resp.status_code} - {resp.text}')
    
    logger.info(f"分块上传完成: {filename}")


def _list_s3_files(
    bucket: str,
    key_prefix: str,
    endpoint_url: str,
    access_key: str,
    secret_key: str,
    region: str
) -> set:
    """列出S3目录下已存在的文件"""
    try:
        import boto3
        from botocore.config import Config
    except ImportError:
        logger.warning("boto3未安装，无法检查已上传文件")
        return set()
    
    try:
        config = Config(
            signature_version='s3v4',
            s3={'addressing_style': 'path'}
        )
        
        s3_client = boto3.client(
            's3',
            endpoint_url=endpoint_url,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name=region or 'us-east-1',
            config=config
        )
        
        files = set()
        paginator = s3_client.get_paginator('list_objects_v2')
        
        for page in paginator.paginate(Bucket=bucket, Prefix=key_prefix):
            for obj in page.get('Contents', []):
                key = obj['Key']
                # 移除前缀，只保留相对路径
                if key_prefix and key.startswith(key_prefix):
                    rel_path = key[len(key_prefix):].lstrip('/')
                    if rel_path:  # 忽略目录本身
                        files.add(rel_path)
                else:
                    files.add(key)
        
        return files
    except Exception as e:
        logger.warning(f"列出S3文件失败: {e}")
        return set()


def stream_download_upload_huggingface(
    repo_id: str,
    s3_url: str,
    s3_config: dict,
    repo_type: str = "model",
    revision: Optional[str] = None,
    token: Optional[str] = None,
    mirror: Optional[str] = None,
    resume: bool = False,
) -> str:
    """逐文件下载HuggingFace模型并上传到S3，节省本地空间
    
    Args:
        resume: 是否启用断点续传，跳过已上传的文件
    """
    try:
        from huggingface_hub import HfApi, hf_hub_url
    except ImportError:
        raise ImportError("请安装 huggingface_hub: pip install huggingface_hub")
    
    import tempfile
    import requests
    from tqdm import tqdm
    
    # 设置镜像源
    if mirror:
        os.environ['HF_ENDPOINT'] = mirror
        logger.info(f"使用镜像源: {mirror}")
    
    logger.info(f"正在从HuggingFace获取 {repo_type} 信息: {repo_id}")
    
    # 获取模型文件列表
    api = HfApi(token=token)
    repo_info = api.repo_info(repo_id=repo_id, repo_type=repo_type, revision=revision)
    
    # 获取文件列表
    files = api.list_repo_files(repo_id=repo_id, repo_type=repo_type, revision=revision)
    
    # 过滤掉隐藏文件和大文件列表
    files = [f for f in files if not f.startswith('.')]
    
    logger.info(f"模型包含 {len(files)} 个文件")
    
    if not files:
        raise ValueError("无法获取模型文件列表")
    
    # S3配置
    bucket, key_prefix = parse_s3_url(s3_url)
    endpoint_url = s3_config.get('endpoint_url')
    region = s3_config.get('region_name') or 'us-east-1'
    access_key = s3_config.get('aws_access_key_id')
    secret_key = s3_config.get('aws_secret_access_key')
    
    if not endpoint_url or not access_key or not secret_key:
        raise ValueError("S3配置不完整，请检查endpoint_url, access_key, secret_key")
    
    # 如果启用resume，列出已上传的文件
    existing_files = set()
    if resume:
        logger.info("检查已上传的文件...")
        existing_files = _list_s3_files(bucket, key_prefix, endpoint_url, access_key, secret_key, region)
        if existing_files:
            logger.info(f"已上传 {len(existing_files)} 个文件: {list(existing_files)[:5]}...")
        else:
            logger.info("没有已上传的文件")
    
    # 创建临时目录
    tmp_dir = tempfile.mkdtemp(prefix='model_sync_hf_stream_')
    
    # 获取镜像基础URL
    base_url = mirror.rstrip('/') if mirror else "https://huggingface.co"
    
    uploaded_files = []
    skipped_files = []
    
    for i, file_path in enumerate(files):
        logger.info(f"[{i+1}/{len(files)}] 处理文件: {file_path}")
        
        # 如果resume且文件已存在，跳过
        if resume and file_path in existing_files:
            logger.info(f"文件已存在，跳过: {file_path}")
            skipped_files.append(file_path)
            continue
        
        local_file = os.path.join(tmp_dir, os.path.basename(file_path))
        
        # 构建下载URL
        file_url = f"{base_url}/{repo_id}/resolve/{revision or 'main'}/{file_path}"
        
        logger.info(f"下载: {file_url}")
        
        # 添加重试机制
        max_retries = 5
        retry_count = 0
        download_success = False
        
        while retry_count < max_retries and not download_success:
            try:
                if retry_count > 0:
                    logger.info(f"第 {retry_count + 1} 次重试下载: {file_path}")
                
                headers = {}
                if token:
                    headers['Authorization'] = f'Bearer {token}'
                
                response = requests.get(file_url, stream=True, timeout=300, headers=headers)
                response.raise_for_status()
                
                total_size = int(response.headers.get('content-length', 0))
                
                with open(local_file, 'wb') as f:
                    with tqdm(total=total_size, unit='B', unit_scale=True, desc=f'下载 {os.path.basename(file_path)}') as pbar:
                        for chunk in response.iter_content(chunk_size=8192):
                            if chunk:
                                f.write(chunk)
                                pbar.update(len(chunk))
                
                # 验证下载完整性
                downloaded_size = os.path.getsize(local_file)
                if total_size > 0 and downloaded_size != total_size:
                    raise Exception(f"下载不完整: {downloaded_size} != {total_size}")
                
                download_success = True
            except Exception as e:
                retry_count += 1
                if retry_count < max_retries:
                    import time
                    wait_time = retry_count * 5
                    logger.warning(f"下载失败 {file_path}: {e}，{wait_time}秒后重试...")
                    time.sleep(wait_time)
                    if os.path.exists(local_file):
                        os.remove(local_file)
                else:
                    logger.error(f"下载失败，已重试{max_retries}次: {file_path}: {e}")
                    continue
        
        if not download_success or not os.path.exists(local_file):
            logger.error(f"文件下载失败，跳过: {file_path}")
            continue
        
        file_size = os.path.getsize(local_file)
        logger.info(f"文件大小: {file_size / 1024 / 1024:.1f}MB")
        
        # 上传到S3
        s3_key = f"{key_prefix}/{file_path}" if key_prefix else file_path
        s3_key = s3_key.lstrip('/')
        
        _upload_single_file(
            local_file, bucket, s3_key, 
            endpoint_url, access_key, secret_key, region
        )
        
        uploaded_files.append(file_path)
        logger.info(f"上传成功: s3://{bucket}/{s3_key}")
        
        # 删除本地文件释放空间
        os.remove(local_file)
        logger.info(f"已删除本地文件，释放空间")
    
    # 清理临时目录
    shutil.rmtree(tmp_dir, ignore_errors=True)
    
    final_s3_path = f"s3://{bucket}/{key_prefix}"
    if skipped_files:
        logger.info(f"上传完成: {len(uploaded_files)} 新上传, {len(skipped_files)} 跳过")
    logger.info(f"所有文件上传完成: {final_s3_path}")
    return final_s3_path

def upload_to_s3(
    local_path: str,
    s3_url: str,
    endpoint_url: Optional[str] = None,
    aws_access_key_id: Optional[str] = None,
    aws_secret_access_key: Optional[str] = None,
    region_name: Optional[str] = None,
    recursive: bool = True,
) -> str:
    """通过S3协议上传文件或目录到网盘"""
    import hashlib
    import hmac
    import datetime
    import requests
    from tqdm import tqdm
    
    bucket, key_prefix = parse_s3_url(s3_url)
    
    if not endpoint_url:
        endpoint_url = 'https://s3.amazonaws.com'
    
    region = region_name or 'us-east-1'
    access_key = aws_access_key_id
    secret_key = aws_secret_access_key
    
    local_path = Path(local_path)
    
    def upload_file(file_path: Path, s3_key: str):
        """上传单个文件"""
        file_size = os.path.getsize(file_path)
        
        now = datetime.datetime.utcnow()
        amz_date = now.strftime('%Y%m%dT%H%M%SZ')
        date_stamp = now.strftime('%Y%m%d')
        payload_hash = 'UNSIGNED-PAYLOAD'
        
        canonical_uri = f'/{bucket}/{s3_key}'
        canonical_headers = f'host:{endpoint_url.replace("https://", "").replace("http://", "")}\nx-amz-content-sha256:{payload_hash}\nx-amz-date:{amz_date}\n'
        signed_headers = 'host;x-amz-content-sha256;x-amz-date'
        canonical_request = f'PUT\n{canonical_uri}\n\n{canonical_headers}\n{signed_headers}\n{payload_hash}'
        
        algorithm = 'AWS4-HMAC-SHA256'
        credential_scope = f'{date_stamp}/{region}/s3/aws4_request'
        string_to_sign = f'{algorithm}\n{amz_date}\n{credential_scope}\n{hashlib.sha256(canonical_request.encode()).hexdigest()}'
        
        def sign(key, msg):
            return hmac.new(key, msg.encode(), hashlib.sha256).digest()
        
        k_date = sign(('AWS4' + secret_key).encode(), date_stamp)
        k_region = sign(k_date, region)
        k_service = sign(k_region, 's3')
        k_signing = sign(k_service, 'aws4_request')
        signature = hmac.new(k_signing, string_to_sign.encode(), hashlib.sha256).hexdigest()
        
        headers = {
            'Host': endpoint_url.replace('https://', '').replace('http://', ''),
            'X-Amz-Date': amz_date,
            'X-Amz-Content-SHA256': payload_hash,
            'Authorization': f'{algorithm} Credential={access_key}/{credential_scope}, SignedHeaders={signed_headers}, Signature={signature}'
        }
        
        url = f'{endpoint_url}/{bucket}/{s3_key}'
        
        with open(file_path, 'rb') as f:
            with tqdm(total=file_size, unit='B', unit_scale=True, desc=f'上传 {os.path.basename(file_path)}') as pbar:
                def read_chunk():
                    while True:
                        chunk = f.read(8 * 1024 * 1024)
                        if not chunk:
                            break
                        pbar.update(len(chunk))
                        yield chunk
                
                response = requests.put(url, data=read_chunk(), headers=headers, timeout=300)
        
        if response.status_code not in [200, 201, 204]:
            raise Exception(f'上传失败: {response.status_code} - {response.text}')
    
    if local_path.is_file():
        s3_key = f"{key_prefix}/{local_path.name}" if key_prefix else local_path.name
        s3_key = s3_key.lstrip('/')
        upload_file(local_path, s3_key)
    elif local_path.is_dir():
        if not recursive:
            raise ValueError("上传目录需要启用 recursive=True")
        
        for file_path in local_path.rglob('*'):
            if file_path.is_file() and not file_path.name.startswith('.'):
                relative_path = file_path.relative_to(local_path)
                s3_key = f"{key_prefix}/{relative_path}" if key_prefix else str(relative_path)
                s3_key = s3_key.lstrip('/')
                upload_file(file_path, s3_key)
    else:
        raise FileNotFoundError(f"本地路径不存在: {local_path}")
    
    final_s3_path = f"s3://{bucket}/{key_prefix}"
    logger.info(f"S3上传完成: {final_s3_path}")
    return final_s3_path


# ============== CLI 命令 ==============


def download_from_url(
    url: str,
    local_dir: str,
    filename: Optional[str] = None,
) -> str:
    """从通用URL下载文件"""
    import requests
    from tqdm import tqdm
    
    logger.info(f"正在从URL下载: {url}")
    
    os.makedirs(local_dir, exist_ok=True)
    
    if filename is None:
        filename = os.path.basename(urlparse(url).path)
        if not filename:
            filename = "downloaded_file"
    
    local_path = Path(local_dir) / filename
    
    response = requests.get(url, stream=True)
    response.raise_for_status()
    
    total_size = int(response.headers.get('content-length', 0))
    
    with open(local_path, 'wb') as f:
        with tqdm(total=total_size, unit='B', unit_scale=True, desc=filename) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
    
    logger.info(f"URL下载完成: {local_path}")
    return str(local_path)


def upload_to_s3(
    local_path: str,
    s3_url: str,
    endpoint_url: Optional[str] = None,
    aws_access_key_id: Optional[str] = None,
    aws_secret_access_key: Optional[str] = None,
    region_name: Optional[str] = None,
    recursive: bool = True,
) -> str:
    """通过S3协议上传文件或目录到网盘"""
    import hashlib
    import hmac
    import datetime
    import requests
    from tqdm import tqdm
    
    bucket, key_prefix = parse_s3_url(s3_url)
    
    if not endpoint_url:
        endpoint_url = 'https://s3.amazonaws.com'
    
    region = region_name or 'us-east-1'
    access_key = aws_access_key_id
    secret_key = aws_secret_access_key
    
    def sign_request(method, bucket, key, content_length=None):
        """生成AWS V4签名 (使用UNSIGNED-PAYLOAD支持流式上传)"""
        service = 's3'
        now = datetime.datetime.utcnow()
        amz_date = now.strftime('%Y%m%dT%H%M%SZ')
        date_stamp = now.strftime('%Y%m%d')
        
        # 创建规范请求
        canonical_uri = f'/{bucket}/{key}'
        canonical_querystring = ''
        # 使用UNSIGNED-PAYLOAD避免计算整个body的SHA256
        payload_hash = 'UNSIGNED-PAYLOAD'
        
        canonical_headers = f'host:{endpoint_url.replace("https://", "").replace("http://", "")}\nx-amz-content-sha256:{payload_hash}\nx-amz-date:{amz_date}\n'
        signed_headers = 'host;x-amz-content-sha256;x-amz-date'
        
        canonical_request = f'{method}\n{canonical_uri}\n{canonical_querystring}\n{canonical_headers}\n{signed_headers}\n{payload_hash}'
        
        # 创建待签名字符串
        algorithm = 'AWS4-HMAC-SHA256'
        credential_scope = f'{date_stamp}/{region}/{service}/aws4_request'
        string_to_sign = f'{algorithm}\n{amz_date}\n{credential_scope}\n{hashlib.sha256(canonical_request.encode()).hexdigest()}'
        
        # 计算签名
        def sign(key, msg):
            return hmac.new(key, msg.encode(), hashlib.sha256).digest()
        
        k_date = sign(('AWS4' + secret_key).encode(), date_stamp)
        k_region = sign(k_date, region)
        k_service = sign(k_region, service)
        k_signing = sign(k_service, 'aws4_request')
        signature = hmac.new(k_signing, string_to_sign.encode(), hashlib.sha256).hexdigest()
        
        authorization_header = f'{algorithm} Credential={access_key}/{credential_scope}, SignedHeaders={signed_headers}, Signature={signature}'
        
        return {
            'Host': endpoint_url.replace('https://', '').replace('http://', ''),
            'X-Amz-Date': amz_date,
            'X-Amz-Content-SHA256': payload_hash,
            'Authorization': authorization_header
        }
    
    def upload_file(file_path: Path, s3_key: str):
        """上传单个文件 (流式上传)"""
        file_size = file_path.stat().st_size
        logger.info(f"上传: {file_path} ({file_size / 1024 / 1024:.1f}MB) -> s3://{bucket}/{s3_key}")
        
        try:
            headers = sign_request('PUT', bucket, s3_key)
            url = f'{endpoint_url}/{bucket}/{s3_key}'
            
            # 使用流式上传，避免一次性读取整个文件到内存
            with open(file_path, 'rb') as f:
                # 使用tqdm显示进度
                with tqdm(total=file_size, unit='B', unit_scale=True, desc=f'上传 {file_path.name}') as pbar:
                    def read_chunk():
                        while True:
                            chunk = f.read(8 * 1024 * 1024)  # 8MB chunks
                            if not chunk:
                                break
                            pbar.update(len(chunk))
                            yield chunk
                    
                    response = requests.put(url, data=read_chunk(), headers=headers, timeout=300)
            
            if response.status_code not in [200, 201, 204]:
                raise Exception(f'上传失败: {response.status_code} - {response.text}')
            
            logger.info(f"上传成功: s3://{bucket}/{s3_key}")
        except Exception as e:
            logger.error(f"上传失败: {e}")
            raise
    
    local_path = Path(local_path)
    
    if local_path.is_file():
        s3_key = f"{key_prefix}/{local_path.name}" if key_prefix else local_path.name
        s3_key = s3_key.lstrip('/')
        upload_file(local_path, s3_key)
    elif local_path.is_dir():
        if not recursive:
            raise ValueError("上传目录需要启用 recursive=True")
        
        for file_path in local_path.rglob('*'):
            if file_path.is_file() and not file_path.name.startswith('.'):
                relative_path = file_path.relative_to(local_path)
                s3_key = f"{key_prefix}/{relative_path}" if key_prefix else str(relative_path)
                s3_key = s3_key.lstrip('/')
                upload_file(file_path, s3_key)
    else:
        raise FileNotFoundError(f"本地路径不存在: {local_path}")
    
    final_s3_path = f"s3://{bucket}/{key_prefix}"
    logger.info(f"S3上传完成: {final_s3_path}")
    return final_s3_path


# ============== CLI 命令 ==============

@click.group()
@click.version_option(version='1.0.0', prog_name='model-sync')
@click.pass_context
def cli(ctx: Context):
    """模型/数据集同步工具 - 支持HuggingFace、ModelScope、URL下载并上传到S3"""
    ctx.ensure_object(dict)
    ctx.obj['config'] = load_config()


# ============== 配置管理命令 ==============

@cli.group('config', help='配置管理')
def config_group():
    pass


@config_group.command('init')
def config_init():
    """初始化配置文件"""
    config_dir = get_config_dir()
    config_dir.mkdir(parents=True, exist_ok=True)
    
    if get_config_file().exists():
        click.confirm('配置文件已存在，是否覆盖?', abort=True)
    
    default_config = {
        's3': {
            'default_bucket': '',
            'default_path': '',
            'endpoint_url': '',
            'access_key': '',
            'secret_key': '',
            'region': '',
        },
        'huggingface': {
            'token': '',
            'mirror': 'https://hf-mirror.com',
        },
        'modelscope': {
            'token': '',
        },
        'defaults': {
            'local_dir': './downloaded',
        }
    }
    
    save_config(default_config)
    click.echo(f"配置文件已创建: {get_config_file()}")
    click.echo("请编辑配置文件填入你的配置")


@config_group.command('show')
def config_show():
    """显示当前配置"""
    config = load_config()
    if not config:
        click.echo("配置文件不存在，请先运行 'model-sync config init'")
        return
    
    click.echo(f"配置文件路径: {get_config_file()}\n")
    
    import json
    click.echo(json.dumps(config, indent=2, ensure_ascii=False))


@config_group.command('set')
@click.argument('key')
@click.argument('value')
def config_set(key: str, value: str):
    """设置配置项 (格式: section.key, 如 s3.default_bucket)"""
    config = load_config()
    
    parts = key.split('.')
    if len(parts) != 2:
        click.echo("错误: key格式应为 section.key，如 s3.default_bucket")
        sys.exit(1)
    
    section, option = parts
    
    if section not in config:
        config[section] = {}
    
    config[section][option] = value
    save_config(config)
    click.echo(f"已设置 {key} = {value}")


@config_group.command('get')
@click.argument('key', required=False)
def config_get(key: Optional[str]):
    """获取配置项"""
    config = load_config()
    
    if not key:
        # 显示所有配置
        import json
        click.echo(json.dumps(config, indent=2, ensure_ascii=False))
        return
    
    parts = key.split('.')
    if len(parts) != 2:
        click.echo("错误: key格式应为 section.key，如 s3.default_bucket")
        sys.exit(1)
    
    section, option = parts
    value = config.get(section, {}).get(option, '')
    click.echo(f"{key} = {value}")


@config_group.command('path')
def config_path():
    """显示配置文件路径"""
    click.echo(str(get_config_file()))


@config_group.command('edit')
def config_edit():
    """用编辑器打开配置文件"""
    config_file = get_config_file()
    if not config_file.exists():
        click.echo("配置文件不存在，请先运行 'model-sync config init'")
        return
    
    editor = os.environ.get('EDITOR', 'nano')
    os.system(f'{editor} {config_file}')


# ============== S3配置快捷命令 ==============

@config_group.command('s3')
@click.option('--bucket', help='默认bucket')
@click.option('--path', help='默认上传路径')
@click.option('--endpoint', help='S3端点URL')
@click.option('--access-key', help='Access Key')
@click.option('--secret-key', help='Secret Key')
@click.option('--region', help='区域')
def config_s3(bucket: Optional[str], path: Optional[str], endpoint: Optional[str],
              access_key: Optional[str], secret_key: Optional[str], region: Optional[str]):
    """配置S3默认设置"""
    config = load_config()
    
    if 's3' not in config:
        config['s3'] = {}
    
    updated = []
    if bucket is not None:
        config['s3']['default_bucket'] = bucket
        updated.append(f'default_bucket={bucket}')
    if path is not None:
        config['s3']['default_path'] = path
        updated.append(f'default_path={path}')
    if endpoint is not None:
        config['s3']['endpoint_url'] = endpoint
        updated.append(f'endpoint_url={endpoint}')
    if access_key is not None:
        config['s3']['access_key'] = access_key
        updated.append('access_key=***')
    if secret_key is not None:
        config['s3']['secret_key'] = secret_key
        updated.append('secret_key=***')
    if region is not None:
        config['s3']['region'] = region
        updated.append(f'region={region}')
    
    if updated:
        save_config(config)
        click.echo(f"已更新: {', '.join(updated)}")
    else:
        click.echo("显示当前S3配置:")
        for k, v in config.get('s3', {}).items():
            if 'secret' in k or 'key' in k:
                v = '***' if v else '(未设置)'
            click.echo(f"  {k}: {v or '(未设置)'}")


# ============== HuggingFace配置快捷命令 ==============

@config_group.command('hf')
@click.option('--token', help='HuggingFace Token')
@click.option('--mirror', help='镜像源地址')
def config_hf(token: Optional[str], mirror: Optional[str]):
    """配置HuggingFace默认设置"""
    config = load_config()
    
    if 'huggingface' not in config:
        config['huggingface'] = {}
    
    updated = []
    if token is not None:
        config['huggingface']['token'] = token
        updated.append('token=***')
    if mirror is not None:
        config['huggingface']['mirror'] = mirror
        updated.append(f'mirror={mirror}')
    
    if updated:
        save_config(config)
        click.echo(f"已更新: {', '.join(updated)}")
    else:
        click.echo("显示当前HuggingFace配置:")
        for k, v in config.get('huggingface', {}).items():
            if k == 'token':
                v = '***' if v else '(未设置)'
            click.echo(f"  {k}: {v or '(未设置)'}")


# ============== 下载命令 ==============

# S3通用选项
def s3_options(func):
    """S3相关选项装饰器"""
    func = click.option('--endpoint', help='S3端点URL (用于非AWS S3)')(func)
    func = click.option('--access-key', help='S3 Access Key')(func)
    func = click.option('--secret-key', help='S3 Secret Key')(func)
    func = click.option('--region', help='S3区域')(func)
    return func


@cli.command('hf')
@click.argument('repo_id')
@click.argument('s3_url', required=False)
@click.option('--repo-type', type=click.Choice(['model', 'dataset']), default='model', help='仓库类型')
@click.option('--revision', help='分支或版本')
@click.option('--token', help='HuggingFace Token')
@click.option('--mirror', help='HuggingFace镜像源 (如 https://hf-mirror.com)')
@click.option('--allow', multiple=True, help='允许的文件模式 (可多次指定)')
@click.option('--ignore', multiple=True, help='忽略的文件模式 (可多次指定)')
@click.option('--download-only', is_flag=True, help='仅下载，不上传')
@click.option('--local-dir', help='本地保存目录')
@click.option('--keep-local', is_flag=True, help='上传后保留本地副本')
@s3_options
@click.pass_context
def hf_cmd(ctx: Context, repo_id: str, s3_url: Optional[str], repo_type: str,
           revision: Optional[str], token: Optional[str], mirror: Optional[str],
           allow: tuple, ignore: tuple,
           download_only: bool, local_dir: Optional[str], keep_local: bool,
           endpoint: Optional[str], access_key: Optional[str], secret_key: Optional[str],
           region: Optional[str]):
    """从HuggingFace下载模型或数据集"""
    config = ctx.obj['config']
    
    # 获取配置
    s3_config = get_s3_config(ctx, endpoint=endpoint, access_key=access_key, 
                              secret_key=secret_key, region=region)
    hf_config = get_hf_config(token=token, mirror=mirror)
    
    # 本地目录
    local_dir = local_dir or config.get('defaults', {}).get('local_dir', './downloaded')
    
    try:
        if download_only:
            download_from_huggingface(
                repo_id=repo_id,
                local_dir=local_dir,
                repo_type=repo_type,
                revision=revision,
                token=hf_config['token'],
                mirror=hf_config['mirror'],
                allow_patterns=list(allow) or None,
                ignore_patterns=list(ignore) or None,
            )
        else:
            # 构建S3 URL
            full_s3_url = build_s3_url(s3_url, s3_config, f"{repo_type}s/{repo_id.replace('/', '_')}")
            click.echo(f"目标地址: {full_s3_url}")
            
            with tempfile.TemporaryDirectory() as tmp_dir:
                local_path = download_from_huggingface(
                    repo_id=repo_id,
                    local_dir=tmp_dir,
                    repo_type=repo_type,
                    revision=revision,
                    token=hf_config['token'],
                    mirror=hf_config['mirror'],
                    allow_patterns=list(allow) or None,
                    ignore_patterns=list(ignore) or None,
                )
                
                upload_to_s3(
                    local_path=local_path,
                    s3_url=full_s3_url,
                    endpoint_url=s3_config['endpoint_url'],
                    aws_access_key_id=s3_config['aws_access_key_id'],
                    aws_secret_access_key=s3_config['aws_secret_access_key'],
                    region_name=s3_config['region_name'],
                )
                
                if keep_local:
                    final_dir = Path(local_dir)
                    final_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(local_path, final_dir / Path(local_path).name, dirs_exist_ok=True)
                    click.echo(f"本地副本保存在: {final_dir / Path(local_path).name}")
        
        click.echo("操作完成!")
    
    except Exception as e:
        logger.error(f"操作失败: {e}")
        sys.exit(1)


@cli.command('ms')
@click.argument('model_id')
@click.argument('s3_url', required=False)
@click.option('--revision', help='版本')
@click.option('--include', multiple=True, help='包含的文件模式 (可多次指定)')
@click.option('--exclude', multiple=True, help='排除的文件模式 (可多次指定)')
@click.option('--download-only', is_flag=True, help='仅下载，不上传')
@click.option('--local-dir', help='本地保存目录')
@click.option('--keep-local', is_flag=True, help='上传后保留本地副本')
@s3_options
@click.pass_context
def ms_cmd(ctx: Context, model_id: str, s3_url: Optional[str], revision: Optional[str],
           include: tuple, exclude: tuple, download_only: bool, local_dir: Optional[str],
           keep_local: bool, endpoint: Optional[str], access_key: Optional[str],
           secret_key: Optional[str], region: Optional[str]):
    """从ModelScope下载模型"""
    config = ctx.obj['config']
    
    s3_config = get_s3_config(ctx, endpoint=endpoint, access_key=access_key,
                              secret_key=secret_key, region=region)
    
    local_dir = local_dir or config.get('defaults', {}).get('local_dir', './downloaded')
    
    try:
        # 先下载到本地目录
        local_path = download_from_modelscope(
            model_id=model_id,
            local_dir=local_dir,
            revision=revision,
            include_patterns=list(include) or None,
            exclude_patterns=list(exclude) or None,
        )
        
        if not download_only:
            full_s3_url = build_s3_url(s3_url, s3_config, model_id.replace('/', '_'))
            click.echo(f"目标地址: {full_s3_url}")
            
            upload_to_s3(
                local_path=local_path,
                s3_url=full_s3_url,
                endpoint_url=s3_config['endpoint_url'],
                aws_access_key_id=s3_config['aws_access_key_id'],
                aws_secret_access_key=s3_config['aws_secret_access_key'],
                region_name=s3_config['region_name'],
            )
        
        click.echo("操作完成!")
    
    except Exception as e:
        logger.error(f"操作失败: {e}")
        sys.exit(1)


@cli.command('ms-stream')
@click.argument('model_id')
@click.argument('s3_url', required=False)
@click.option('--revision', help='版本')
@click.option('--resume', is_flag=True, help='断点续传，跳过已上传的文件')
@s3_options
@click.pass_context
def ms_stream_cmd(ctx: Context, model_id: str, s3_url: Optional[str], revision: Optional[str],
                  resume: bool,
                  endpoint: Optional[str], access_key: Optional[str], secret_key: Optional[str],
                  region: Optional[str]):
    """逐文件下载ModelScope模型并上传到S3（节省本地空间）"""
    config = ctx.obj['config']
    
    s3_config = get_s3_config(ctx, endpoint=endpoint, access_key=access_key,
                              secret_key=secret_key, region=region)
    
    try:
        full_s3_url = build_s3_url(s3_url, s3_config, model_id.replace('/', '_'))
        click.echo(f"目标地址: {full_s3_url}")
        
        stream_download_upload_modelscope(
            model_id=model_id,
            s3_url=full_s3_url,
            s3_config=s3_config,
            revision=revision,
            resume=resume,
        )
        
        click.echo("操作完成!")
    
    except Exception as e:
        logger.error(f"操作失败: {e}")
        sys.exit(1)


@cli.command('hf-stream')
@click.argument('repo_id')
@click.argument('s3_url', required=False)
@click.option('--repo-type', type=click.Choice(['model', 'dataset']), default='model', help='仓库类型')
@click.option('--revision', help='分支或版本')
@click.option('--token', help='HuggingFace Token')
@click.option('--mirror', help='HuggingFace镜像源 (如 https://hf-mirror.com)')
@click.option('--resume', is_flag=True, help='断点续传，跳过已上传的文件')
@s3_options
@click.pass_context
def hf_stream_cmd(ctx: Context, repo_id: str, s3_url: Optional[str], repo_type: str,
                  revision: Optional[str], token: Optional[str], mirror: Optional[str],
                  resume: bool,
                  endpoint: Optional[str], access_key: Optional[str], secret_key: Optional[str],
                  region: Optional[str]):
    """逐文件下载HuggingFace模型并上传到S3（节省本地空间）"""
    config = ctx.obj['config']
    
    s3_config = get_s3_config(ctx, endpoint=endpoint, access_key=access_key,
                              secret_key=secret_key, region=region)
    
    # 获取HF配置
    if not mirror:
        mirror = config.get('huggingface', {}).get('mirror', 'https://hf-mirror.com')
    
    if not token:
        token = config.get('huggingface', {}).get('token') or os.environ.get('HF_TOKEN')
    
    try:
        full_s3_url = build_s3_url(s3_url, s3_config, repo_id.replace('/', '_'))
        click.echo(f"目标地址: {full_s3_url}")
        
        stream_download_upload_huggingface(
            repo_id=repo_id,
            s3_url=full_s3_url,
            s3_config=s3_config,
            repo_type=repo_type,
            revision=revision,
            token=token,
            mirror=mirror,
            resume=resume,
        )
        
        click.echo("操作完成!")
    
    except Exception as e:
        logger.error(f"操作失败: {e}")
        sys.exit(1)


@cli.command('url')
@click.argument('url')
@click.argument('s3_url', required=False)
@click.option('--filename', help='保存的文件名')
@click.option('--download-only', is_flag=True, help='仅下载，不上传')
@click.option('--local-dir', help='本地保存目录')
@click.option('--keep-local', is_flag=True, help='上传后保留本地副本')
@s3_options
@click.pass_context
def url_cmd(ctx: Context, url: str, s3_url: Optional[str], filename: Optional[str],
            download_only: bool, local_dir: Optional[str], keep_local: bool,
            endpoint: Optional[str], access_key: Optional[str], secret_key: Optional[str],
            region: Optional[str]):
    """从URL下载文件"""
    config = ctx.obj['config']
    
    s3_config = get_s3_config(ctx, endpoint=endpoint, access_key=access_key,
                              secret_key=secret_key, region=region)
    
    local_dir = local_dir or config.get('defaults', {}).get('local_dir', './downloaded')
    
    try:
        if download_only:
            download_from_url(
                url=url,
                local_dir=local_dir,
                filename=filename,
            )
        else:
            # 从URL提取文件名
            if not filename:
                filename = os.path.basename(urlparse(url).path) or "downloaded_file"
            
            full_s3_url = build_s3_url(s3_url, s3_config, f"files/{filename}")
            click.echo(f"目标地址: {full_s3_url}")
            
            with tempfile.TemporaryDirectory() as tmp_dir:
                local_path = download_from_url(
                    url=url,
                    local_dir=tmp_dir,
                    filename=filename,
                )
                
                upload_to_s3(
                    local_path=local_path,
                    s3_url=full_s3_url,
                    endpoint_url=s3_config['endpoint_url'],
                    aws_access_key_id=s3_config['aws_access_key_id'],
                    aws_secret_access_key=s3_config['aws_secret_access_key'],
                    region_name=s3_config['region_name'],
                    recursive=False,
                )
                
                if keep_local:
                    final_dir = Path(local_dir)
                    final_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(local_path, final_dir / Path(local_path).name)
                    click.echo(f"本地副本保存在: {final_dir / Path(local_path).name}")
        
        click.echo("操作完成!")
    
    except Exception as e:
        logger.error(f"操作失败: {e}")
        sys.exit(1)


@cli.command('upload')
@click.argument('local_path')
@click.argument('s3_url', required=False)
@s3_options
@click.pass_context
def upload_cmd(ctx: Context, local_path: str, s3_url: Optional[str],
               endpoint: Optional[str], access_key: Optional[str], secret_key: Optional[str],
               region: Optional[str]):
    """上传本地文件或目录到S3"""
    s3_config = get_s3_config(ctx, endpoint=endpoint, access_key=access_key,
                              secret_key=secret_key, region=region)
    
    path = Path(local_path)
    suffix = path.name
    
    try:
        full_s3_url = build_s3_url(s3_url, s3_config, suffix)
        click.echo(f"目标地址: {full_s3_url}")
        
        upload_to_s3(
            local_path=local_path,
            s3_url=full_s3_url,
            endpoint_url=s3_config['endpoint_url'],
            aws_access_key_id=s3_config['aws_access_key_id'],
            aws_secret_access_key=s3_config['aws_secret_access_key'],
            region_name=s3_config['region_name'],
        )
        
        click.echo("上传完成!")
    
    except Exception as e:
        logger.error(f"操作失败: {e}")
        sys.exit(1)


if __name__ == '__main__':
    cli()