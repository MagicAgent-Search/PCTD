import os
from openai import OpenAI, AsyncOpenAI
import httpx
import json
import logging
import time
import asyncio


logger = logging.getLogger(__name__)

# # 配置代理
# proxies = {'http://': 'http://your-proxy.example.com:8080',
#            'https://': 'http://your-proxy.example.com:8080'}
# http_client = httpx.Client(proxy='http://your-proxy.example.com:8080')


# LLM API 配置（请替换为实际值）
_HONOR_API_KEY = "YOUR_API_KEY"
_HONOR_BASE_URL = "https://your-api-endpoint.example.com/v1"

client = OpenAI(
    api_key=_HONOR_API_KEY,
    base_url=_HONOR_BASE_URL,
)

async_client = AsyncOpenAI(
    api_key=_HONOR_API_KEY,
    base_url=_HONOR_BASE_URL,
)


def call_llm(prompt,  
             temperature=0.0, max_tokens=32000, max_retries=3, timeout=120, response_format="text",
             model="your-model"):
    """
    调用大模型接口（使用 OpenAI 兼容接口，支持多种模型）

    Args:
        prompt: 提示词
        service_id: 服务 ID（已废弃，仅保留兼容性）
        url_suffix: URL 后缀（已废弃）
        temperature: 温度参数 (0.0-1.0)，控制输出随机性
                    - 较低值 (0.1-0.3)：输出更确定、保守，适合精确任务
                    - 中等值 (0.5-0.7)：平衡创造性和准确性
                    - 较高值 (0.8-1.0)：输出更多样、创造性，适合创意任务
        max_tokens: 最大生成长度，避免输出被截断
        max_retries: 最大重试次数
        timeout: 超时时间（秒）
        response_format: 响应格式，"text" 或 "json"
        model: 模型名称，默认为 qwen-plus

    Returns:
        模型响应文本，失败返回 None
    """
    # 如果是 JSON 格式，在 prompt 中添加格式要求
    actual_prompt = prompt
    if response_format == "json":
        actual_prompt = prompt + "\n\n请以 JSON 格式输出，不要包含任何其他文本。"

    for attempt in range(max_retries):
        try:
            logger.info(f"正在调用模型 API (第 {attempt + 1}/{max_retries} 次尝试)...")
            start_time = time.time()
            
            completion = client.chat.completions.create(
                model=model,
                messages=[
                    {'role': 'system', 'content': ""},
                    {'role': 'user', 'content': actual_prompt}
                ],
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            elapsed_time = time.time() - start_time
            rt_val = completion.choices[0].message.content
            
            logger.info(f"API 调用成功，耗时：{elapsed_time:.2f} 秒")
            logger.info(f"返回文本长度：{len(rt_val)} 字符")
            logger.info(f"API 响应：{rt_val[:200]}...")
            
            return rt_val

        except Exception as e:
            logger.error(f"API 调用失败 (第 {attempt + 1}/{max_retries} 次): {e}")
            time.sleep(2)
            if attempt == max_retries - 1:
                logger.error("所有重试均已失败")
                return None
    print("1")
    return None


async def call_llm_async(prompt,
                          temperature=0.0, max_tokens=32000, max_retries=3, timeout=120,
                          response_format="text", model="your-model"):
    """
    异步调用大模型接口（使用 AsyncOpenAI 原生异步，真并发）
    
    Args:
        prompt: 提示词
        temperature: 温度参数 (0.0-1.0)
        max_tokens: 最大生成长度
        max_retries: 最大重试次数
        timeout: 超时时间（秒）
        response_format: 响应格式，"text" 或 "json"
        model: 模型名称
    
    Returns:
        模型响应文本，失败返回 None
    """
    actual_prompt = prompt
    if response_format == "json":
        actual_prompt = prompt + "\n\n请以 JSON 格式输出，不要包含任何其他文本。"

    for attempt in range(max_retries):
        try:
            logger.info(f"[Async] 正在调用模型 API (第 {attempt + 1}/{max_retries} 次尝试)...")
            start_time = time.time()
            
            completion = await async_client.chat.completions.create(
                model=model,
                messages=[
                    {'role': 'system', 'content': ""},
                    {'role': 'user', 'content': actual_prompt}
                ],
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            elapsed_time = time.time() - start_time
            rt_val = completion.choices[0].message.content
            
            logger.info(f"[Async] API 调用成功，耗时：{elapsed_time:.2f} 秒")
            logger.info(f"[Async] 返回文本长度：{len(rt_val)} 字符")
            
            return rt_val

        except Exception as e:
            logger.error(f"[Async] API 调用失败 (第 {attempt + 1}/{max_retries} 次): {e}")
            await asyncio.sleep(2)
            if attempt == max_retries - 1:
                logger.error("[Async] 所有重试均已失败")
                return None
    return None
if __name__ == "__main__":
    prompt = """ prompt """

    # 测试不同温度参数
    print("测试 temperature=0.3:")
    result = call_llm(prompt, temperature=0.3)
    print(result)
    print("\n" + "="*50 + "\n")
    
    print("测试 temperature=0.8:")
    result = call_llm(prompt, temperature=0.8)
    print(result)
