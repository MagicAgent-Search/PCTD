"""
模型客户端 - 通过OpenAI兼容接口调用大模型
支持本地vLLM和云端API两种方式
"""

import time
import httpx
from typing import Dict, List, Any, Optional
import logging

logger = logging.getLogger(__name__)


class ModelClientError(Exception):
    """模型客户端异常"""
    pass


class ModelClient:
    """OpenAI兼容接口的模型客户端

    支持两种模型类型:
    - cloud_api: 云端API（通过代理）
    - openai_compatible: 标准OpenAI兼容接口（本地vLLM等，不走代理）
    """

    def __init__(self, config: Dict[str, Any], global_config: Optional[Dict[str, Any]] = None):
        """
        初始化模型客户端

        Args:
            config: 单个模型配置字典，包含:
                - name: 模型名称
                - api_base: API基础URL（可选，优先于全局配置）
                - api_key: API密钥（可选，优先于全局配置）
                - model_type: "cloud_api" | "openai_compatible"
                - timeout: 请求超时时间
                - max_tokens: 最大生成token数
                - temperature: 生成温度
            global_config: 全局配置字典（可选），包含cloud_api共享配置:
                - base_url: 云端API基础URL
                - api_key: 云端API密钥
                - proxy: 代理地址
        """
        self.name = config["name"]
        self.model_type = config.get("model_type", "openai_compatible")
        self.timeout = config.get("timeout", 120)
        self.max_tokens = config.get("max_tokens", 2048)
        self.temperature = config.get("temperature", 0.0)

        global_config = global_config or {}

        # 确定api_base和api_key：模型级配置优先于全局配置
        if self.model_type == "cloud_api":
            self.api_base = config.get("api_base", global_config.get("base_url",
                "https://dashscope.aliyuncs.com/compatible-mode/v1"))
            self.api_key = config.get("api_key", global_config.get("api_key", "EMPTY"))
            proxy_url = config.get("proxy", global_config.get("proxy"))
        else:
            self.api_base = config["api_base"].rstrip("/")
            self.api_key = config.get("api_key", "EMPTY")
            proxy_url = config.get("proxy")

        # 构建http_client（代理配置）
        http_client = None
        if proxy_url:
            http_client = httpx.Client(proxies=proxy_url)
            logger.info(f"模型 {self.name} 使用代理: {proxy_url}")

        # 使用OpenAI SDK创建客户端
        from openai import OpenAI
        self._client = OpenAI(
            api_key=self.api_key,
            base_url=self.api_base,
            http_client=http_client,
            timeout=self.timeout,
        )

        logger.info(f"初始化模型客户端: {self.name} [{self.model_type}] @ {self.api_base}")

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        """
        发送聊天请求并返回响应

        Args:
            messages: 消息列表，格式为 [{"role": "user/assistant/system", "content": "..."}]
            temperature: 生成温度（可选，覆盖默认值）
            max_tokens: 最大生成token数（可选，覆盖默认值）
            **kwargs: 其他参数

        Returns:
            模型生成的文本响应

        Raises:
            ModelClientError: 请求失败时抛出
        """
        try:
            completion = self._client.chat.completions.create(
                model=self.name,
                messages=messages,
                temperature=temperature if temperature is not None else self.temperature,
                max_tokens=max_tokens if max_tokens is not None else self.max_tokens,
                **kwargs
            )

            content = completion.choices[0].message.content
            return content

        except Exception as e:
            raise ModelClientError(f"模型 {self.name} 请求失败: {str(e)}")

    def chat_with_retry(
        self,
        messages: List[Dict[str, str]],
        retry_times: int = 3,
        retry_delay: float = 2.0,
        use_backoff: bool = False,
        **kwargs
    ) -> str:
        """
        带重试机制的聊天请求

        Args:
            messages: 消息列表
            retry_times: 重试次数
            retry_delay: 重试间隔（秒），use_backoff=True时为基础间隔
            use_backoff: 是否使用线性退避（retry_delay * (attempt + 1)）
            **kwargs: 传递给chat方法的其他参数

        Returns:
            模型生成的文本响应

        Raises:
            ModelClientError: 所有重试都失败后抛出
        """
        last_error = None

        for attempt in range(retry_times + 1):
            try:
                return self.chat(messages, **kwargs)
            except ModelClientError as e:
                last_error = e
                if attempt < retry_times:
                    logger.warning(
                        f"模型 {self.name} 请求失败 (尝试 {attempt + 1}/{retry_times + 1}): {e}"
                    )
                    if use_backoff:
                        time.sleep(retry_delay * (attempt + 1))
                    else:
                        time.sleep(retry_delay)
                else:
                    logger.error(f"模型 {self.name} 所有重试均失败: {e}")

        raise last_error

    def validate_connection(self) -> bool:
        """
        验证模型连接是否正常

        Returns:
            True表示连接正常，False表示连接失败
        """
        try:
            response = self.chat(
                messages=[{"role": "user", "content": "你好"}],
                max_tokens=10
            )
            logger.info(f"模型 {self.name} 连接验证成功")
            return True
        except Exception as e:
            logger.error(f"模型 {self.name} 连接验证失败: {e}")
            return False

    def __repr__(self) -> str:
        return f"ModelClient(name='{self.name}', type='{self.model_type}', api_base='{self.api_base}')"


def create_model_clients(config: Dict[str, Any]) -> List[ModelClient]:
    """
    根据配置创建多个模型客户端

    支持全局cloud_api配置（共享base_url和api_key），
    模型级配置可覆盖全局配置。

    Args:
        config: 配置字典，包含 "judge_models" 列表和可选的 "cloud_api" 全局配置

    Returns:
        ModelClient实例列表
    """
    clients = []
    global_config = config.get("cloud_api", {})

    for model_config in config.get("judge_models", []):
        try:
            client = ModelClient(model_config, global_config=global_config)
            clients.append(client)
        except Exception as e:
            logger.error(f"创建模型客户端失败 ({model_config.get('name')}): {e}")

    logger.info(f"成功创建 {len(clients)} 个模型客户端")
    return clients
