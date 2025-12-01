import asyncio

import aiohttp
from typing import Any, Dict, Optional
import config


class ApiClient:

    def __init__(self):
        self.session: Optional[aiohttp.ClientSession] = None
        self.go_api_url = config.GO_API_URL
        self.go_api_key = config.GO_API_KEY

        if not self.go_api_url:
            raise ValueError("GO_API_URL not set in config")
        if not self.go_api_key:
            raise ValueError("GO_API_KEY not set in config")

    async def initialize(self):
        if self.session is None or self.session.closed:
            connector = aiohttp.TCPConnector(
                limit=100,
                limit_per_host=30,
                ttl_dns_cache=300,
                force_close=False,
                enable_cleanup_closed=True,
                keepalive_timeout=15,
            )

            timeout = aiohttp.ClientTimeout(
                total=60,
                connect=10,
                sock_read=30,
                sock_connect=10,
            )

            self.session = aiohttp.ClientSession(
                connector=connector,
                timeout=timeout,
                headers={
                    "X-Service-Token": self.go_api_key,
                    "Content-Type": "application/json"
                },
                raise_for_status=False,
            )

    async def close(self):
        if self.session and not self.session.closed:
            await self.session.close()
            await asyncio.sleep(0.25)

    async def get(self, endpoint: str, params: Optional[Dict] = None) -> Dict[str, Any]:
        url = f"{self.go_api_url}{endpoint}"
        try:
            async with self.session.get(url, params=params) as response:
                response.raise_for_status()
                return await response.json()

        except aiohttp.ClientResponseError as e:
            print(f"GET {endpoint} failed: {e.status} - {e.message}")
            raise
        except Exception as e:
            print(f"GET {endpoint} error: {e}")
            raise

    async def post(self, endpoint: str, data: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self.go_api_url}{endpoint}"

        try:
            async with self.session.post(url, json=data) as response:
                response.raise_for_status()
                return await response.json()

        except aiohttp.ClientResponseError as e:
            print(f"POST {endpoint} failed: {e.status} - {e.message}")
            raise
        except Exception as e:
            print(f"POST {endpoint} error: {e}")
            raise

    async def patch(self, endpoint: str, data: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self.go_api_url}{endpoint}"

        try:
            async with self.session.patch(url, json=data) as response:
                response.raise_for_status()
                return await response.json()

        except aiohttp.ClientResponseError as e:
            print(f"PATCH {endpoint} failed: {e.status} - {e.message}")
            raise
        except Exception as e:
            print(f"PATCH {endpoint} error: {e}")
            raise

    async def delete(self, endpoint: str) -> Dict[str, Any]:
        url = f"{self.go_api_url}{endpoint}"

        try:
            async with self.session.delete(url) as response:
                response.raise_for_status()
                return await response.json()

        except aiohttp.ClientResponseError as e:
            print(f"DELETE {endpoint} failed: {e.status} - {e.message}")
            raise
        except Exception as e:
            print(f"DELETE {endpoint} error: {e}")
            raise


api_client = ApiClient()