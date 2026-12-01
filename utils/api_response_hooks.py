import logging

import httpx


logger = logging.getLogger(__name__)


class APIResponseHooks:

    @staticmethod
    def _classify_response(response: httpx.Response) -> None:

        if response.status_code != 429:
            return

        try:
            payload = response.json()
        except ValueError:
            return

        if not isinstance(payload, dict):
            return

        error = payload.get("error")

        if not isinstance(error, dict):
            return

        if (
            error.get("code") == "insufficient_quota"
            or error.get("type") == "insufficient_quota"
        ):
            response.headers["x-should-retry"] = "false"

            logger.error(
                "Insufficient API quota | Retry disabled"
            )

    def after_response(
        self,
        response: httpx.Response,
    ) -> None:

        if response.status_code == 429:
            response.read()
            self._classify_response(response)

    async def after_response_async(
        self,
        response: httpx.Response,
    ) -> None:

        if response.status_code == 429:
            await response.aread()
            self._classify_response(response)