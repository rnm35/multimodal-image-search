"""boto3 clients, made lazily: boto3 is imported only by code paths that use AWS."""

# boto3 ships no type information.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false

from __future__ import annotations

from typing import Any


def client(service: str) -> Any:
    import boto3  # pyright: ignore[reportMissingTypeStubs]

    return boto3.client(service)


def ssm_secret(name: str) -> str:
    """A SecureString parameter's value, decrypted."""
    reply: dict[str, Any] = client("ssm").get_parameter(Name=name, WithDecryption=True)
    return str(reply["Parameter"]["Value"])
