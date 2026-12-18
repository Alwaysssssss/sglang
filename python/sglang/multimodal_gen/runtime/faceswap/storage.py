# SPDX-License-Identifier: Apache-2.0
"""Request-scoped FaceSwap transfers. Credentials stay on the HTTP controller."""

import os
import re
from contextlib import closing
from datetime import datetime
from pathlib import PurePosixPath
from urllib.parse import quote, unquote, urlsplit

import requests
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    model_validator,
)

_CHUNK = 1024 * 1024
_BUCKET = r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,254}$"


def _parse_url(value):
    try:
        url = urlsplit(value)
        if url.port == 0:
            raise ValueError
        return url
    except ValueError:
        # urlsplit can include parts of a signed URL in its exception.
        raise ValueError("Invalid address or port") from None


def origin(value):
    url = _parse_url(value)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username is not None
        or url.fragment
        or "\\" in value
        or any(c.isspace() or ord(c) < 32 for c in value)
    ):
        raise ValueError("Invalid HTTP(S) address")
    return f"{url.scheme}://{url.netloc.lower()}"


def allowed_origin(value):
    target = origin(value)
    allowed = os.getenv("FACESWAP_ALLOWED_ORIGINS", "").split(",")
    if target not in {item.strip().lower().rstrip("/") for item in allowed}:
        raise ValueError("Remote origin is not in FACESWAP_ALLOWED_ORIGINS")
    return target


def object_key(value):
    key = value.strip().lstrip("/")
    if (
        not key
        or "\\" in key
        or any(part in ("..", ".", "") for part in key.split("/"))
        or any(ord(c) < 32 for c in key)
    ):
        raise ValueError("Invalid object key")
    return key


class StorageConfig(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, populate_by_name=True, hide_input_in_errors=True
    )
    endpoint: str
    bucket_name: str = Field(
        pattern=_BUCKET, validation_alias=AliasChoices("bucket", "bucketName")
    )
    access_key: SecretStr = Field(
        min_length=1, validation_alias=AliasChoices("accessKey", "rootUser")
    )
    secret_key: SecretStr = Field(
        min_length=1, validation_alias=AliasChoices("secretKey", "rootPass")
    )
    secure: bool = Field(False, alias="useSSL")
    region: str = "us-east-1"
    provider: str | None = None
    prefix: str = ""

    @model_validator(mode="after")
    def normalize(self):
        endpoint = self.endpoint.strip().rstrip("/")
        if "://" not in endpoint:
            endpoint = ("https://" if self.secure else "http://") + endpoint
        self.endpoint = origin(endpoint)
        if self.endpoint != endpoint.lower():
            raise ValueError("Endpoint must be an HTTP(S) origin")
        self.prefix = self.prefix.strip().strip("/")
        if self.prefix:
            self.prefix = object_key(self.prefix)
        return self

    @property
    def cos(self):
        if self.provider is not None:
            return self.provider.lower() == "cos"
        return bool(
            re.fullmatch(
                r"(?:.+\.)?cos\.[^.]+\.myqcloud\.com", urlsplit(self.endpoint).hostname
            )
        )


def global_storage():
    if os.getenv("SGLANG_CLOUD_STORAGE_TYPE", "").lower() != "s3":
        return None
    region = os.getenv("SGLANG_S3_REGION_NAME") or "us-east-1"
    try:
        return StorageConfig(
            endpoint=os.getenv("SGLANG_S3_ENDPOINT_URL")
            or f"https://s3.{region}.amazonaws.com",
            bucket_name=os.getenv("SGLANG_S3_BUCKET_NAME", ""),
            access_key=os.getenv("SGLANG_S3_ACCESS_KEY_ID", ""),
            secret_key=os.getenv("SGLANG_S3_SECRET_ACCESS_KEY", ""),
            region=region,
        )
    except ValueError:
        raise ValueError("Invalid global S3 configuration") from None


def result_key(config, custom, job_id, suffix):
    if custom and custom.strip():
        key = str(PurePosixPath(object_key(custom)).with_suffix(suffix))
    else:
        key = f"{datetime.now():%Y/%m/%d/%H%M%S}_{job_id}{suffix}"
    if config.cos and config.prefix and not key.startswith(config.prefix + "/"):
        key = f"{config.prefix}/{key}"
    return key


def locate(value, config):
    """Return (bucket, key) for SDK transfers or (None, URL) for plain HTTP."""
    parsed = _parse_url(value)
    if parsed.scheme in ("http", "https"):
        target = allowed_origin(value)
        if config is None or target != config.endpoint:
            return None, value
        path = unquote(parsed.path).lstrip("/")
        return config.bucket_name, object_key(
            path.removeprefix(config.bucket_name + "/")
        )
    if config is None:
        raise ValueError("Object keys require minioConfig")
    if parsed.scheme == "s3" and re.fullmatch(_BUCKET, parsed.netloc):
        return parsed.netloc, object_key(unquote(parsed.path))
    if parsed.scheme or parsed.netloc:
        raise ValueError("Unsupported input address")
    return config.bucket_name, object_key(value)


class Transfers:
    def __init__(self, config, check):
        self.config = config
        self.check = check
        self.client = None

    def sdk(self):
        if self.client is None:
            import boto3
            from botocore.config import Config

            cfg = self.config
            endpoint = cfg.endpoint
            # COS regional endpoints use virtual-host addressing. Avoid adding
            # the bucket twice when given the bucket-specific hostname.
            host = urlsplit(endpoint).hostname
            regional_cos = cfg.cos and host.endswith(".myqcloud.com")
            if regional_cos:
                endpoint = endpoint.replace("://" + cfg.bucket_name + ".", "://", 1)
            self.client = boto3.session.Session().client(
                "s3",
                endpoint_url=endpoint,
                aws_access_key_id=cfg.access_key.get_secret_value(),
                aws_secret_access_key=cfg.secret_key.get_secret_value(),
                region_name=cfg.region,
                config=Config(
                    signature_version="s3v4",
                    proxies={},
                    connect_timeout=10,
                    read_timeout=60,
                    retries={"total_max_attempts": 3},
                    request_checksum_calculation="when_required",
                    response_checksum_validation="when_required",
                    s3={"addressing_style": "virtual" if regional_cos else "path"},
                ),
            )
        return self.client

    def close(self):
        if self.client is not None:
            self.client.close()

    def download(self, location, path):
        bucket, key = location
        limit = int(os.getenv("FACESWAP_MAX_INPUT_BYTES", str(2 * 1024**3)))

        def write(chunks):
            with path.open("xb") as dest:
                for chunk in chunks:
                    self.check()
                    if dest.tell() + len(chunk) > limit:
                        raise ValueError("Input exceeds FACESWAP_MAX_INPUT_BYTES")
                    dest.write(chunk)
                if not dest.tell():
                    raise ValueError("Empty input")

        self.check()
        if bucket:
            response = self.sdk().get_object(Bucket=bucket, Key=key)
            with closing(response["Body"]) as body:
                write(body.iter_chunks(_CHUNK))
        else:
            with requests.Session() as session:
                session.trust_env = False
                with session.get(
                    key, stream=True, timeout=(10, 60), allow_redirects=False
                ) as response:
                    if response.status_code != 200:
                        raise ValueError("HTTP download failed")
                    write(response.iter_content(_CHUNK))

    def upload(self, path, bucket, key):
        self.check()
        self.sdk().upload_file(
            str(path),
            bucket,
            key,
            ExtraArgs={
                "ContentType": "application/octet-stream",
                "CacheControl": "private, no-store",
            },
            Callback=lambda _: self.check(),
        )
        endpoint = self.config.endpoint
        if self.config.cos and urlsplit(endpoint).hostname.endswith(".myqcloud.com"):
            endpoint = endpoint.replace("://" + self.config.bucket_name + ".", "://", 1)
            endpoint = endpoint.replace("://", "://" + bucket + ".", 1)
            return f"{endpoint}/{quote(key)}"
        return f"{endpoint}/{bucket}/{quote(key)}"
