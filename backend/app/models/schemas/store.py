"""
Copyright 2024-2026 Komi AI

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

from datetime import datetime
from typing import Any, Optional
from uuid import UUID

from pydantic import BaseModel, Field


class StoreCreate(BaseModel):
    """Create a storefront, optionally provisioning its buyer-facing channel."""
    name: str = Field(..., min_length=1, max_length=200)
    platform: str = Field(default="shopify", max_length=50)
    shop_domain: Optional[str] = Field(default=None, max_length=255)
    # Direct channel provisioning: a channel_type plus the provider config
    # (email address + SMTP, WhatsApp phone id + token, ...). When channel_type
    # is empty or absent the store is created without a bound channel.
    channel_type: Optional[str] = Field(default=None, max_length=30)
    channel_config: Optional[dict[str, Any]] = None
    # Reference an already-connected channel account instead of provisioning.
    channel_account_id: Optional[str] = None
    email_account_id: Optional[str] = None
    agent_id: Optional[str] = None
    knowledge_tag: Optional[str] = Field(default=None, max_length=120)
    currency: Optional[str] = Field(default="USD", max_length=10)
    timezone: Optional[str] = Field(default="UTC", max_length=64)
    is_active: Optional[bool] = True


class StoreUpdate(BaseModel):
    """Partial update. Omitted fields are left untouched."""
    name: Optional[str] = Field(default=None, min_length=1, max_length=200)
    platform: Optional[str] = Field(default=None, max_length=50)
    shop_domain: Optional[str] = Field(default=None, max_length=255)
    channel_type: Optional[str] = Field(default=None, max_length=30)
    channel_config: Optional[dict[str, Any]] = None
    channel_account_id: Optional[str] = None
    email_account_id: Optional[str] = None
    agent_id: Optional[str] = None
    knowledge_tag: Optional[str] = Field(default=None, max_length=120)
    currency: Optional[str] = Field(default=None, max_length=10)
    timezone: Optional[str] = Field(default=None, max_length=64)
    is_active: Optional[bool] = None


class StoreResponse(BaseModel):
    """A store with its resolved channel and agent display fields."""
    id: UUID
    organization_id: UUID
    name: str
    platform: str
    shop_domain: Optional[str] = None
    email_account_id: Optional[str] = None
    channel_account_id: Optional[str] = None
    channel_type: Optional[str] = None
    channel_display_name: Optional[str] = None
    channel_external_id: Optional[str] = None
    email_address: Optional[str] = None
    email_display_name: Optional[str] = None
    agent_id: Optional[str] = None
    agent_name: Optional[str] = None
    agent_display_name: Optional[str] = None
    knowledge_tag: Optional[str] = None
    currency: str
    timezone: str
    is_active: bool
    created_at: datetime
    updated_at: datetime


class ChannelOption(BaseModel):
    id: str
    channel_type: str
    display_name: Optional[str] = None
    external_id: str
    bound_store_id: Optional[str] = None
    bound_store_name: Optional[str] = None


class AgentOption(BaseModel):
    id: str
    name: str
    display_name: Optional[str] = None
    is_active: bool


class ShopifyOption(BaseModel):
    id: str
    shop_domain: str


class StoreOptionsResponse(BaseModel):
    channels: list[ChannelOption]
    agents: list[AgentOption]
    shopify: list[ShopifyOption]
