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

import uuid

from sqlalchemy import Boolean, Column, DateTime, ForeignKey, String
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from app.database import Base


class Store(Base):
    """An e-commerce storefront an organization sells through.

    A store groups a platform (Shopify, WooCommerce, ...), the buyer-facing
    channel that carries its conversations (email, WhatsApp, ...) and the AI
    agent that answers them. The channel binding is a reference to a
    ChannelAccount; the agent binding is stored here directly so the store
    card can render without loading channel config.
    """
    __tablename__ = "stores"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True)
    organization_id = Column(
        UUID(as_uuid=True),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    name = Column(String(200), nullable=False)
    # Stored as a plain string (not a DB enum) so new platforms never need a
    # schema migration — same approach as ChannelAccount.channel_type.
    platform = Column(String(50), nullable=False, default="shopify", server_default="shopify")
    shop_domain = Column(String(255), nullable=True)
    currency = Column(String(10), nullable=False, default="USD", server_default="USD")
    timezone = Column(String(64), nullable=False, default="UTC", server_default="UTC")
    knowledge_tag = Column(String(120), nullable=True)
    is_active = Column(Boolean, nullable=False, default=True, server_default="true")
    # The buyer-facing channel this store's conversations arrive through.
    channel_type = Column(String(30), nullable=True)
    channel_account_id = Column(
        UUID(as_uuid=True),
        ForeignKey("channel_accounts.id", ondelete="SET NULL"),
        nullable=True,
    )
    agent_id = Column(
        UUID(as_uuid=True),
        ForeignKey("agents.id", ondelete="SET NULL"),
        nullable=True,
    )
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    organization = relationship("Organization")
