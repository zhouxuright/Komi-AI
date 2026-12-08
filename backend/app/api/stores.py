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

from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.auth import (
    INBOX_PERMISSIONS,
    get_current_organization,
    require_any_permission,
    require_permissions,
)
from app.core.logger import get_logger
from app.database import get_db
from app.models.agent import Agent
from app.models.organization import Organization
from app.models.schemas.store import (
    AgentOption,
    ChannelOption,
    ShopifyOption,
    StoreCreate,
    StoreOptionsResponse,
    StoreResponse,
    StoreUpdate,
)
from app.models.store import Store
from app.models.user import User
from app.repositories.agent import AgentRepository
from app.repositories.channels import AgentChannelConfigRepository, ChannelAccountRepository
from app.repositories.shopify_shop_repository import ShopifyShopRepository
from app.repositories.store import StoreRepository

router = APIRouter()
logger = get_logger(__name__)

# The store list is read both from Settings (admins) and from the inbox when
# resolving which store a conversation belongs to, so either scope may read it.
_STORE_READ = require_any_permission("manage_organization", *INBOX_PERMISSIONS)
_STORE_WRITE = require_permissions("manage_organization")


def _extract_external_id(channel_type: str, config: dict) -> Optional[str]:
    """Pull the platform-side account id out of a channel config blob.

    Mirrors the identifier each channel's own connect endpoint uses, so a store
    provisioned here is indistinguishable from one connected on Integrations.
    """
    if channel_type == "email":
        return config.get("email") or config.get("inbound_address") or config.get("address")
    if channel_type == "whatsapp":
        return config.get("phone_number_id") or config.get("phone_id")
    if channel_type == "instagram":
        return config.get("ig_id") or config.get("instagram_id")
    if channel_type == "line":
        return config.get("channel_id")
    if channel_type == "messenger":
        return config.get("page_id")
    return config.get("external_id") or config.get("id")


def _provision_channel(
    db: Session,
    organization: Organization,
    channel_type: str,
    channel_config: Optional[dict],
) -> tuple[Optional[object], Optional[str]]:
    """Create or reuse the ChannelAccount backing a directly-configured channel.

    Returns (account, channel_type). Raises 400 when the config lacks the
    identifier the channel needs, and 409 when it is owned by another org.
    """
    config = channel_config or {}
    external_id = _extract_external_id(channel_type, config)
    if not external_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing required channel configuration",
        )
    external_id = str(external_id).strip()
    if channel_type == "email":
        external_id = external_id.lower()
        # Keep only the provider-facing fields, matching the email connect flow.
        config = {k: v for k, v in config.items() if v not in (None, "")}

    repo = ChannelAccountRepository(db)
    existing = repo.get_by_external_id(channel_type, external_id)
    if existing is not None:
        if existing.organization_id != organization.id:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="This channel account is already connected to another organization",
            )
        # For email, only overwrite SMTP credentials when new ones were supplied,
        # so re-saving a store never wipes a previously stored SMTP password.
        if channel_type != "email" or config.get("smtp_host"):
            repo.update_credentials(existing, config)
        account = repo.set_active(existing, True)
    else:
        account = repo.create_account(
            organization_id=organization.id,
            channel_type=channel_type,
            external_account_id=external_id,
            credentials=config,
            display_name=config.get("display_name") or external_id,
        )
    return account, channel_type


def _resolve_existing_account(db: Session, organization: Organization, account_id: str):
    """Load a channel account by id, enforcing org ownership (404 otherwise)."""
    try:
        uuid_val = UUID(str(account_id))
    except (ValueError, TypeError):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Channel account not found")
    account = ChannelAccountRepository(db).get_by_id(uuid_val)
    if account is None or account.organization_id != organization.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Channel account not found")
    return account


def _validate_agent(db: Session, agent_id: Optional[str], organization_id: UUID) -> Optional[UUID]:
    """Return the agent UUID when it belongs to the org, else 404. None passthrough."""
    if not agent_id:
        return None
    try:
        agent_uuid = UUID(str(agent_id))
    except (ValueError, TypeError):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Agent not found")
    if not AgentRepository(db).get_agent_in_org(agent_uuid, organization_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Agent not found")
    return agent_uuid


def _to_store_out(db: Session, store: Store) -> StoreResponse:
    """Serialise a store, resolving its bound channel account and AI agent."""
    account = None
    if store.channel_account_id:
        account = ChannelAccountRepository(db).get_by_id(store.channel_account_id)
    agent = None
    if store.agent_id:
        agent = db.query(Agent).filter(Agent.id == store.agent_id).first()

    channel_type = account.channel_type if account else (store.channel_type or None)
    is_email = channel_type == "email"

    return StoreResponse(
        id=store.id,
        organization_id=store.organization_id,
        name=store.name,
        platform=store.platform,
        shop_domain=store.shop_domain,
        email_account_id=str(account.id) if (account and is_email) else None,
        channel_account_id=str(account.id) if account else None,
        channel_type=channel_type,
        channel_display_name=account.display_name if account else None,
        channel_external_id=account.external_account_id if account else None,
        email_address=account.external_account_id if (account and is_email) else None,
        email_display_name=account.display_name if (account and is_email) else None,
        agent_id=str(agent.id) if agent else None,
        agent_name=agent.name if agent else None,
        agent_display_name=agent.display_name if agent else None,
        knowledge_tag=store.knowledge_tag,
        currency=store.currency,
        timezone=store.timezone,
        is_active=store.is_active,
        created_at=store.created_at,
        updated_at=store.updated_at,
    )


# Declared before "/{store_id}" so the fixed path wins the route match.
@router.get("/options", response_model=StoreOptionsResponse)
async def get_store_options(
    current_user: User = Depends(_STORE_READ),
    organization: Organization = Depends(get_current_organization),
    db: Session = Depends(get_db),
):
    """Bindable channels, agents and Shopify domains for the store form."""
    accounts = ChannelAccountRepository(db).list_by_org(organization.id)
    stores = StoreRepository(db).list_by_org(organization.id)
    store_by_account = {
        store.channel_account_id: store for store in stores if store.channel_account_id
    }

    channels = []
    for account in accounts:
        bound = store_by_account.get(account.id)
        channels.append(ChannelOption(
            id=str(account.id),
            channel_type=account.channel_type,
            display_name=account.display_name,
            external_id=account.external_account_id,
            bound_store_id=str(bound.id) if bound else None,
            bound_store_name=bound.name if bound else None,
        ))

    agents = [
        AgentOption(
            id=str(agent.id),
            name=agent.name,
            display_name=agent.display_name,
            is_active=bool(agent.is_active),
        )
        for agent in AgentRepository(db).get_org_agents(organization.id, active_only=False)
    ]

    shopify = [
        ShopifyOption(id=str(shop.id), shop_domain=shop.shop_domain)
        for shop in ShopifyShopRepository(db).get_shops_by_organization(organization.id)
    ]

    return StoreOptionsResponse(channels=channels, agents=agents, shopify=shopify)


@router.get("", response_model=list[StoreResponse])
async def list_stores(
    current_user: User = Depends(_STORE_READ),
    organization: Organization = Depends(get_current_organization),
    db: Session = Depends(get_db),
):
    """All storefronts for the organization."""
    stores = StoreRepository(db).list_by_org(organization.id)
    return [_to_store_out(db, store) for store in stores]


@router.get("/{store_id}", response_model=StoreResponse)
async def get_store(
    store_id: UUID,
    current_user: User = Depends(_STORE_READ),
    organization: Organization = Depends(get_current_organization),
    db: Session = Depends(get_db),
):
    """A single storefront by id."""
    store = StoreRepository(db).get_by_id(store_id, organization.id)
    if not store:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Store not found")
    return _to_store_out(db, store)


@router.post("", response_model=StoreResponse, status_code=status.HTTP_201_CREATED)
async def create_store(
    payload: StoreCreate,
    current_user: User = Depends(_STORE_WRITE),
    organization: Organization = Depends(get_current_organization),
    db: Session = Depends(get_db),
):
    """Create a storefront, provisioning its buyer-facing channel when supplied."""
    channel_type = (payload.channel_type or "").strip() or None
    account = None
    if channel_type:
        account, channel_type = _provision_channel(db, organization, channel_type, payload.channel_config)
    elif payload.channel_account_id or payload.email_account_id:
        account = _resolve_existing_account(
            db, organization, payload.channel_account_id or payload.email_account_id
        )
        channel_type = account.channel_type if account else None

    agent_uuid = _validate_agent(db, payload.agent_id, organization.id)
    if account is not None and agent_uuid:
        AgentChannelConfigRepository(db).set_agent(account.id, agent_uuid, True)

    store = StoreRepository(db).create(
        organization_id=organization.id,
        name=payload.name.strip(),
        platform=payload.platform or "shopify",
        shop_domain=(payload.shop_domain or "").strip() or None,
        currency=payload.currency or "USD",
        timezone=payload.timezone or "UTC",
        knowledge_tag=(payload.knowledge_tag or "").strip() or None,
        is_active=True if payload.is_active is None else payload.is_active,
        channel_type=channel_type,
        channel_account_id=account.id if account else None,
        agent_id=agent_uuid,
    )
    return _to_store_out(db, store)


@router.put("/{store_id}", response_model=StoreResponse)
async def update_store(
    store_id: UUID,
    payload: StoreUpdate,
    current_user: User = Depends(_STORE_WRITE),
    organization: Organization = Depends(get_current_organization),
    db: Session = Depends(get_db),
):
    """Partially update a storefront, its channel binding and its AI agent."""
    store = StoreRepository(db).get_by_id(store_id, organization.id)
    if not store:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Store not found")

    data = payload.model_dump(exclude_unset=True)
    fields: dict = {}

    if data.get("name") is not None:
        fields["name"] = data["name"].strip()
    if data.get("platform"):
        fields["platform"] = data["platform"]
    if "shop_domain" in data:
        fields["shop_domain"] = (data["shop_domain"] or "").strip() or None
    if data.get("currency"):
        fields["currency"] = data["currency"]
    if data.get("timezone"):
        fields["timezone"] = data["timezone"]
    if "knowledge_tag" in data:
        fields["knowledge_tag"] = (data["knowledge_tag"] or "").strip() or None
    if data.get("is_active") is not None:
        fields["is_active"] = data["is_active"]

    account = None
    if store.channel_account_id:
        account = ChannelAccountRepository(db).get_by_id(store.channel_account_id)

    if "agent_id" in data:
        agent_uuid = _validate_agent(db, data["agent_id"], organization.id)
        fields["agent_id"] = agent_uuid
        if account is not None:
            if agent_uuid:
                AgentChannelConfigRepository(db).set_agent(account.id, agent_uuid, True)
            else:
                AgentChannelConfigRepository(db).delete_by_account(account.id)

    if "channel_type" in data or "channel_account_id" in data or "email_account_id" in data:
        new_type = (data.get("channel_type") or "").strip() or None
        new_account = None
        if new_type:
            new_account, new_type = _provision_channel(db, organization, new_type, data.get("channel_config"))
        elif data.get("channel_account_id") or data.get("email_account_id"):
            new_account = _resolve_existing_account(
                db, organization, data.get("channel_account_id") or data.get("email_account_id")
            )
            new_type = new_account.channel_type if new_account else None
        fields["channel_type"] = new_type
        fields["channel_account_id"] = new_account.id if new_account else None

        agent_id_for_store = fields.get("agent_id", store.agent_id)
        if new_account is not None and agent_id_for_store:
            AgentChannelConfigRepository(db).set_agent(new_account.id, agent_id_for_store, True)

    store = StoreRepository(db).update(store, **fields)
    return _to_store_out(db, store)


@router.delete("/{store_id}")
async def delete_store(
    store_id: UUID,
    current_user: User = Depends(_STORE_WRITE),
    organization: Organization = Depends(get_current_organization),
    db: Session = Depends(get_db),
):
    """Delete a storefront and unbind its channel's agent routing.

    The channel account itself is left connected (it may serve other stores),
    only the store's agent mapping is removed.
    """
    store = StoreRepository(db).get_by_id(store_id, organization.id)
    if not store:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Store not found")

    if store.channel_account_id:
        AgentChannelConfigRepository(db).delete_by_account(store.channel_account_id)

    StoreRepository(db).delete(store)
    return {"success": True}
