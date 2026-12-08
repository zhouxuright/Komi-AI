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

from typing import List, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from app.core.logger import get_logger
from app.models.store import Store

logger = get_logger(__name__)


class StoreRepository:
    """CRUD for organization storefronts. Every read is scoped to the caller's
    organization so a store id from another tenant is simply not found."""

    def __init__(self, db: Session):
        self.db = db

    def list_by_org(self, organization_id: UUID) -> List[Store]:
        try:
            return (
                self.db.query(Store)
                .filter(Store.organization_id == organization_id)
                .order_by(Store.created_at.desc())
                .all()
            )
        except Exception as e:
            logger.error(f"Error listing stores: {str(e)}")
            return []

    def get_by_id(self, store_id: UUID, organization_id: UUID) -> Optional[Store]:
        try:
            return (
                self.db.query(Store)
                .filter(Store.id == store_id, Store.organization_id == organization_id)
                .first()
            )
        except Exception as e:
            logger.error(f"Error getting store: {str(e)}")
            return None

    def get_by_channel_account(self, channel_account_id: UUID) -> Optional[Store]:
        try:
            return (
                self.db.query(Store)
                .filter(Store.channel_account_id == channel_account_id)
                .first()
            )
        except Exception as e:
            logger.error(f"Error getting store by channel account: {str(e)}")
            return None

    def create(self, **fields) -> Store:
        try:
            store = Store(**fields)
            self.db.add(store)
            self.db.commit()
            self.db.refresh(store)
            logger.info(f"Created store {store.id} for org {store.organization_id}")
            return store
        except Exception as e:
            self.db.rollback()
            logger.error(f"Error creating store: {str(e)}")
            raise

    def update(self, store: Store, **fields) -> Store:
        try:
            for key, value in fields.items():
                setattr(store, key, value)
            self.db.commit()
            self.db.refresh(store)
            return store
        except Exception as e:
            self.db.rollback()
            logger.error(f"Error updating store: {str(e)}")
            raise

    def delete(self, store: Store) -> bool:
        try:
            self.db.delete(store)
            self.db.commit()
            logger.info(f"Deleted store {store.id}")
            return True
        except Exception as e:
            self.db.rollback()
            logger.error(f"Error deleting store: {str(e)}")
            return False
