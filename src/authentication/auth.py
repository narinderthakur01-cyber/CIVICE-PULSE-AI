"""
Phase 7: Argon2id Authentication & Role-Based Access Control (RBAC)
for CivicPulse AI.
"""

from typing import Optional
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from sqlalchemy.orm import Session

from src.database.models import User

_HASHER = PasswordHasher()

VALID_ROLES = {"CITIZEN", "ADMIN"}


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    if not plain_password or len(plain_password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    return _HASHER.hash(plain_password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against an Argon2id hash."""
    try:
        return _HASHER.verify(password_hash, plain_password)
    except VerifyMismatchError:
        return False


def register_citizen(
    session: Session, full_name: str, email: str, password: str
) -> User:
    """
    Register a new CITIZEN user.
    Public registration strictly enforces role='CITIZEN' and never allows ADMIN.
    """
    clean_email = email.strip().lower()
    clean_name = full_name.strip()
    if not clean_name:
        raise ValueError("Full name is required.")
    if "@" not in clean_email or "." not in clean_email:
        raise ValueError("Please enter a valid email address.")

    existing = session.query(User).filter(User.email == clean_email).first()
    if existing:
        raise ValueError("An account with this email already exists.")

    user = User(
        full_name=clean_name,
        email=clean_email,
        password_hash=hash_password(password),
        role="CITIZEN",
    )
    session.add(user)
    session.flush()
    return user


def authenticate_user(
    session: Session, email: str, password: str
) -> Optional[User]:
    """Authenticate user by email and password; returns User or None."""
    clean_email = email.strip().lower()
    user = session.query(User).filter(User.email == clean_email, User.is_active.is_(True)).first()
    if not user:
        return None
    if not verify_password(password, user.password_hash):
        return None
    return user
