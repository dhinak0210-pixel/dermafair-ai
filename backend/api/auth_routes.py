"""Authentication and RBAC API endpoints."""

import hmac

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.core.auth import (
    create_access_token,
    get_current_user,
    hash_password,
    require_role,
    verify_password,
)
from backend.core.config import settings
from backend.core.rate_limit import login_rate_limiter
from backend.database.models import AuditLog, User
from backend.database.session import get_db

router = APIRouter(prefix="/api/v1", tags=["auth"])


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    email: str = Field(..., min_length=5, max_length=255)
    password: str = Field(..., min_length=8, max_length=128)
    role: str = Field(default="researcher")


class LoginRequest(BaseModel):
    username: str
    password: str


@router.post("/auth/register", status_code=status.HTTP_201_CREATED)
def register_user(req: RegisterRequest, db: Session = Depends(get_db)):
    if db.query(User).filter((User.username == req.username) | (User.email == req.email)).first():
        raise HTTPException(status_code=400, detail="Username or email already registered")

    # Self-registered users can only obtain researcher or viewer roles
    role = req.role if req.role in {"researcher", "viewer"} else "researcher"

    user = User(
        username=req.username,
        email=req.email,
        hashed_password=hash_password(req.password),
        role=role,
        is_active=True,
    )
    db.add(user)
    db.add(AuditLog(actor=req.username, action="user_registered", details={"role": role}))
    db.commit()
    db.refresh(user)
    return {"id": user.id, "username": user.username, "email": user.email, "role": user.role}


@router.post("/auth/login")
def login_user(request: Request, req: LoginRequest, db: Session = Depends(get_db)):
    login_rate_limiter.check(request)
    user = db.query(User).filter(User.username == req.username, User.is_active.is_(True)).first()
    if user is None or not verify_password(req.password, user.hashed_password):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")

    token = create_access_token(sub=user.username, role=user.role)
    db.add(AuditLog(actor=user.username, action="user_login", details={"role": user.role}))
    db.commit()
    return {"access_token": token, "token_type": "bearer", "role": user.role, "username": user.username}


@router.get("/auth/me")
def get_me(user: User = Depends(get_current_user)):
    return {"id": user.id, "username": user.username, "email": user.email, "role": user.role}


class BootstrapAdminRequest(BaseModel):
    username: str
    bootstrap_token: str


@router.post("/auth/bootstrap-admin")
def bootstrap_admin(req: BootstrapAdminRequest, db: Session = Depends(get_db)):
    expected = settings.ADMIN_BOOTSTRAP_TOKEN
    if not expected or not hmac.compare_digest(req.bootstrap_token, expected):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid bootstrap token")
    user = db.query(User).filter(User.username == req.username).first()
    if user is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")
    user.role = "admin"
    db.add(AuditLog(actor="bootstrap", action="admin_promoted", details={"username": user.username}))
    db.commit()
    return {"username": user.username, "role": user.role}


@router.get("/admin/users")
def list_users(_admin: User = Depends(require_role("admin")), db: Session = Depends(get_db)):
    users = db.query(User).all()
    return {
        "users": [
            {"id": u.id, "username": u.username, "email": u.email, "role": u.role, "is_active": u.is_active}
            for u in users
        ]
    }
