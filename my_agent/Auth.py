# auth.py

import os
import re
import hmac
import hashlib
import secrets

from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, Form, HTTPException, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from pwdlib import PasswordHash

from sqlalchemy import String, DateTime, ForeignKey, select, delete
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session as DBSession, Mapped, mapped_column
from email_validator import validate_email, EmailNotValidError
from database import Base, get_db


#check if email is valid and deliverable

def check_email(email: str):
    try:
        result = validate_email(
            email,
            check_deliverability=True
        )
        return result.normalized

    except EmailNotValidError:
        return None

# --------------------------------------------------
# Configuration
# --------------------------------------------------

router = APIRouter()
PROJECT_DIR = Path(__file__).resolve().parent

templates = Jinja2Templates(directory=str(PROJECT_DIR / "templates"))

password_hash = PasswordHash.recommended()


SESSION_COOKIE = "Queryforge_session"
SESSION_DURATION_HOURS = 24

# Keep false for local HTTP development.
# Set COOKIE_SECURE=true when deploying behind HTTPS.
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "false").lower() == "true"


# --------------------------------------------------
# Database models
# --------------------------------------------------

class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    email: Mapped[str] = mapped_column(
        String(255), unique=True, index=True, nullable=False
    )
    hashed_password: Mapped[str] = mapped_column(
        String(255), nullable=False
    )
    joined_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )


class LoginSession(Base):
    __tablename__ = "app_sessions"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=True,
        index=True
    )
    token_hash: Mapped[str] = mapped_column(
        String(64), unique=True, index=True, nullable=False
    )
    csrf_hash: Mapped[str] = mapped_column(
        String(64), nullable=False
    )
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )


# --------------------------------------------------
# Session helpers
# --------------------------------------------------

def _hash_token(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _set_session_cookie(response, token: str):
    response.set_cookie(
        key=SESSION_COOKIE,
        value=token,
        httponly=True,
        secure=COOKIE_SECURE,
        samesite="lax",
        max_age=SESSION_DURATION_HOURS * 60 * 60,
        path="/"
    )


def _delete_session_cookie(response):
    response.delete_cookie(
        key=SESSION_COOKIE,
        path="/",
        httponly=True,
        secure=COOKIE_SECURE,
        samesite="lax"
    )


def _create_session(db: DBSession, user_id: int | None = None):
    token = secrets.token_urlsafe(32)
    csrf_token = secrets.token_urlsafe(32)

    session = LoginSession(
        user_id=user_id,
        token_hash=_hash_token(token),
        csrf_hash=_hash_token(csrf_token),
        expires_at=datetime.now(timezone.utc)
        + timedelta(hours=SESSION_DURATION_HOURS)
    )

    db.add(session)
    db.commit()

    return token, csrf_token


def _get_session(request: Request, db: DBSession):
    token = request.cookies.get(SESSION_COOKIE)

    if not token:
        return None

    session = db.scalar(
        select(LoginSession).where(
            LoginSession.token_hash == _hash_token(token)
        )
    )

    if not session:
        return None

    # Handle databases that return a naive datetime.
    expiry = session.expires_at
    if expiry.tzinfo is None:
        expiry = expiry.replace(tzinfo=timezone.utc)

    if expiry <= datetime.now(timezone.utc):
        db.delete(session)
        db.commit()
        return None

    return session


def _verify_csrf(session: LoginSession, csrf_token: str):
    submitted_hash = _hash_token(csrf_token)

    if not hmac.compare_digest(session.csrf_hash, submitted_hash):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid form token. Please refresh the page."
        )


# --------------------------------------------------
# Current authenticated user
# Use this dependency to protect private routes.
# --------------------------------------------------

def get_current_user(
    request: Request,
    db: DBSession = Depends(get_db)
):
    session = _get_session(request, db)

    if not session or session.user_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Please log in to continue."
        )

    from sqlalchemy import select

    user = db.scalar(
        select(User).where(User.id == session.user_id)
    )

    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account not found."
        )

    return user


# --------------------------------------------------
# Signup page
# --------------------------------------------------

@router.get("/signup", response_class=HTMLResponse)
def signup_page(request: Request, db: DBSession = Depends(get_db)):

    # Create a fresh anonymous session for the signup form.
    old_session = _get_session(request, db)
    if old_session and old_session.user_id is None:
        db.delete(old_session)
        db.commit()

    token, csrf_token = _create_session(db)

    response = templates.TemplateResponse(
        request=request,
        name="signup.html",
        context={
            "error": None,
            "csrf_token": csrf_token
        }
    )

    _set_session_cookie(response, token)
    return response


# --------------------------------------------------
# Signup processing
# --------------------------------------------------

@router.post("/signup", response_class=HTMLResponse)
def signup(
    request: Request,
    name: str = Form(...),
    email: str = Form(...),
    password: str = Form(...),
    confirm_password: str = Form(...),
    csrf_token: str = Form(...),
    db: DBSession = Depends(get_db)
):

    form_session = _get_session(request, db)

    if not form_session or form_session.user_id is not None:
        raise HTTPException(
            status_code=403,
            detail="Signup form expired. Please refresh the page."
        )

    _verify_csrf(form_session, csrf_token)

    name = name.strip()
    validated_email = check_email(email)

    if not validated_email:
        return templates.TemplateResponse(
            request=request,
            name="signup.html",
            context={
                "error": "Please enter a valid email address.",
                "name": name,
                "email": email},
            status_code=400)

    email = validated_email
    email = email.strip()

    error = None

    if len(name) < 2 or len(name) > 100:
        error = "Name must contain between 2 and 100 characters."

    elif not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        error = "Please enter a valid email address."

    elif len(password) < 12 or len(password) > 128:
        error = "Password must contain between 12 and 128 characters."

    elif password != confirm_password:
        error = "Passwords do not match."

    elif db.scalar(select(User).where(User.email == email)):
        error = "An account with this email already exists."

    if error:
        return templates.TemplateResponse(
            request=request,
            name="signup.html",
            context={
                "error": error,
                "csrf_token": csrf_token
            },
            status_code=400
        )

    user = User(
        name=name,
        email=email,
        hashed_password=password_hash.hash(password)
    )

    try:
        db.add(user)
        db.commit()

    except IntegrityError:
        db.rollback()

        return templates.TemplateResponse(
            request=request,
            name="signup.html",
            context={
                "error": "An account with this email already exists.",
                "csrf_token": csrf_token
            },
            status_code=400
        )

    # Remove the temporary anonymous form session.
    db.delete(form_session)
    db.commit()

    response = RedirectResponse(
        url="/login?registered=1",
        status_code=303
    )
    _delete_session_cookie(response)

    return response


# --------------------------------------------------
# Login page
# --------------------------------------------------

@router.get("/login", response_class=HTMLResponse)
def login_page(
    request: Request,
    db: DBSession = Depends(get_db)
):

    old_session = _get_session(request, db)
    if old_session and old_session.user_id is None:
        db.delete(old_session)
        db.commit()

    token, csrf_token = _create_session(db)

    response = templates.TemplateResponse(
        request=request,
        name="login.html",
        context={
            "error": None,
            "csrf_token": csrf_token,
            "registered": request.query_params.get("registered") == "1"
        }
    )

    _set_session_cookie(response, token)
    return response


# --------------------------------------------------
# Login processing
# --------------------------------------------------

@router.post("/login", response_class=HTMLResponse)
def login(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
    csrf_token: str = Form(...),
    db: DBSession = Depends(get_db)):

    form_session = _get_session(request, db)

    if not form_session or form_session.user_id is not None:
        raise HTTPException(status_code=403,detail="Login form expired. Please refresh the page.")

    _verify_csrf(form_session, csrf_token)

    email = email.strip().lower()

    user = db.scalar(select(User).where(User.email == email))

    if not user or not password_hash.verify(password, user.hashed_password):
        return templates.TemplateResponse(
            request=request,
            name="login.html",
            context={
                "error": "Invalid email or password.",
                "csrf_token": csrf_token,
                "registered": False
            },
            status_code=401
        )

    # Rotate the anonymous session into an authenticated session.
    db.delete(form_session)
    db.commit()

    token, _ = _create_session(db, user_id=user.id)

    response = RedirectResponse(
        url="/app",
        status_code=303
    )

    _set_session_cookie(response, token)
    return response


# --------------------------------------------------
# Logout
# --------------------------------------------------

@router.post("/logout")
def logout(
    request: Request,
    csrf_token: str = Form(...),
    db: DBSession = Depends(get_db)
):

    session = _get_session(request, db)

    if session:
        _verify_csrf(session, csrf_token)
        db.delete(session)
        db.commit()

    response = RedirectResponse(
        url="/login",
        status_code=303
    )

    _delete_session_cookie(response)
    return response