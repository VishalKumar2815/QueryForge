
from datetime import datetime, timezone
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import  Column,String,Text,DateTime,ForeignKey,Index
from sqlalchemy.orm import Session
from database import Base, get_db
from Auth import get_current_user, User


router = APIRouter(prefix="/chat", tags=["Chat History"])


# --------------------------------------------------
# DATABASE MODELS
# --------------------------------------------------

class Conversation(Base):
    __tablename__ = "conversations"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid4()))

    user_id = Column(User.__table__.c.id.type,ForeignKey(f"{User.__tablename__}.id"),nullable=False,index=True,)
    title = Column(String(200), default="New chat", nullable=False)

    # Independent agent sessions for every conversation
    main_session_id = Column(String(36), nullable=False)
    side_session_id = Column(String(36), nullable=False)

    created_at = Column(DateTime(timezone=True),default=lambda: datetime.now(timezone.utc),nullable=False,)
    updated_at = Column(DateTime(timezone=True),default=lambda: datetime.now(timezone.utc),onupdate=lambda: datetime.now(timezone.utc),nullable=False,)


class Message(Base):
    __tablename__ = "chat_messages"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid4()))

    conversation_id = Column(String(36),ForeignKey("conversations.id", ondelete="CASCADE"),nullable=False,index=True,)

    agent_type = Column(String(10), nullable=False)  # main / side
    role = Column(String(20), nullable=False)       # user / assistant
    content = Column(Text, nullable=False)

    created_at = Column(DateTime(timezone=True),default=lambda: datetime.now(timezone.utc),nullable=False,)


Index("ix_chat_messages_conversation_created",Message.conversation_id,Message.created_at,)


# --------------------------------------------------
# DATABASE FUNCTIONS
# --------------------------------------------------

def create_conversation(db: Session, user_id):
    conversation = Conversation(
        user_id=user_id,
        title="New chat",
        main_session_id=str(uuid4()),
        side_session_id=str(uuid4()),
    )

    db.add(conversation)
    db.commit()
    db.refresh(conversation)

    return conversation


def get_user_conversations(db: Session, user_id):
    return (db.query(Conversation).filter(Conversation.user_id == user_id).order_by(Conversation.updated_at.desc()).all())


def get_conversation(db: Session, conversation_id: str, user_id):
    conversation = (db.query(Conversation).filter(Conversation.id == conversation_id,Conversation.user_id == user_id,).first())

    if not conversation:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found",)

    return conversation


def save_message(
    db: Session,
    conversation: Conversation,
    agent_type: str,
    role: str,
    content: str,):

    if agent_type not in ("main", "side"):
        raise ValueError("Invalid agent type")

    if role not in ("user", "assistant"):
        raise ValueError("Invalid message role")

    message = Message(
        conversation_id=conversation.id,
        agent_type=agent_type,
        role=role,
        content=content,)

    db.add(message)

    # Use the first user message as the conversation title
    if role == "user" and conversation.title == "New chat":
        conversation.title = " ".join(content.split())[:48] or "New chat"

    conversation.updated_at = datetime.now(timezone.utc)

    db.commit()
    db.refresh(message)

    return message


def get_conversation_messages(
    db: Session,
    conversation_id: str,
    agent_type: str,
):
    return (
        db.query(Message)
        .filter(
            Message.conversation_id == conversation_id,
            Message.agent_type == agent_type,
        )
        .order_by(Message.created_at.asc())
        .all()
    )


def delete_conversation(db: Session, conversation: Conversation):
    db.delete(conversation)
    db.commit()


def update_conversation_title(
    db: Session,
    conversation: Conversation,
    title: str,
):
    conversation.title = title.strip()[:200]
    conversation.updated_at = datetime.now(timezone.utc)

    db.commit()
    db.refresh(conversation)

    return conversation


# --------------------------------------------------
# API SCHEMAS
# --------------------------------------------------

class MessageCreate(BaseModel):
    agent_type: str
    role: str
    content: str = Field(min_length=1)


class ConversationRename(BaseModel):
    title: str = Field(min_length=1, max_length=200)


# --------------------------------------------------
# API ROUTES
# --------------------------------------------------

@router.post("/new")
def new_chat(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    conversation = create_conversation(db, current_user.id)

    return {
        "id": conversation.id,
        "title": conversation.title,
        "main_session_id": conversation.main_session_id,
        "side_session_id": conversation.side_session_id,
    }


@router.get("/history")
def chat_history(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    conversations = get_user_conversations(db, current_user.id)

    return [
        {
            "id": item.id,
            "title": item.title,
            "created_at": item.created_at,
            "updated_at": item.updated_at,
        }
        for item in conversations
    ]


@router.get("/history/{conversation_id}")
def restore_chat(
    conversation_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    conversation = get_conversation(
        db, conversation_id, current_user.id
    )

    main_messages = get_conversation_messages(
        db, conversation.id, "main"
    )

    side_messages = get_conversation_messages(
        db, conversation.id, "side"
    )

    def serialize(messages):
        return [
            {
                "id": message.id,
                "role": message.role,
                "content": message.content,
                "created_at": message.created_at,
            }
            for message in messages
        ]

    return {
        "id": conversation.id,
        "title": conversation.title,
        "main_session_id": conversation.main_session_id,
        "side_session_id": conversation.side_session_id,
        "main_messages": serialize(main_messages),
        "side_messages": serialize(side_messages),
    }


@router.post("/history/{conversation_id}/messages")
def add_chat_message(
    conversation_id: str,
    payload: MessageCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    conversation = get_conversation(
        db, conversation_id, current_user.id
    )

    try:
        message = save_message(
            db,
            conversation,
            payload.agent_type,
            payload.role,
            payload.content,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return {
        "id": message.id,
        "conversation_id": message.conversation_id,
        "agent_type": message.agent_type,
        "role": message.role,
        "content": message.content,
        "created_at": message.created_at,
    }


@router.patch("/history/{conversation_id}")
def rename_chat(
    conversation_id: str,
    payload: ConversationRename,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    conversation = get_conversation(
        db, conversation_id, current_user.id
    )

    conversation = update_conversation_title(
        db, conversation, payload.title
    )

    return {
        "id": conversation.id,
        "title": conversation.title,
    }


@router.delete("/history/{conversation_id}")
def remove_chat(
    conversation_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    conversation = get_conversation(
        db, conversation_id, current_user.id
    )

    delete_conversation(db, conversation)

    return {"message": "Conversation deleted successfully"}
