"""
Phase 7: Normalized SQLAlchemy ORM Models for CivicPulse AI (PostgreSQL).
"""

from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, autoincrement=True)
    full_name = Column(String(120), nullable=False)
    email = Column(String(255), nullable=False, unique=True, index=True)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(20), nullable=False, default="CITIZEN")  # CITIZEN or ADMIN
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow)

    complaints = relationship("Complaint", back_populates="citizen", foreign_keys="Complaint.citizen_id")


class Department(Base):
    __tablename__ = "departments"

    id = Column(Integer, primary_key=True, autoincrement=True)
    code = Column(String(20), nullable=False, unique=True, index=True)
    name = Column(String(160), nullable=False)
    description = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)

    complaints = relationship("Complaint", back_populates="department")


class Complaint(Base):
    __tablename__ = "complaints"

    id = Column(Integer, primary_key=True, autoincrement=True)
    tracking_id = Column(String(32), nullable=False, unique=True, index=True)
    citizen_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    department_id = Column(Integer, ForeignKey("departments.id", ondelete="SET NULL"), nullable=True, index=True)

    title = Column(String(200), nullable=False)
    description = Column(Text, nullable=False)
    location_type = Column(String(100), nullable=False, default="Street/Sidewalk")
    borough = Column(String(50), nullable=False, index=True)
    street_address = Column(String(255), nullable=True)
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)

    citizen_selected_category = Column(String(100), nullable=True)
    predicted_category = Column(String(100), nullable=True)
    prediction_confidence = Column(Float, nullable=True)
    predicted_duration_hours = Column(Float, nullable=True)
    suggested_priority = Column(String(20), nullable=False, default="MEDIUM")
    final_priority = Column(String(20), nullable=False, default="MEDIUM")

    status = Column(String(20), nullable=False, default="PENDING", index=True)
    resolution_remarks = Column(Text, nullable=True)
    is_demo = Column(Boolean, nullable=False, default=False)

    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow, index=True)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow)

    citizen = relationship("User", back_populates="complaints", foreign_keys=[citizen_id])
    department = relationship("Department", back_populates="complaints")
    status_history = relationship("ComplaintStatusHistory", back_populates="complaint", cascade="all, delete-orphan")
    predictions = relationship("ModelPrediction", back_populates="complaint", cascade="all, delete-orphan")


class ComplaintStatusHistory(Base):
    __tablename__ = "complaint_status_history"

    id = Column(Integer, primary_key=True, autoincrement=True)
    complaint_id = Column(Integer, ForeignKey("complaints.id", ondelete="CASCADE"), nullable=False, index=True)
    old_status = Column(String(20), nullable=True)
    new_status = Column(String(20), nullable=False)
    changed_by_user_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    remarks = Column(Text, nullable=True)
    changed_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)

    complaint = relationship("Complaint", back_populates="status_history")


class ModelPrediction(Base):
    __tablename__ = "model_predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    complaint_id = Column(Integer, ForeignKey("complaints.id", ondelete="CASCADE"), nullable=False, index=True)
    model_name = Column(String(100), nullable=False)
    model_version = Column(String(40), nullable=False, default="1.0")
    predicted_category = Column(String(100), nullable=True)
    confidence = Column(Float, nullable=True)
    predicted_duration_hours = Column(Float, nullable=True)
    extracted_keywords = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)

    complaint = relationship("Complaint", back_populates="predictions")


class ModelMetadata(Base):
    __tablename__ = "model_metadata"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_name = Column(String(120), nullable=False, unique=True)
    task_type = Column(String(50), nullable=False)
    framework = Column(String(50), nullable=False)
    artifact_path = Column(String(255), nullable=False)
    metric_name = Column(String(60), nullable=False)
    metric_value = Column(Float, nullable=False)
    trained_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)


class HistoricalGrievance(Base):
    __tablename__ = "historical_grievances"

    id = Column(Integer, primary_key=True, autoincrement=True)
    unique_key = Column(String(40), nullable=False, unique=True, index=True)
    created_date = Column(DateTime(timezone=True), nullable=False, index=True)
    closed_date = Column(DateTime(timezone=True), nullable=True)
    agency = Column(String(20), nullable=False, index=True)
    complaint_type = Column(String(120), nullable=False)
    target_category = Column(String(120), nullable=False, index=True)
    descriptor = Column(String(255), nullable=True)
    location_type = Column(String(120), nullable=True)
    borough = Column(String(50), nullable=False, index=True)
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)
    status = Column(String(40), nullable=False)
    resolution_hours = Column(Float, nullable=True)


Index("ix_hist_cat_borough", HistoricalGrievance.target_category, HistoricalGrievance.borough)
