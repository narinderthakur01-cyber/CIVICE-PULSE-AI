"""
Phase 7: Database Repository with Enforced Role-Based Authorization.

Authorization is enforced inside database queries:
- CITIZEN users can only read and track their own complaints.
- ADMIN users can view, filter, assign departments, override priorities,
  and update statuses across all complaints.
"""

import uuid
from typing import Dict, List, Optional
from sqlalchemy import desc
from sqlalchemy.orm import Session, joinedload

from src.database.models import (
    Complaint,
    ComplaintStatusHistory,
    Department,
    ModelPrediction,
    User,
)

VALID_STATUSES = ("PENDING", "ASSIGNED", "IN_PROGRESS", "RESOLVED", "REJECTED")
VALID_PRIORITIES = ("HIGH", "MEDIUM", "LOW")


def generate_tracking_id() -> str:
    return f"CP-{uuid.uuid4().hex[:8].upper()}"


def create_complaint(
    session: Session,
    citizen: User,
    title: str,
    description: str,
    borough: str,
    location_type: str = "Street/Sidewalk",
    street_address: str = "",
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    citizen_selected_category: Optional[str] = None,
    predicted_category: Optional[str] = None,
    prediction_confidence: Optional[float] = None,
    predicted_duration_hours: Optional[float] = None,
    suggested_priority: str = "MEDIUM",
    suggested_department_code: Optional[str] = None,
    extracted_keywords: str = "",
    model_name: str = "Logistic Regression (Tuned)",
    is_demo: bool = False,
) -> Complaint:
    """Create a new complaint, initial status history, and model prediction record."""
    if not title.strip() or len(description.strip()) < 5:
        raise ValueError("Complaint title and a meaningful description (>= 5 chars) are required.")

    dept_id = None
    if suggested_department_code:
        dept = session.query(Department).filter(Department.code == suggested_department_code).first()
        if dept:
            dept_id = dept.id

    complaint = Complaint(
        tracking_id=generate_tracking_id(),
        citizen_id=citizen.id,
        department_id=dept_id,
        title=title.strip(),
        description=description.strip(),
        location_type=location_type.strip(),
        borough=borough.strip().upper(),
        street_address=street_address.strip() or None,
        latitude=latitude,
        longitude=longitude,
        citizen_selected_category=citizen_selected_category,
        predicted_category=predicted_category,
        prediction_confidence=prediction_confidence,
        predicted_duration_hours=predicted_duration_hours,
        suggested_priority=suggested_priority,
        final_priority=suggested_priority,
        status="PENDING",
        is_demo=is_demo,
    )
    session.add(complaint)
    session.flush()

    history = ComplaintStatusHistory(
        complaint_id=complaint.id,
        old_status=None,
        new_status="PENDING",
        changed_by_user_id=citizen.id,
        remarks="Complaint registered via Citizen Portal.",
    )
    session.add(history)

    pred = ModelPrediction(
        complaint_id=complaint.id,
        model_name=model_name,
        predicted_category=predicted_category,
        confidence=prediction_confidence,
        predicted_duration_hours=predicted_duration_hours,
        extracted_keywords=extracted_keywords,
    )
    session.add(pred)
    session.flush()
    return complaint


def get_complaints_for_user(
    session: Session,
    user: User,
    status_filter: Optional[str] = None,
    borough_filter: Optional[str] = None,
    search_query: Optional[str] = None,
    limit: int = 200,
) -> List[Complaint]:
    """Enforce ownership: CITIZEN sees only own complaints; ADMIN sees all."""
    query = session.query(Complaint).options(
        joinedload(Complaint.department),
        joinedload(Complaint.citizen),
    )

    if user.role != "ADMIN":
        query = query.filter(Complaint.citizen_id == user.id)

    if status_filter and status_filter != "ALL":
        query = query.filter(Complaint.status == status_filter)
    if borough_filter and borough_filter != "ALL":
        query = query.filter(Complaint.borough == borough_filter)
    if search_query and search_query.strip():
        like_pat = f"%{search_query.strip()}%"
        query = query.filter(
            (Complaint.tracking_id.ilike(like_pat))
            | (Complaint.title.ilike(like_pat))
            | (Complaint.description.ilike(like_pat))
        )

    return query.order_by(desc(Complaint.created_at)).limit(limit).all()


def get_complaint_by_tracking_id(
    session: Session, user: User, tracking_id: str
) -> Optional[Complaint]:
    """Fetch a single complaint with status history, enforcing RBAC ownership."""
    query = (
        session.query(Complaint)
        .options(
            joinedload(Complaint.status_history),
            joinedload(Complaint.department),
            joinedload(Complaint.predictions),
        )
        .filter(Complaint.tracking_id == tracking_id.strip().upper())
    )
    complaint = query.first()
    if not complaint:
        return None
    if user.role != "ADMIN" and complaint.citizen_id != user.id:
        raise PermissionError("Unauthorized: you can only view your own complaints.")
    return complaint


def admin_update_complaint(
    session: Session,
    admin_user: User,
    complaint_id: int,
    new_status: str,
    new_priority: str,
    department_code: Optional[str],
    remarks: str = "",
) -> Complaint:
    """Update complaint status, priority override, and department (ADMIN only)."""
    if admin_user.role != "ADMIN":
        raise PermissionError("Unauthorized: only ADMIN users may update complaint workflows.")
    if new_status not in VALID_STATUSES:
        raise ValueError(f"Invalid status: {new_status}")
    if new_priority not in VALID_PRIORITIES:
        raise ValueError(f"Invalid priority: {new_priority}")

    complaint = session.query(Complaint).filter(Complaint.id == complaint_id).first()
    if not complaint:
        raise ValueError("Complaint not found.")

    old_status = complaint.status
    complaint.status = new_status
    complaint.final_priority = new_priority
    if remarks.strip():
        complaint.resolution_remarks = remarks.strip()

    if department_code:
        dept = session.query(Department).filter(Department.code == department_code).first()
        if dept:
            complaint.department_id = dept.id

    history = ComplaintStatusHistory(
        complaint_id=complaint.id,
        old_status=old_status,
        new_status=new_status,
        changed_by_user_id=admin_user.id,
        remarks=remarks.strip() or f"Updated by administrator ({admin_user.email}).",
    )
    session.add(history)
    session.flush()
    return complaint
